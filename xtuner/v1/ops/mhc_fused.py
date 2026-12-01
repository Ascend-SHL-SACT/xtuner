# Copyright © 2026 Huawei Technologies Co., Ltd.
"""Fused mHC kernels for the GLM-5.3 hyper-connections (triton, NPU).

The fused mHC changeset consolidated into one module; the decoder layer
(:mod:`xtuner.v1.module.decoder_layer.mhc`) only gates and wires the entry
points. Components:

- **Norm + mix projection** (:func:`mhc_norm_linear`): replaces the eager
  ``flatten(2).float()`` -> ``rms_norm`` (fp32) -> ``F.linear(flat, fn)``
  chain in ``hc_pre``. The eager chain materialises a ``[T, H*D]`` fp32 copy
  (256 MB at the production shape) re-read through three more full-row kernels;
  the fused path keeps the row in bf16 storage and never materialises the
  normalised activations, using two algebraic identities to stay MMA-shaped:
  ``mixes = (x @ fn.T) * rstd`` (the unweighted RMSNorm rescale is a per-row
  scalar, so it factors out of the projection and the GEMM runs directly on the
  raw bf16 inputs -- bf16xbf16 products are exact in the fp32 MMA accumulator)
  and ``d_fn = (dmixes * rstd).T @ x``. The fp32 master weight is split
  host-side into three bf16 segments (``w = w_hi + w_lo + w_lo2``, ~25
  effective mantissa bits -- beyond fp32's 24) accumulated on the tensor
  cores; the extra MMAs raise the op-level forward cost from ~0.29 to ~0.72
  ms/call at the production shape, which amortizes to ~0.02% of a 128K step.
  The backward uses
  full-fp32 single dots (dm and the fp32 master directly -- no splitting; at
  K=MIX the short reduction makes one fp32 dot both exact and fastest).
  Kernels: a per-row sum-of-squares pass,
  a row-tiled MMA forward, a tiled ``tl.dot`` ``d_fn`` reduction and a two-pass
  row-tiled ``d_x`` kernel (the rank-MIX ``dmixes @ fn`` product is recomputed
  chunk-wise, never stored).
- **Split-Sinkhorn** (:func:`hc_split_sinkhorn_fused`): ported from MindSpeed-MM
  ``mindspeed_mm/fsdp/ops/hc/sinkhorn.py`` (upstream provenance: Huawei /
  NVIDIA, Apache-2.0); two forward + two backward triton kernels replacing the
  eager split-sigmoid-softmax + Python Sinkhorn loop, which issues ~5 tiny
  elementwise kernels per Sinkhorn iteration per call site (~692K operator
  instances, ~13 s/step, across the 45 mHC sites of the 30B at the 128K
  training shape). MindSpeed-MM runs this fused op unconditionally on NPU
  whenever the kernel imports, and the pre-merge GLM-5.3 implementation did the
  same. Numerics vs the eager chain: the forward replicates the eager face
  bitwise -- the first row pass is the ``torch.softmax`` face (``exp(x - rowmax)``
  over a sequential 4-lane sum, ``+ eps`` applied after) and the Sinkhorn rounds
  replicate the probed ``torch.sum`` reduction orders (``tl.exp`` /
  ``tl.sigmoid`` are bitwise ``torch.exp`` / ``torch.sigmoid``). The
  ``hc_scale`` / ``hc_base`` gradients accumulate via on-device atomics across
  programs, so they carry run-to-run ±ULP nondeterminism (``XTUNER_DETERMINISTIC``
  does not remove it); the backward replay still evaluates the pre-rewrite fused
  face -- its gradients are exact for that face and differ from the new face's
  true gradients by an O(eps) formula term, not a reduction-order effect; the
  mismatch sits inside the run-to-run band of the atomic ``hc_scale`` /
  ``hc_base`` accumulation. The
  eager reference stays available for non-NPU / ``hc_mult != 4`` calls.
- **Combine** (:func:`hc_combine`): the decoder-layer stream update
  ``new[t, n, d] = post[t, n] * out[t, d] + sum_k comb[t, k, n] * res[t, k, d]``
  -- eager chain = 2 Cast + Transpose + broadcast Mul + batched MatMul (K=HC) +
  Add, materialising two ``[T, HC, D]`` intermediates. In the production fp32
  mode the forward replicates the eager broadcast chain bitwise (``p·x`` seeds
  the accumulator, one ``comb_k·res_k`` product + add per stream in k order,
  one bf16 round at the store); the backward returns ``d_x`` / ``d_res``
  bitwise equal to the eager autograd face, with ``d_post`` / ``d_comb``
  differing only in fp32 D-reduction order. Token-tiled vectorised loads keep it
  well ahead of the eager fwd+bwd pair at training shapes.
- **Collapse** (:func:`hc_collapse`): the ``hc_pre`` readout tail
  ``collapsed[t, d] = sum_k pre[t, k] * streams[t, k, d]`` -- eager chain =
  broadcast Mul + Sum(dim=2); fp32 accumulation throughout, rounding only the
  final result.

Residual differences vs the eager chains are reduction-order effects only --
the combine backward's fp32 ``d_post`` / ``d_comb`` sums, the sinkhorn
backward's replay face and its atomic-accumulated ``hc_scale`` / ``hc_base``
gradients, and the rms / mix-projection orders in ``mhc_norm_linear``. That
fused arm also never materialises the bf16-rounded normalized activations the
eager chain feeds into the projection (it scales the fp32 MMA accumulator by
``rstd`` instead); its three bf16 weight segments carry ~24+ effective
mantissa bits (the reconstruction of the fp32 master is bitwise exact), so
its ``mixes`` deviate from the eager face only at the fp32 reduction-order
noise floor (~1e-6 relative at production magnitudes -- both faces share the
same fp32 master).
``post`` / ``comb`` /
``pre`` only need fold-consistent ``[B, S, ...]`` strides with a unit innermost
axis -- both the fused sinkhorn outputs (``comb`` is a padded ``[.., HC, 8]``
slice view) and the eager split views qualify; non-contiguous ``out`` / ``res`` /
``streams`` are normalized in-op (a no-op copy on production tensors).

Environment switches (all formulation gates are evaluated at the module layer,
``mhc.py``, which owns the eager faces; the ops entries below are pure fused).
Knob semantics for ``hc_post``: ``XTUNER_MHC_POST_FUSED`` (module level)
selects the formulation -- ``1`` routes through :func:`hc_combine` (fused
triton, the default), ``0`` runs the eager broadcast chain directly; the two
faces are bitwise-equal in the forward, so the escape exists for bisecting, not
for a numerics difference. :func:`hc_combine` itself always runs the triton
kernel (native arm aside); every other shape (any hc_mult / float dtype) rides
the HC-generic faces, so ``=0`` is only for bisecting against the exact eager face.

- ``XTUNER_MHC_NORM_LINEAR_FUSED`` (default 1 -- production runs the hi-lo
  fused kernel; ``0`` = the eager fp32 ``rms_norm`` + ``F.linear`` chain, the
  fallback for non-servable calls and bisecting): :func:`mhc_norm_linear`.
- ``XTUNER_MHC_NORM_LINEAR_SPLIT`` (default 1; ``0`` = one mix kernel): splits
  the fused forward into a cube-only GEMM kernel plus an AIV scale kernel,
  removing the compiler-injected cross-half sync_block/workspace handshake from
  the L0C live range (the L0C read/write-conflict crash class, bit-exact).
  Applies only when the token-row count is a multiple of ``_T_TILE=64``; other
  shapes fall back to the fused mix kernel with a one-shot print.

- ``XTUNER_MHC_SINKHORN_FUSED`` (default 1; ``0`` = eager split-sinkhorn chain).
- ``XTUNER_MHC_COLLAPSE_FUSED`` (default 1; ``0`` = the eager-sum fallback):
  :func:`hc_collapse`.
- ``XTUNER_MHC_COMBINE_BACKEND`` (default ``triton``; ``cann`` = the CANN
  ``mhc_post`` op): the backend of the :func:`hc_combine` combine step.
- ``XTUNER_MHC_POST_FUSED`` (default 1; ``0`` = HEAD's broadcast-multiply ``hc_post``,
  ~14 s/step slower at the 30B shape): the default is the matmul formulation, and the
  triton combine kernel sits on top of it (see :func:`hc_combine`).

Persistent-grid contract: the norm-linear and combine/collapse kernels run a
persistent grid of at most ``_MAX_PROGS`` programs -- the aiv physical block
count, so the launcher's auto-blockify clamp (``TRITON_ALL_BLOCKS_PARALLEL=1``)
is a no-op (clamped blockify replay miscompiles at training shapes). The
combine/collapse group resolves the cap on first use with the NaN-sentinel
probe ``_probe_max_progs`` and falls back to ``_MAX_PROGS_FALLBACK`` should a
binary flip to aicore mode; the norm-linear launches and the sinkhorn kernels
carry no runtime probe (see the constants comment and
``SinkhornFunction.forward``).
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import Tensor
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor

from xtuner.v1.utils.device import get_device


__all__ = [
    "MHC_COLLAPSE_FUSED",
    "MHC_COMBINE_BACKEND",
    "MHC_POST_FUSED",
    "MHC_NORM_LINEAR_FUSED",
    "MHC_NORM_LINEAR_SPLIT",
    "MHC_SINKHORN_FUSED",
    "hc_collapse",
    "hc_combine",
    "hc_split_sinkhorn_fused",
    "mhc_norm_linear",
    "mhc_norm_linear_servable",
]

# All six mHC env gates are defined here, read once at import, and share one
# contract: value ``0`` selects that layer's fallback -- the eager/HEAD-reference
# chain, or the pre-split fused mix kernels for the two split gates; any other
# value (including unset) keeps the fused path. The all-fused configuration is
# the production default, and setting all six to ``0`` restores the complete
# HEAD numerics. The decoder layer
# (xtuner.v1.module.decoder_layer.mhc) imports the flags and wires them into its
# dispatch conditions. Note ``XTUNER_MHC_POST_FUSED`` refers to the *formulation-level*
# fusion (batched matmul vs HEAD's broadcast-multiply + reduce-sum chain, ~16x less
# traffic); the triton combine kernel on top of it has no separate gate.
# Production face = the hi-lo fused kernel: the fp32 master weight is split
# host-side into three bf16 segments, widening the effective weight
# mantissa beyond fp32's 24 bits; the extra MMAs amortize to ~0.02% of a step
# GEMM). The eager fp32 rms_norm + fp32_linear chain stays reachable at
# ``=0`` for bisecting and as the non-servable fallback target.
MHC_NORM_LINEAR_FUSED = os.environ.get("XTUNER_MHC_NORM_LINEAR_FUSED", "1") != "0"
MHC_NORM_LINEAR_SPLIT = os.environ.get("XTUNER_MHC_NORM_LINEAR_SPLIT", "1") != "0"
MHC_SINKHORN_FUSED = os.environ.get("XTUNER_MHC_SINKHORN_FUSED", "1") != "0"
# Native cann_ops_transformer.mhc_post replacement for the triton hc_combine
# (XTUNER_MHC_COMBINE_BACKEND=cann). The native op consumes the fp32 sinkhorn mixes
# without re-rounding, so its numerics match the triton kernel's default fp32
# mode end to end. Falls back to the triton path when the wrapper package is
# absent or the op rejects the inputs.
MHC_COMBINE_BACKEND = os.environ.get("XTUNER_MHC_COMBINE_BACKEND", "triton").strip().lower()
if MHC_COMBINE_BACKEND not in ("triton", "cann"):
    raise ValueError(f"XTUNER_MHC_COMBINE_BACKEND must be 'triton' or 'cann', got {MHC_COMBINE_BACKEND!r}")
try:
    # The wrapper's eager entry (`ops.mhc.mhc_post.mhc_post`) routes to
    # MhcPostFunction.apply when any input requires grad, else to the raw op -- the
    # correct binding either way (the raw torch.ops packet has no backward formula
    # and would silently drop every grad).
    from cann_ops_transformer.ops.mhc.mhc_post import mhc_post as _COT_MHC_POST
except Exception:  # ImportError or lazy-binding failure: triton path stays default
    _COT_MHC_POST = None
MHC_COLLAPSE_FUSED = os.environ.get("XTUNER_MHC_COLLAPSE_FUSED", "1") != "0"
MHC_POST_FUSED = os.environ.get("XTUNER_MHC_POST_FUSED", "1") != "0"
# Precision mode of the triton hc_combine kernels (independent of which backend runs).
# ``1`` (default): post/comb stay fp32 from load through every fwd/bwd product and the
# fp32 d_post/d_comb stores -- the sinkhorn mixes are produced fp32 and the native
# cann_ops mhc_post consumes them fp32 end to end, so this mode aligns the triton
# numerics with native: the bf16 re-rounding of comb/post is the only difference
# between the two modes, and un-rounding comb's backward removes the bf16 damage
# that re-enters the sinkhorn mixes and shows up as grad_norm instability.
# ``0`` restores the HEAD-bitwise eager-replica rounding:
# bf16-grid re-rounding of the comb/post loads, bf16-rounded fwd/bwd products, and the
# bf16 round-trip forced on the fp32 d_post/d_comb accumulator stores.
# Native-path bookkeeping: one-shot engagement print and a latch so a single op-side
# rejection falls back to triton permanently for this process (the exception text is
# logged at latch time; nothing is swallowed silently).
_NATIVE_STATE: dict[str, bool] = {"engaged": False, "latched": False}


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_RSTD_D_BLOCK = 1024  # feature chunk of the per-row sum-of-squares pass
_T_TILE = 64  # token rows per MMA tile
_K_TILE = 128  # feature (reduction) chunk per MMA tile
_DX_K2_TILE = 512  # feature chunk of the d_x store pass (see _mhc_dx_dot_kernel)
_DFN_D_TILE = 512  # feature tile of the d_fn reduction
# Persistent-grid cap for the aiv-mode kernels (rstd here; the combine/collapse
# group additionally resolves it on first use via the NaN-sentinel probe below).
# With TRITON_ALL_BLOCKS_PARALLEL=1 the Ascend triton launcher clamps blockNum to the
# physical core count and replays the overflow blocks inside each core; that replay
# miscompiles these kernels at training shapes. The in-kernel strided loop
# (pid-strided over rows/tiles) keeps the per-row/per-tile math unchanged and
# restores full coverage, so any grid up to the physical block count is safe. 48 is
# the aiv physical block count, making the clamp a no-op; the cap only widens the
# rstd kernel's parallelism (1.94x vs 24).
#
# Unlike the combine/collapse kernels (probed below) and causal_conv1d, the
# norm-linear launches carry NO runtime NaN-sentinel probe: if a future
# CANN/torch_npu upgrade flips one of these binaries to aicore mode, dropped
# blocks would leave uninitialized rstd rows (silent NaN mixes) with no automatic
# degrade -- re-run the offline grid probe after any toolchain upgrade.
_MAX_PROGS = 48
_PROD_HC = 4  # the hc_mult the verbatim MindSpeed sinkhorn lane face specialises (combine/collapse are fully HC-generic; sinkhorn has a generic tile face for other pow2)
# Upper bound on the mix-projection output width MIX = (2 + hc_mult) * hc_mult: the
# forward/backward kernels allocate a [BLOCK_T=64, MIX_PAD] fp32 accumulator, and past
# MIX ~= 5120 BiShengIR fails to compile with a UB overflow (hard crash) instead of
# the graceful eager fallback the gate promises. 128 covers hc_mult <= 10; production
# is 24 (hc_mult=4).
_MAX_MIX = 128
# The servable predicate folds the four divisibility contracts into n % 1024 --
# holds only while every tile width divides the rstd tile.
assert max(_K_TILE, _DX_K2_TILE, _DFN_D_TILE) <= _RSTD_D_BLOCK
_BLOCK_D = 1024  # feature tile of the collapse per-token row loops at HC=4
_COLLAPSE_UB_ELEMS = 4096  # UB budget: the collapse launch shrinks BLOCK_D so HC * BLOCK_D <= this
_MAX_PROGS_FALLBACK = 24  # long-running production cap (aicore physical block count)
# Collapse fixed-latency floor: the persistent per-token-row grid amortizes only
# past ~2k streams (T * hc_mult) -- below that the eager chain is faster under
# the training accounting (fwd+backward per iteration), on the generic face and
# the hc4 face alike. Exported for the module-layer formulation gate, which
# applies it to the generic face only (hc4 keeps the base behaviour at any size).
COLLAPSE_MIN_GENERIC_WORK = 2048
_TRITON_MAX_PROGS: list[int | None] = [None]  # probe-resolved cap; None -> _MAX_PROGS
# Process-level device latch (same one-shot get_device() as the decoder layer's
# _MHC_FUSED_DEVICE): op entries raise on tensors from any other device -- they
# would otherwise reach the triton launchers as silent corruption.
_MHC_DEVICE = get_device()
_LOG_STATE: dict[str, bool] = {
    "combine": False,
    "collapse": False,
    "split_engaged": False,
    "split_fallback": False,
    "bwd_split_engaged": False,
}  # one-shot engagement prints
_COMBINE_BLOCK_T = 8  # token rows per combine tile ([BLOCK_T, BLOCK_D] fp32 tiles)
_COMBINE_BLOCK_D = 256  # feature tile of the combine kernels (14 live tiles ~= 112 KB UB)

# Cached scratch buffers of the fused sinkhorn op: the four column-padded
# ``[rows, hc_mult, block_align]`` temps (pad columns pre-filled once with
# their fill value) and the fully-rewritten ``comb_tmp`` intermediates. At
# 128K the op runs ~950 times per training step, and each per-call
# ``F.pad``/``torch.empty`` pair costs ~3 extra host dispatches (~1.5s/step of
# host-bound free). Only pure intermediates are cached — ``comb_flat_padded``
# stays a fresh ``torch.empty`` because the returned ``comb`` is a view of it
# and later calls would clobber tensors the autograd graph still references.
_PADDED_COMB_CACHE: dict[tuple[str, int, int, int, str, torch.dtype, float], torch.Tensor] = {}
# Single-compute-stream assumption: unlike _PADDED_COMB_CACHE, the scratch key
# has no slot dimension -- one call's forward and backward share the same
# comb_tmp entry. Safe today because every consumer fully rewrites the buffer
# before any read, both run in issue order on the same compute stream, and the
# autograd graph never references the scratch (saved tensors are only
# mixes/hc_scale/hc_base). If a multi-stream or concurrent-backward orchestration
# (e.g. exotic checkpointing) ever breaks that, add a slot dimension here.
_COMB_SCRATCH_CACHE: dict[tuple[tuple[int, ...], str, torch.dtype], torch.Tensor] = {}


# ------------------------------------------------------------------------------
# -- Norm + mix projection (fused unweighted RMSNorm + linear, rstd factoring)
# ------------------------------------------------------------------------------
@triton.jit
def _mhc_rstd_kernel(
    x_ptr,
    rstd_ptr,
    T,
    N: tl.constexpr,
    EPS,
    BLOCK_D: tl.constexpr,
):
    # One token row per strided iteration, 1D [BLOCK_D] sum-of-squares with the
    # unrolled static_range chunk loop and num_warps=4. Do not switch to a 2D
    # row-tile form: it changes the tl.sum reduction tree (different summation
    # order). The persistent grid is kept (blockify-replay guard).
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    d_off = tl.arange(0, BLOCK_D)
    for row in range(pid, T, nprogs):
        base = row.to(tl.int64) * N  # type: ignore[attr-defined] # triton: row is a device-side loop index
        ssq = tl.zeros([BLOCK_D], dtype=tl.float32)
        for d0 in tl.static_range(0, N, BLOCK_D):
            xv = tl.load(x_ptr + base + d0 + d_off).to(tl.float32)
            ssq += xv * xv
        inv = 1.0 / tl.sqrt(tl.sum(ssq) / N + EPS)
        tl.store(rstd_ptr + row, inv)


@triton.jit
def _mhc_fwd_kernel(
    x_ptr,
    w_hi_ptr,
    w_lo_ptr,
    w_lo2_ptr,
    y_ptr,
    rstd_ptr,
    T,
    N: tl.constexpr,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    j_off = tl.arange(0, MIX_PAD)
    j_mask = j_off < MIX
    for blk in range(pid, tl.cdiv(T, BLOCK_T), nprogs):
        t_off = blk * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_off < T
        t64 = t_off[:, None].to(tl.int64)
        acc = tl.zeros([BLOCK_T, MIX_PAD], dtype=tl.float32)
        for k0 in range(0, N, BLOCK_K):
            k_off = k0 + tl.arange(0, BLOCK_K)
            xv = tl.load(x_ptr + t64 * N + k_off[None, :], mask=t_mask[:, None], other=0.0)
            wv_hi = tl.load(
                w_hi_ptr + j_off[:, None].to(tl.int64) * N + k_off[None, :], mask=j_mask[:, None], other=0.0
            )
            wv_lo = tl.load(
                w_lo_ptr + j_off[:, None].to(tl.int64) * N + k_off[None, :], mask=j_mask[:, None], other=0.0
            )
            wv_l2 = tl.load(
                w_lo2_ptr + j_off[:, None].to(tl.int64) * N + k_off[None, :], mask=j_mask[:, None], other=0.0
            )
            acc += tl.dot(xv, tl.trans(wv_hi))
            acc += tl.dot(xv, tl.trans(wv_lo))
            acc += tl.dot(xv, tl.trans(wv_l2))
        inv = tl.load(rstd_ptr + t_off, mask=t_mask, other=0.0)
        tl.store(
            y_ptr + t64 * MIX + j_off[None, :],
            acc * inv[:, None],
            mask=t_mask[:, None] & j_mask[None, :],
        )


@triton.jit
def _mhc_fwd_dot_kernel(
    x_ptr,
    w_hi_ptr,
    w_lo_ptr,
    w_lo2_ptr,
    y_raw_ptr,
    T,
    N: tl.constexpr,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Cube-only half of the split forward (XTUNER_MHC_NORM_LINEAR_SPLIT=1):
    # identical K-loop and load masks to _mhc_fwd_kernel but stores the raw
    # fp32 accumulator unmasked, so the compiler emits a single AIC function
    # with no mix split and therefore no cross-half sync_block/workspace
    # handshake inside the L0C live range. Requires T % BLOCK_T == 0 (checked
    # at the call site) so the maskless store covers every valid row.
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    j_off = tl.arange(0, MIX_PAD)
    j_mask = j_off < MIX
    for blk in range(pid, tl.cdiv(T, BLOCK_T), nprogs):
        t_off = blk * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_off < T
        t64 = t_off[:, None].to(tl.int64)
        acc = tl.zeros([BLOCK_T, MIX_PAD], dtype=tl.float32)
        for k0 in range(0, N, BLOCK_K):
            k_off = k0 + tl.arange(0, BLOCK_K)
            xv = tl.load(x_ptr + t64 * N + k_off[None, :], mask=t_mask[:, None], other=0.0)
            wv_hi = tl.load(
                w_hi_ptr + j_off[:, None].to(tl.int64) * N + k_off[None, :], mask=j_mask[:, None], other=0.0
            )
            wv_lo = tl.load(
                w_lo_ptr + j_off[:, None].to(tl.int64) * N + k_off[None, :], mask=j_mask[:, None], other=0.0
            )
            wv_l2 = tl.load(
                w_lo2_ptr + j_off[:, None].to(tl.int64) * N + k_off[None, :], mask=j_mask[:, None], other=0.0
            )
            acc += tl.dot(xv, tl.trans(wv_hi))
            acc += tl.dot(xv, tl.trans(wv_lo))
            acc += tl.dot(xv, tl.trans(wv_l2))
        tl.store(y_raw_ptr + t64 * MIX_PAD + j_off[None, :], acc)


@triton.jit
def _mhc_scale_kernel(
    y_raw_ptr,
    rstd_ptr,
    y_ptr,
    T,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
):
    # AIV half of the split forward: y[t, j] = y_raw[t, j] * rstd[t] for j < MIX,
    # same fp32 multiply the fused kernel's epilogue performs (bit-exact).
    # Persistent grid per the blockify-replay guard convention.
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    j_off = tl.arange(0, MIX_PAD)
    j_mask = j_off < MIX
    for row in range(pid, T, nprogs):
        inv = tl.load(rstd_ptr + row)
        row64 = row.to(tl.int64)  # type: ignore[attr-defined] # triton: row is a device-side loop index
        acc = tl.load(y_raw_ptr + row64 * MIX_PAD + j_off)
        tl.store(y_ptr + row64 * MIX + j_off, acc * inv, mask=j_mask)


@triton.jit
def _mhc_dfn_dot_kernel(
    dm_scaled_ptr,
    x_ptr,
    dw_raw_ptr,
    T,
    N: tl.constexpr,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Cube-only half of the split d_fn backward:
    # identical D-tile / T-loop structure and accumulation order across calls.
    # Consumes the fp32 ``dm_scaled = dm * rstd`` (precomputed by the caller) and
    # the bf16 x directly in a single fp32 dot -- full fp32 operand precision, no
    # hi-lo splitting needed in the backward. Stores the raw fp32 accumulator
    # row-masked (single AIC function, no cross-half handshake inside the L0C live
    # range).
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    j_off = tl.arange(0, MIX_PAD)
    j_mask = j_off < MIX
    for blk in range(pid, N // BLOCK_D, nprogs):
        d_off = blk * BLOCK_D + tl.arange(0, BLOCK_D)
        acc = tl.zeros([MIX_PAD, BLOCK_D], dtype=tl.float32)
        for t0 in range(0, T, BLOCK_T):
            t_off = t0 + tl.arange(0, BLOCK_T)
            t_mask = t_off < T
            t64 = t_off[:, None].to(tl.int64)
            dm = tl.load(dm_scaled_ptr + t64 * MIX + j_off[None, :], mask=t_mask[:, None] & j_mask[None, :], other=0.0)
            xv = tl.load(x_ptr + t64 * N + d_off[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            acc += tl.dot(tl.trans(dm), xv)
        tl.store(dw_raw_ptr + j_off[:, None].to(tl.int64) * N + d_off[None, :], acc)


@triton.jit
def _mhc_dx_dot_kernel(
    dm_ptr,
    w_ptr,
    g_ptr,
    T,
    N: tl.constexpr,
    MIX: tl.constexpr,
    MIX_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K2: tl.constexpr,
):
    # Cube-only half of the split d_x backward:
    # emits the rank-MIX product ``g = dm @ w`` as a full [T, N] fp32 buffer --
    # the exact dot the fused kernel recomputes chunk-wise in both passes (the
    # reduction runs over MIX, so the tile width is bit-free). Single fp32 dot:
    # both operands full fp32 (dm is the incoming fp32 grad, w the fp32 master
    # saved from the forward). Stores the fp32 accumulator row-masked (single
    # AIC function, no cross-half handshake inside the L0C live range).
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    j_off = tl.arange(0, MIX_PAD)
    j_mask = j_off < MIX
    for blk in range(pid, tl.cdiv(T, BLOCK_T), nprogs):
        t_off = blk * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_off < T
        t64 = t_off[:, None].to(tl.int64)
        dm = tl.load(dm_ptr + t64 * MIX + j_off[None, :], mask=t_mask[:, None] & j_mask[None, :], other=0.0)
        for k0 in range(0, N, BLOCK_K2):
            k_off = k0 + tl.arange(0, BLOCK_K2)
            wv = tl.load(w_ptr + j_off[:, None].to(tl.int64) * N + k_off[None, :], mask=j_mask[:, None], other=0.0)
            g = tl.dot(dm, wv)
            tl.store(g_ptr + t64 * N + k_off[None, :], g, mask=t_mask[:, None])


@triton.jit
def _mhc_dx_apply_kernel(
    g_ptr,
    x_ptr,
    rstd_ptr,
    dx_ptr,
    T,
    N: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_K2: tl.constexpr,
):
    # AIV half of the split d_x backward: consumes the cube kernel's [T, N] fp32
    # ``g`` buffer and replicates both fused-kernel passes -- pass 1 sums
    # ``g * x`` over BLOCK_K chunks (this chunk width fixes the ``s`` reduction
    # order), pass 2 stores ``dx = g * inv - x * scale``.
    # Pass 2 is elementwise so its chunk width is bit-free: unlike the fused
    # kernel (whose ``g`` comes from the L0C accumulator), both ``g`` and ``x``
    # are UB-resident global loads here and BiShengIR double-buffers them, so
    # 512-wide fp32 tiles overflow the UB budget -- the launch site passes 128.
    # All reads/writes are plain global-memory traffic; no cube work, no L0C.
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for blk in range(pid, tl.cdiv(T, BLOCK_T), nprogs):
        t_off = blk * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_off < T
        t64 = t_off[:, None].to(tl.int64)
        inv = tl.load(rstd_ptr + t_off, mask=t_mask)
        # pass 1: s = <g, x> over the full row (same BLOCK_K sum tree as the fused kernel)
        s = tl.zeros([BLOCK_T], dtype=tl.float32)
        for k0 in range(0, N, BLOCK_K):
            k_off = k0 + tl.arange(0, BLOCK_K)
            g = tl.load(g_ptr + t64 * N + k_off[None, :], mask=t_mask[:, None], other=0.0)
            xv = tl.load(x_ptr + t64 * N + k_off[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            s += tl.sum(g * xv, axis=1)
        scale = s * inv * inv * inv / N
        # pass 2: dx = g * inv - x * scale
        for k0 in range(0, N, BLOCK_K2):
            k_off = k0 + tl.arange(0, BLOCK_K2)
            g = tl.load(g_ptr + t64 * N + k_off[None, :], mask=t_mask[:, None], other=0.0)
            xv = tl.load(x_ptr + t64 * N + k_off[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            tl.store(
                dx_ptr + t64 * N + k_off[None, :],
                (g * inv[:, None] - xv * scale[:, None]).to(dx_ptr.dtype.element_ty),
                mask=t_mask[:, None],
            )


# ------------------------------------------------------------------------------
# -- Split-Sinkhorn (MindSpeed-MM port): kernels, caches, autograd op
# ------------------------------------------------------------------------------
if hasattr(tl, "extract_slice"):
    extract_slice, insert_slice = tl.extract_slice, tl.insert_slice
else:
    from triton.language.extra.cann.extension import (  # type: ignore[no-redef]
        extract_slice,
        insert_slice,
    )


def mhc_norm_linear_servable(x2d: Tensor, w: Tensor) -> bool:
    """Shape contract of the fused norm+linear kernels.

    Only the conditions whose violation the op cannot self-heal are checked: a
    mismatched weight width (silent OOB reads), a mix width past ``_MAX_MIX``
    (UB-overflow compile crash) and a flattened width that is not a multiple of
    the rstd tile (OOB tail reads). Everything else is served or fails loudly:
    layout is normalized by the op (no-op ``contiguous`` copies), a zero token
    count yields a correct empty result, non-2D inputs die at the shape unpack,
    any float ``w`` rides the hi-lo split (bf16 ``w`` reduces to the eager single
    MMA), and the ``x`` bf16 requirement stays because ``tl.dot`` needs matching
    operand dtypes (a capability limit, so non-bf16 ``x`` falls back to eager).

    Device is NOT judged here: the module layer (``mhc.py``) routes once per
    process (``get_device``).

    Args:
        x2d (Tensor): Flattened stream activations ``[T, H*D]`` bf16.
        w (Tensor): Mix projection weight ``[MIX, H*D]`` (fp32 master, or any
            float dtype whose hi-lo reconstruction the op splits exactly).

    Returns:
        bool: ``True`` when the fused path can serve the request.
    """
    n = x2d.shape[-1]
    return bool(
        x2d.dtype == torch.bfloat16
        and w.shape[-1] == n
        and w.shape[0] <= _MAX_MIX
        # All four tile constants (_RSTD_D_BLOCK/_K_TILE/_DX_K2_TILE/_DFN_D_TILE =
        # 1024/128/512/512) divide 1024, so one check covers the four divisibility
        # contracts; revisit if any tile grows beyond it.
        and n % _RSTD_D_BLOCK == 0
    )


class _MhcNormLinearFn(torch.autograd.Function):
    """Fused unweighted-RMSNorm + linear producing the mHC mix logits.

    Forward: the fp32 master weight is split host-side in the autograd Function
    into three bf16 segments (``w = w_hi + w_lo + w_lo2``, ~25 effective
    mantissa bits -- beyond fp32's 24), three MMAs per k-tile sharing one x
    tile load; the reconstruction is bitwise exact. Backward: full-fp32 single
    dots -- dm (the incoming fp32 grad) and w (the fp32 master saved from the
    forward) feed the GEMMs directly, no splitting needed (at K=MIX the short
    reduction makes one fp32 dot both exact and fastest). ``d_w`` is the exact
    fp32 linear-gradient ``(dm * rstd)^T @ x`` -- linear in ``w``, so the
    split does not change its formula.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, x2d: Tensor, w: Tensor, eps: float
    ) -> Tensor:
        tokens, n = x2d.shape
        mix = w.shape[0]
        mix_pad = max(triton.next_power_of_2(mix), 16)
        # Layout self-healing: no-op copies for production's packed tensors; exotic
        # strides are normalized once here instead of being rejected at the caller.
        x2d = x2d.contiguous()
        w = w.contiguous()
        rstd = torch.empty((tokens,), dtype=torch.float32, device=x2d.device)
        _mhc_rstd_kernel[(min(tokens, _MAX_PROGS),)](
            x2d, rstd, tokens, N=n, EPS=eps, BLOCK_D=_RSTD_D_BLOCK, num_warps=4
        )
        w_hi = w.to(torch.bfloat16)
        w_lo = (w - w_hi.to(torch.float32)).to(torch.bfloat16)
        w_lo2 = (w - w_hi.to(torch.float32) - w_lo.to(torch.float32)).to(torch.bfloat16)
        y = torch.empty((tokens, mix), dtype=torch.float32, device=x2d.device)
        if MHC_NORM_LINEAR_SPLIT and tokens % _T_TILE == 0:
            if not _LOG_STATE["split_engaged"]:
                _LOG_STATE["split_engaged"] = True
                print(
                    f"[glm53] mhc_norm_linear fwd split engaged: tokens={tokens}, n={n}, mix={mix}, w=fp32 hi-lo",
                    flush=True,
                )
            y_raw = torch.empty((tokens, mix_pad), dtype=torch.float32, device=x2d.device)
            _mhc_fwd_dot_kernel[(min(triton.cdiv(tokens, _T_TILE), _MAX_PROGS),)](
                x2d,
                w_hi,
                w_lo,
                w_lo2,
                y_raw,
                tokens,
                N=n,
                MIX=mix,
                MIX_PAD=mix_pad,
                BLOCK_T=_T_TILE,
                BLOCK_K=_K_TILE,
                num_warps=4,
            )
            _mhc_scale_kernel[(min(tokens, _MAX_PROGS),)](
                y_raw, rstd, y, tokens, MIX=mix, MIX_PAD=mix_pad, num_warps=4
            )
        else:
            if MHC_NORM_LINEAR_SPLIT and not _LOG_STATE["split_fallback"]:
                _LOG_STATE["split_fallback"] = True
                print(
                    f"[glm53] mhc_norm_linear split engaged but tokens={tokens} not a multiple of "
                    f"{_T_TILE}; falling back to the fused mix kernel",
                    flush=True,
                )
            _mhc_fwd_kernel[(min(triton.cdiv(tokens, _T_TILE), _MAX_PROGS),)](
                x2d,
                w_hi,
                w_lo,
                w_lo2,
                y,
                rstd,
                tokens,
                N=n,
                MIX=mix,
                MIX_PAD=mix_pad,
                BLOCK_T=_T_TILE,
                BLOCK_K=_K_TILE,
                num_warps=4,
            )
        ctx.w_dtype = w.dtype  # type: ignore[attr-defined]
        ctx.save_for_backward(x2d, w.float(), rstd)  # type: ignore[attr-defined]
        return y

    @staticmethod
    @once_differentiable
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, dmixes: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None, None]:
        if dmixes is None:
            return None, None, None
        x2d, w, rstd = ctx.saved_tensors  # type: ignore[attr-defined]
        tokens, n = x2d.shape
        mix = w.shape[0]
        mix_pad = max(triton.next_power_of_2(mix), 16)
        dm = dmixes.reshape(tokens, mix).contiguous()
        if not _LOG_STATE["bwd_split_engaged"]:
            _LOG_STATE["bwd_split_engaged"] = True
            print(
                f"[glm53] mhc_norm_linear bwd split engaged: tokens={tokens}, n={n}, mix={mix}, w=fp32 hi-lo",
                flush=True,
            )
        d_w = None
        if ctx.needs_input_grad[1]:  # type: ignore[attr-defined]
            # d_fn: fp32 operands, single dot (see the class docstring); the
            # row-masked kernel serves any token count.
            dm_scaled = dm * rstd[:, None]
            dw_raw = torch.empty((mix_pad, n), dtype=torch.float32, device=x2d.device)
            _mhc_dfn_dot_kernel[(min(n // _DFN_D_TILE, _MAX_PROGS),)](
                dm_scaled,
                x2d,
                dw_raw,
                tokens,
                N=n,
                MIX=mix,
                MIX_PAD=mix_pad,
                BLOCK_T=_T_TILE,
                BLOCK_D=_DFN_D_TILE,
                num_warps=8,
            )
            d_w = torch.empty((mix, n), dtype=torch.float32, device=x2d.device)
            d_w.copy_(dw_raw[:mix])
            # w may be any float dtype now (fp32 master, or bf16/fp16 whose hi-lo
            # reconstruction stays exact); autograd expects the leaf's dtype.
            d_w = d_w.to(ctx.w_dtype)  # type: ignore[attr-defined]
        d_x = None
        if ctx.needs_input_grad[0]:  # type: ignore[attr-defined]
            # fp32 operands, single dot (see the class docstring): a cube-only
            # GEMM materialises the full [T, N] ``g`` (256 MB at the production
            # shape), then an AIV kernel applies both passes over the buffer with
            # identical chunk widths and reduction orders.
            g_raw = torch.empty((tokens, n), dtype=torch.float32, device=x2d.device)
            _mhc_dx_dot_kernel[(min(triton.cdiv(tokens, _T_TILE), _MAX_PROGS),)](
                dm,
                w,
                g_raw,
                tokens,
                N=n,
                MIX=mix,
                MIX_PAD=mix_pad,
                BLOCK_T=_T_TILE,
                BLOCK_K2=_DX_K2_TILE,
                num_warps=4,
            )
            d_x = torch.empty_like(x2d)
            _mhc_dx_apply_kernel[(min(triton.cdiv(tokens, _T_TILE), _MAX_PROGS),)](
                g_raw,
                x2d,
                rstd,
                d_x,
                tokens,
                N=n,
                BLOCK_T=_T_TILE,
                BLOCK_K=_K_TILE,
                BLOCK_K2=_K_TILE,
                num_warps=4,
            )
        return d_x, d_w, None


def mhc_norm_linear(x2d: Tensor, w: Tensor, eps: float) -> Tensor:
    """Fused mHC input-norm + mix projection.

    Pure fused entry: the caller (``mhc.py`` ``hc_pre``) gates it with
    ``MHC_NORM_LINEAR_FUSED`` and :func:`mhc_norm_linear_servable`; feeding an
    out-of-contract tensor here is undefined (no runtime guard).

    Args:
        x2d (Tensor): Flattened stream activations ``[T, H*D]`` bf16.
        w (Tensor): Mix projection weight ``[MIX, H*D]`` (the fp32 master
            ``hc_fn`` as-is, or any float dtype whose hi-lo reconstruction
            splits exactly; cast back to the leaf dtype in backward).
        eps (float): RMSNorm epsilon.

    Returns:
        Tensor: Mix logits ``[T, MIX]`` fp32.
    """
    return _MhcNormLinearFn.apply(x2d, w, eps)


@triton.jit
def _hc_split_sinkhorn_kernel_part1(
    # Input/output tensor pointers
    mixes_ptr,
    hc_scale_ptr,
    hc_base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    # Dimension parameters
    batch_seq_size,
    # Constant parameters
    eps: tl.constexpr,
    feat_dim: tl.constexpr,
    # Block size (compile-time constant)
    hc_mult: tl.constexpr,
    group: tl.constexpr,
):
    """Core computation for HC-Split Sinkhorn (Pre/Post components).

    Each program processes ``group`` (batch, seq) samples: the sigmoid pre /
    post streams and the raw comb logits are split out of ``mixes``.

    Args:
        mixes_ptr: Input tensor mixes [batch_seq_size, feat_dim].
        hc_scale_ptr: Scale tensor [3] (pre / post / comb).
        hc_base_ptr: Base tensor [(2+hc_mult)*hc_mult].
        pre_ptr: Output pre tensor [batch_seq_size, hc_mult].
        post_ptr: Output post tensor [batch_seq_size, hc_mult].
        comb_ptr: Output comb logits tensor [batch_seq_size, hc_mult*hc_mult].
        batch_seq_size: Total number of (batch, seq) samples (b*s).
        eps: Small constant to avoid division by zero.
        feat_dim: Total feature dimension (2+hc_mult)*hc_mult.
        hc_mult: HC dimension size (typically 4).
        group: Number of samples processed per program.
    """
    ar4 = tl.arange(0, hc_mult)
    arange_val = tl.arange(0, hc_mult * hc_mult)

    # Calculate program IDs for grouped processing
    pid0 = tl.program_id(0) * group
    pids = pid0 + tl.arange(0, group)
    pid_mask = pids < batch_seq_size

    # Calculate memory offsets for each sample
    pid_comb_off = pids[:, None] * hc_mult * hc_mult
    pid_feat_off = pids[:, None] * feat_dim
    pid_hc_off = pids[:, None] * hc_mult

    # Load scale parameters (pre/post/comb)
    scale_pre = tl.load(hc_scale_ptr + 0)
    scale_post = tl.load(hc_scale_ptr + 1)
    scale_comb = tl.load(hc_scale_ptr + 2)

    # Load base parameters
    base_pre = tl.load(hc_base_ptr + ar4)
    base_post = tl.load(hc_base_ptr + hc_mult + ar4)
    base_comb = tl.load(hc_base_ptr + 2 * hc_mult + arange_val)

    # Load mixes tensor slices for pre/post/comb
    mixes_pre = tl.load(mixes_ptr + pid_feat_off + ar4[None, :], mask=pid_mask[:, None], other=0.0)
    mixes_post = tl.load(mixes_ptr + pid_feat_off + (hc_mult + ar4)[None, :], mask=pid_mask[:, None], other=0.0)
    mixes_comb = tl.load(
        mixes_ptr + pid_feat_off[:, :, None] + (2 * hc_mult + arange_val)[None, :],
        mask=pid_mask[:, None, None],
        other=0.0,
    )

    # Compute pre tensor with sigmoid activation
    pre = tl.sigmoid(mixes_pre * scale_pre + base_pre[None, :]) + eps
    tl.store(pre_ptr + pid_hc_off + ar4[None, :], pre, mask=pid_mask[:, None])

    # Compute post tensor with sigmoid activation
    post = 2.0 * tl.sigmoid(mixes_post * scale_post + base_post[None, :])
    tl.store(post_ptr + pid_hc_off + ar4[None, :], post, mask=pid_mask[:, None])

    # Compute comb logits and store
    comb = mixes_comb * scale_comb + base_comb[None, :]
    comb_flat = tl.reshape(comb, (group, hc_mult * hc_mult))
    tl.store(comb_ptr + pid_comb_off + arange_val[None, :], comb_flat, mask=pid_mask[:, None])


@triton.jit
def _hc_split_sinkhorn_kernel_part2(
    # Input/output tensor pointers
    comb_tmp_ptr,
    comb_ptr,
    # Dimension parameters
    batch_seq_size,
    hc_mult: tl.constexpr,
    sinkhorn_iters: tl.constexpr,
    # Constant parameters
    eps: tl.constexpr,
    group: tl.constexpr,
    BLOCK_ALIGN: tl.constexpr = 8,
):
    """Core computation for HC-Split Sinkhorn (Comb component).

    Bitwise replica of the eager Sinkhorn chain (``hc_split_sinkhorn``): the
    first row pass is the ``torch.softmax`` face (exp(x - rowmax) over a
    sequential 4-lane sum, ``+ eps`` after), then alternating row / column
    normalisation for ``sinkhorn_iters`` rounds with the probed torch.sum
    reduction orders -- all on chip (the eager fallback issues ~5 tiny
    elementwise kernels per iteration).

    Args:
        comb_tmp_ptr: Temporary comb logits tensor [batch_seq_size, hc_mult*BLOCK_ALIGN].
        comb_ptr: Output comb tensor [batch_seq_size, hc_mult*BLOCK_ALIGN].
        batch_seq_size: Total number of (batch, seq) samples (b*s).
        hc_mult: HC dimension size (typically 4).
        sinkhorn_iters: Number of Sinkhorn normalization iterations.
        eps: Small constant to avoid division by zero.
        group: Number of samples processed per program.
        BLOCK_ALIGN: Compile-time constant for memory alignment (typically 8).
    """
    # Calculate program IDs for grouped processing
    pid0 = tl.program_id(0) * group
    pids = pid0 + tl.arange(0, group)
    pid_mask = pids < batch_seq_size

    # Column-offset layout for the padded comb row
    pid_comb_off = pids * (hc_mult * BLOCK_ALIGN)

    # Bitwise replica of the eager face (``hc_split_sinkhorn``), probed on this
    # fleet: torch.softmax(dim=-1) = exp(x - rowmax) over a
    # *sequential* 4-lane sum, with the eager ``+ eps`` applied *after* the
    # softmax; torch.sum(dim=-1) on the contiguous rows (rounds 2+) is a pair
    # tree; torch.sum(dim=-2) across rows is sequential; tl.exp is bitwise
    # torch.exp. Every reduction below is therefore an explicit per-lane chain
    # over the hc_mult*hc_mult real lanes (no tl.sum -- its tree shape is not
    # part of the contract), one named [group] vector per lane (triton-ascend
    # rejects python lists inside jit). The BLOCK_ALIGN pad columns are never
    # loaded; they are stored as exact zeros (unread downstream -- the returned
    # comb is the ``[..., :hc_mult]`` slice view -- kept zero for buffer
    # byte-state parity with the previous kernel).
    v00 = tl.load(comb_tmp_ptr + pid_comb_off + 0 * BLOCK_ALIGN + 0, mask=pid_mask, other=0.0)
    v01 = tl.load(comb_tmp_ptr + pid_comb_off + 0 * BLOCK_ALIGN + 1, mask=pid_mask, other=0.0)
    v02 = tl.load(comb_tmp_ptr + pid_comb_off + 0 * BLOCK_ALIGN + 2, mask=pid_mask, other=0.0)
    v03 = tl.load(comb_tmp_ptr + pid_comb_off + 0 * BLOCK_ALIGN + 3, mask=pid_mask, other=0.0)
    v10 = tl.load(comb_tmp_ptr + pid_comb_off + 1 * BLOCK_ALIGN + 0, mask=pid_mask, other=0.0)
    v11 = tl.load(comb_tmp_ptr + pid_comb_off + 1 * BLOCK_ALIGN + 1, mask=pid_mask, other=0.0)
    v12 = tl.load(comb_tmp_ptr + pid_comb_off + 1 * BLOCK_ALIGN + 2, mask=pid_mask, other=0.0)
    v13 = tl.load(comb_tmp_ptr + pid_comb_off + 1 * BLOCK_ALIGN + 3, mask=pid_mask, other=0.0)
    v20 = tl.load(comb_tmp_ptr + pid_comb_off + 2 * BLOCK_ALIGN + 0, mask=pid_mask, other=0.0)
    v21 = tl.load(comb_tmp_ptr + pid_comb_off + 2 * BLOCK_ALIGN + 1, mask=pid_mask, other=0.0)
    v22 = tl.load(comb_tmp_ptr + pid_comb_off + 2 * BLOCK_ALIGN + 2, mask=pid_mask, other=0.0)
    v23 = tl.load(comb_tmp_ptr + pid_comb_off + 2 * BLOCK_ALIGN + 3, mask=pid_mask, other=0.0)
    v30 = tl.load(comb_tmp_ptr + pid_comb_off + 3 * BLOCK_ALIGN + 0, mask=pid_mask, other=0.0)
    v31 = tl.load(comb_tmp_ptr + pid_comb_off + 3 * BLOCK_ALIGN + 1, mask=pid_mask, other=0.0)
    v32 = tl.load(comb_tmp_ptr + pid_comb_off + 3 * BLOCK_ALIGN + 2, mask=pid_mask, other=0.0)
    v33 = tl.load(comb_tmp_ptr + pid_comb_off + 3 * BLOCK_ALIGN + 3, mask=pid_mask, other=0.0)

    # Round 1, row pass: the torch.softmax face (sequential column sum, no eps
    # in the denominator), then the eager ``+ eps``.
    m0 = tl.maximum(tl.maximum(v00, v01), tl.maximum(v02, v03))
    e00 = tl.exp(v00 - m0)
    e01 = tl.exp(v01 - m0)
    e02 = tl.exp(v02 - m0)
    e03 = tl.exp(v03 - m0)
    s0 = ((e00 + e01) + e02) + e03
    v00 = e00 / s0 + eps
    v01 = e01 / s0 + eps
    v02 = e02 / s0 + eps
    v03 = e03 / s0 + eps
    m1 = tl.maximum(tl.maximum(v10, v11), tl.maximum(v12, v13))
    e10 = tl.exp(v10 - m1)
    e11 = tl.exp(v11 - m1)
    e12 = tl.exp(v12 - m1)
    e13 = tl.exp(v13 - m1)
    s1 = ((e10 + e11) + e12) + e13
    v10 = e10 / s1 + eps
    v11 = e11 / s1 + eps
    v12 = e12 / s1 + eps
    v13 = e13 / s1 + eps
    m2 = tl.maximum(tl.maximum(v20, v21), tl.maximum(v22, v23))
    e20 = tl.exp(v20 - m2)
    e21 = tl.exp(v21 - m2)
    e22 = tl.exp(v22 - m2)
    e23 = tl.exp(v23 - m2)
    s2 = ((e20 + e21) + e22) + e23
    v20 = e20 / s2 + eps
    v21 = e21 / s2 + eps
    v22 = e22 / s2 + eps
    v23 = e23 / s2 + eps
    m3 = tl.maximum(tl.maximum(v30, v31), tl.maximum(v32, v33))
    e30 = tl.exp(v30 - m3)
    e31 = tl.exp(v31 - m3)
    e32 = tl.exp(v32 - m3)
    e33 = tl.exp(v33 - m3)
    s3 = ((e30 + e31) + e32) + e33
    v30 = e30 / s3 + eps
    v31 = e31 / s3 + eps
    v32 = e32 / s3 + eps
    v33 = e33 / s3 + eps

    # Round 1, column pass: sequential across rows (torch.sum(dim=-2) face).
    c0 = ((v00 + v10) + v20) + v30
    v00 = v00 / (c0 + eps)
    v10 = v10 / (c0 + eps)
    v20 = v20 / (c0 + eps)
    v30 = v30 / (c0 + eps)
    c1 = ((v01 + v11) + v21) + v31
    v01 = v01 / (c1 + eps)
    v11 = v11 / (c1 + eps)
    v21 = v21 / (c1 + eps)
    v31 = v31 / (c1 + eps)
    c2 = ((v02 + v12) + v22) + v32
    v02 = v02 / (c2 + eps)
    v12 = v12 / (c2 + eps)
    v22 = v22 / (c2 + eps)
    v32 = v32 / (c2 + eps)
    c3 = ((v03 + v13) + v23) + v33
    v03 = v03 / (c3 + eps)
    v13 = v13 / (c3 + eps)
    v23 = v23 / (c3 + eps)
    v33 = v33 / (c3 + eps)

    # Rounds 2..iters: row pass with the contiguous-sum pair tree
    # (torch.sum(dim=-1) face), column pass sequential as above.
    for _ in range(sinkhorn_iters - 1):
        s0 = (v00 + v01) + (v02 + v03)
        v00 = v00 / (s0 + eps)
        v01 = v01 / (s0 + eps)
        v02 = v02 / (s0 + eps)
        v03 = v03 / (s0 + eps)
        s1 = (v10 + v11) + (v12 + v13)
        v10 = v10 / (s1 + eps)
        v11 = v11 / (s1 + eps)
        v12 = v12 / (s1 + eps)
        v13 = v13 / (s1 + eps)
        s2 = (v20 + v21) + (v22 + v23)
        v20 = v20 / (s2 + eps)
        v21 = v21 / (s2 + eps)
        v22 = v22 / (s2 + eps)
        v23 = v23 / (s2 + eps)
        s3 = (v30 + v31) + (v32 + v33)
        v30 = v30 / (s3 + eps)
        v31 = v31 / (s3 + eps)
        v32 = v32 / (s3 + eps)
        v33 = v33 / (s3 + eps)
        c0 = ((v00 + v10) + v20) + v30
        v00 = v00 / (c0 + eps)
        v10 = v10 / (c0 + eps)
        v20 = v20 / (c0 + eps)
        v30 = v30 / (c0 + eps)
        c1 = ((v01 + v11) + v21) + v31
        v01 = v01 / (c1 + eps)
        v11 = v11 / (c1 + eps)
        v21 = v21 / (c1 + eps)
        v31 = v31 / (c1 + eps)
        c2 = ((v02 + v12) + v22) + v32
        v02 = v02 / (c2 + eps)
        v12 = v12 / (c2 + eps)
        v22 = v22 / (c2 + eps)
        v32 = v32 / (c2 + eps)
        c3 = ((v03 + v13) + v23) + v33
        v03 = v03 / (c3 + eps)
        v13 = v13 / (c3 + eps)
        v23 = v23 / (c3 + eps)
        v33 = v33 / (c3 + eps)

    # Store the real lanes; pad columns hold exact zeros.
    z = tl.zeros([group], dtype=tl.float32)
    tl.store(comb_ptr + pid_comb_off + 0 * BLOCK_ALIGN + 0, v00, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 0 * BLOCK_ALIGN + 1, v01, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 0 * BLOCK_ALIGN + 2, v02, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 0 * BLOCK_ALIGN + 3, v03, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 0 * BLOCK_ALIGN + 4, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 0 * BLOCK_ALIGN + 5, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 0 * BLOCK_ALIGN + 6, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 0 * BLOCK_ALIGN + 7, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 1 * BLOCK_ALIGN + 0, v10, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 1 * BLOCK_ALIGN + 1, v11, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 1 * BLOCK_ALIGN + 2, v12, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 1 * BLOCK_ALIGN + 3, v13, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 1 * BLOCK_ALIGN + 4, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 1 * BLOCK_ALIGN + 5, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 1 * BLOCK_ALIGN + 6, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 1 * BLOCK_ALIGN + 7, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 2 * BLOCK_ALIGN + 0, v20, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 2 * BLOCK_ALIGN + 1, v21, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 2 * BLOCK_ALIGN + 2, v22, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 2 * BLOCK_ALIGN + 3, v23, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 2 * BLOCK_ALIGN + 4, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 2 * BLOCK_ALIGN + 5, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 2 * BLOCK_ALIGN + 6, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 2 * BLOCK_ALIGN + 7, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 3 * BLOCK_ALIGN + 0, v30, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 3 * BLOCK_ALIGN + 1, v31, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 3 * BLOCK_ALIGN + 2, v32, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 3 * BLOCK_ALIGN + 3, v33, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 3 * BLOCK_ALIGN + 4, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 3 * BLOCK_ALIGN + 5, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 3 * BLOCK_ALIGN + 6, z, mask=pid_mask)
    tl.store(comb_ptr + pid_comb_off + 3 * BLOCK_ALIGN + 7, z, mask=pid_mask)


@triton.jit
def _hc_sinkhorn_norm_kernel(
    comb_tmp_ptr,
    comb_ptr,
    batch_seq_size,
    hc_mult: tl.constexpr,
    sinkhorn_iters: tl.constexpr,
    eps: tl.constexpr,
    group: tl.constexpr,
    BLOCK_ALIGN: tl.constexpr,
):
    # HC-generic tile face of the Sinkhorn projection (pow2 hc_mult != 4). The
    # hc_mult == 4 production path keeps the verbatim MindSpeed lane kernel with its
    # hand-replicated torch reduction orders; this face runs the same math with tile
    # reductions (tl.max / tl.sum), so it is band-equal to the eager chain, not
    # bitwise. The backward replays its own reduction face -- the resulting O(eps)
    # fwd/bwd formula term is the same accepted class as the HC=4 face's.
    ar = tl.arange(0, hc_mult * hc_mult)
    pid0 = tl.program_id(0) * group
    pids = pid0 + tl.arange(0, group)
    pid_mask = pids < batch_seq_size
    logits = tl.load(
        comb_tmp_ptr + pids[:, None] * (hc_mult * hc_mult) + ar[None, :], mask=pid_mask[:, None], other=0.0
    ).to(tl.float32)
    K = tl.reshape(logits, (group, hc_mult, hc_mult))
    j_off = tl.arange(0, BLOCK_ALIGN)
    # Round 1: row softmax (exp(x - rowmax), + eps applied after), then the column
    # pass -- the eager hc_split_sinkhorn face with tile reductions.
    row_max = tl.max(K, axis=2)
    E = tl.exp(K - row_max[:, :, None])
    s = tl.sum(E, axis=2)
    K = E / s[:, :, None] + eps
    c = tl.sum(K, axis=1)
    K = K / (c + eps)[:, None, :]
    for _ in range(sinkhorn_iters - 1):
        r = tl.sum(K, axis=2)
        K = K / (r + eps)[:, :, None]
        c = tl.sum(K, axis=1)
        K = K / (c + eps)[:, None, :]
    for i in tl.static_range(hc_mult):
        k_row = tl.reshape(extract_slice(K, [0, i, 0], [group, 1, hc_mult], [1, 1, 1]), (group, hc_mult))
        zt = tl.zeros([group, BLOCK_ALIGN], dtype=tl.float32)
        zt = insert_slice(ful=zt, sub=k_row, offsets=[0, 0], sizes=[group, hc_mult], strides=[1, 1])
        tl.store(
            comb_ptr + pids[:, None] * (hc_mult * BLOCK_ALIGN) + i * BLOCK_ALIGN + j_off[None, :],
            zt,
            mask=pid_mask[:, None],
        )


@triton.jit
def _hc_split_sinkhorn_backward_kernel_part1(
    # Input gradient pointers
    grad_pre_ptr,
    grad_post_ptr,
    # Forward input pointers
    mixes_ptr,
    hc_scale_ptr,
    hc_base_ptr,
    # Output gradient pointers
    comb_tmp_ptr,
    grad_mixes_ptr,
    grad_hc_scale_ptr,
    grad_hc_base_ptr,
    batch_seq_size,
    hc_mult: tl.constexpr = 4,
    group: tl.constexpr = 32,
):
    """Gradients for the Pre/Post components of HC-Split Sinkhorn.

    Calculates gradients for the sigmoid-transformed pre / post tensors and
    atomically accumulates the gradients for ``hc_scale`` / ``hc_base``; also
    re-emits the comb logits for the part2 backward kernel.

    Args:
        grad_pre_ptr: Gradient tensor for the pre output [batch_seq_size, hc_mult].
        grad_post_ptr: Gradient tensor for the post output [batch_seq_size, hc_mult].
        mixes_ptr: Forward input mixes tensor [batch_seq_size, (2+hc_mult)*hc_mult].
        hc_scale_ptr: Forward input scale tensor [3].
        hc_base_ptr: Forward input base tensor [(2+hc_mult)*hc_mult].
        comb_tmp_ptr: Output comb logits for the part2 backward kernel.
        grad_mixes_ptr: Output gradient tensor for the mixes input (pre/post slots).
        grad_hc_scale_ptr: Output gradient tensor for hc_scale (atomic add).
        grad_hc_base_ptr: Output gradient tensor for hc_base (atomic add).
        batch_seq_size: Total number of (batch, seq) samples (b*s).
        hc_mult: HC dimension size (default=4).
        group: Number of samples processed per program (default=32).
    """
    feat_dim = (2 + hc_mult) * hc_mult
    arange_val = tl.arange(0, hc_mult * hc_mult)

    # Calculate program IDs for grouped processing
    pid0 = tl.program_id(0) * group
    pids = pid0 + tl.arange(0, group)
    pid_mask = pids < batch_seq_size

    # Memory offset calculations
    pid_comb_off = pids[:, None] * hc_mult * hc_mult
    pid_feat_off = pids[:, None] * feat_dim
    pid_hc_off = pids[:, None] * hc_mult
    ar4 = tl.arange(0, hc_mult)

    # Load scale parameters
    scale_pre = tl.load(hc_scale_ptr + 0)
    scale_post = tl.load(hc_scale_ptr + 1)
    scale_comb = tl.load(hc_scale_ptr + 2)

    # Load forward input slices
    pre_slice = tl.load(mixes_ptr + pid_feat_off + ar4[None, :], mask=pid_mask[:, None], other=0.0)
    post_slice = tl.load(mixes_ptr + pid_feat_off + (hc_mult + ar4)[None, :], mask=pid_mask[:, None], other=0.0)
    comb_slice = tl.load(
        mixes_ptr + pid_feat_off + (2 * hc_mult + arange_val)[None, :], mask=pid_mask[:, None], other=0.0
    )

    # Load base parameters
    base_pre = tl.load(hc_base_ptr + ar4)
    base_post = tl.load(hc_base_ptr + hc_mult + ar4)
    base_comb = tl.load(hc_base_ptr + 2 * hc_mult + arange_val)

    # Compute gradients for pre component
    pre_input = pre_slice * scale_pre + base_pre[None, :]
    sigmoid_pre = tl.sigmoid(pre_input)
    sigmoid_deriv = sigmoid_pre * (1.0 - sigmoid_pre)
    grad_pre = tl.load(grad_pre_ptr + pid_hc_off + ar4[None, :], mask=pid_mask[:, None], other=0.0)
    grad_pre_input = grad_pre * sigmoid_deriv

    # Update gradients for mixes (pre slice)
    tl.store(grad_mixes_ptr + pid_feat_off + ar4[None, :], grad_pre_input * scale_pre, mask=pid_mask[:, None])

    # Atomic updates for scale and base gradients
    tl.atomic_add(grad_hc_scale_ptr + 0, tl.sum(grad_pre_input * pre_slice))
    grad_pre_input_sum = tl.sum(grad_pre_input, axis=0)
    tl.atomic_add(grad_hc_base_ptr + ar4, grad_pre_input_sum)

    # Compute gradients for post component
    post_input = post_slice * scale_post + base_post[None, :]
    sigmoid_post = tl.sigmoid(post_input)
    sigmoid_deriv_post = sigmoid_post * (1.0 - sigmoid_post)
    grad_post = tl.load(grad_post_ptr + pid_hc_off + ar4[None, :], mask=pid_mask[:, None], other=0.0)
    grad_post_input = grad_post * 2.0 * sigmoid_deriv_post

    # Update gradients for mixes (post slice)
    tl.store(
        grad_mixes_ptr + pid_feat_off + (hc_mult + ar4)[None, :], grad_post_input * scale_post, mask=pid_mask[:, None]
    )

    # Atomic updates for scale and base gradients
    tl.atomic_add(grad_hc_scale_ptr + 1, tl.sum(grad_post_input * post_slice))
    grad_post_input_sum = tl.sum(grad_post_input, axis=0)
    tl.atomic_add(grad_hc_base_ptr + hc_mult + ar4, grad_post_input_sum)

    # Prepare comb logits for Part2 backward kernel
    comb = comb_slice * scale_comb + base_comb[None, :]
    comb_flat = tl.reshape(comb, (group, hc_mult * hc_mult))
    tl.store(comb_tmp_ptr + pid_comb_off + arange_val[None, :], comb_flat, mask=pid_mask[:, None])


@triton.jit
def _hc_split_sinkhorn_backward_kernel_part2(
    # Input gradient pointer
    grad_comb_ptr,
    # Forward input pointers
    mixes_ptr,
    hc_scale_ptr,
    comb_tmp_ptr,
    # Output gradient pointers
    grad_mixes_ptr,
    grad_hc_scale_ptr,
    grad_hc_base_ptr,
    # Constant parameters (compile-time)
    batch_seq_size,
    hc_mult: tl.constexpr = 4,
    sinkhorn_iters: tl.constexpr = 20,
    eps: tl.constexpr = 1e-6,
    BLOCK_ALIGN: tl.constexpr = 8,
    group: tl.constexpr = 32,
):
    """Gradients for the Comb component of HC-Split Sinkhorn.

    Reconstructs the forward Sinkhorn iterations on chip (saving the row /
    column sums) and backpropagates the comb gradient through the
    normalisation chain, the exp-stabilisation and the linear comb mapping.

    Args:
        grad_comb_ptr: Gradient tensor for the comb output [batch_seq_size, hc_mult*BLOCK_ALIGN].
        mixes_ptr: Forward input comb-slice tensor [batch_seq_size, hc_mult*BLOCK_ALIGN].
        hc_scale_ptr: Forward input scale tensor [3].
        comb_tmp_ptr: Comb logits re-emitted by the part1 backward kernel.
        grad_mixes_ptr: Output gradient tensor for the mixes comb slice.
        grad_hc_scale_ptr: Output gradient tensor for hc_scale (atomic add).
        grad_hc_base_ptr: Output gradient tensor for hc_base (atomic add).
        batch_seq_size: Total number of (batch, seq) samples (b*s).
        hc_mult: HC dimension size (default=4).
        sinkhorn_iters: Number of Sinkhorn iterations (default=20).
        eps: Small constant to avoid division by zero (default=1e-6).
        BLOCK_ALIGN: Memory alignment constant (default=8).
        group: Number of samples processed per program (default=32).
    """
    # Initialize indices and masks
    arange_val = tl.arange(0, hc_mult * BLOCK_ALIGN)
    pid0 = tl.program_id(0) * group
    pids = pid0 + tl.arange(0, group)
    pid_mask = pids < batch_seq_size

    # Column mask for alignment handling
    c = tl.arange(0, BLOCK_ALIGN)[None, :]
    col_mask = c < hc_mult
    mask_val = col_mask[None, :, :]
    pid_feat_off = pids[:, None] * hc_mult * BLOCK_ALIGN

    # Load and reshape comb tensors
    comb_slice_flat = tl.load(mixes_ptr + pid_feat_off + arange_val)
    comb_slice = comb_slice_flat.reshape(group, hc_mult, BLOCK_ALIGN)

    # Load scale parameter for comb component
    scale_comb = tl.load(hc_scale_ptr + 2)

    # Load initial comb values re-emitted by part1 backward
    comb_init = tl.load(comb_tmp_ptr + pid_feat_off + arange_val)
    comb_init = comb_init.reshape(group, hc_mult, BLOCK_ALIGN)

    # Reconstruct forward Sinkhorn computation
    row_max = tl.max(comb_init, axis=2).reshape(group, hc_mult, 1)
    exp_comb = tl.exp(comb_init - row_max)

    # Save row/column sums for backward pass
    row_sum_list = tl.full((sinkhorn_iters, group, hc_mult, 1), 0.0, dtype=tl.float32)
    col_sum_list = tl.full((sinkhorn_iters, group, 1, BLOCK_ALIGN), 0.0, dtype=tl.float32)
    K = exp_comb

    # Replay forward iterations to save intermediate values
    for i in range(sinkhorn_iters):
        # Row normalization
        row_sum = tl.sum(K, axis=2).reshape(group, hc_mult, 1)
        K_row = K / (row_sum + eps)

        # Column normalization
        col_sum = tl.sum(K_row, axis=1).reshape(group, 1, BLOCK_ALIGN)
        K_col = K_row / (col_sum + eps)

        # Save intermediate sums
        row_sum_list = insert_slice(
            ful=row_sum_list,
            sub=row_sum[None, :, :, :],
            offsets=[i, 0, 0, 0],
            sizes=[1, group, hc_mult, 1],
            strides=[1, 1, 1, 1],
        )
        col_sum_list = insert_slice(
            ful=col_sum_list,
            sub=col_sum[None, :, :, :],
            offsets=[i, 0, 0, 0],
            sizes=[1, group, 1, BLOCK_ALIGN],
            strides=[1, 1, 1, 1],
        )
        K = K_col

    # Load comb gradient and reshape
    grad_comb_flat = tl.load(grad_comb_ptr + pid_feat_off + arange_val).to(tl.float32)
    dK = grad_comb_flat.reshape(group, hc_mult, BLOCK_ALIGN)

    # Backpropagate through Sinkhorn iterations (reverse order)
    for j in range(sinkhorn_iters):
        i = sinkhorn_iters - j - 1

        # Extract saved intermediate sums
        row_sum = extract_slice(
            row_sum_list,
            [i, 0, 0, 0],
            [1, group, hc_mult, 1],
            [1, 1, 1, 1],
        )
        col_sum = extract_slice(
            col_sum_list,
            [i, 0, 0, 0],
            [1, group, 1, BLOCK_ALIGN],
            [1, 1, 1, 1],
        )

        # Backprop column normalization
        col_sum = col_sum.reshape(group, 1, BLOCK_ALIGN) + eps
        row_sum = row_sum.reshape(group, hc_mult, 1) + eps
        K_col = K * col_sum

        grad_direct = dK / col_sum
        d_col_sum_compressed = -tl.sum(dK * K_col / (col_sum * col_sum), axis=-2)
        dK_row = grad_direct + d_col_sum_compressed[:, None, :]

        # Backprop row normalization
        K_row = K_col * row_sum
        K = K_row

        grad_direct_row = dK_row / row_sum
        d_row_sum_compressed = -tl.sum(dK_row * K_row / (row_sum * row_sum), axis=-1)
        dK = grad_direct_row + d_row_sum_compressed[:, :, None]

        dK = dK * mask_val

    # Backprop through exp and row max subtraction
    d_exp_comb = dK
    d_comb_before_exp = d_exp_comb * exp_comb

    # Handle gradient of row max subtraction
    max_mask = tl.where(comb_init == row_max, 1.0, 0.0)
    max_count = tl.sum(max_mask, axis=-1).reshape(group, hc_mult, 1) + eps
    row_sum_d_before_exp = tl.sum(d_comb_before_exp, axis=-1).reshape(group, hc_mult, 1)
    d_comb_init = d_comb_before_exp - (row_sum_d_before_exp * max_mask / max_count)

    # Backprop through linear transformation
    grad_comb_slice_flat = d_comb_init * scale_comb

    # Update mixes gradient
    tl.store(
        grad_mixes_ptr + pid_feat_off + arange_val[None, :],
        grad_comb_slice_flat.reshape(group, hc_mult * BLOCK_ALIGN),
        mask=pid_mask[:, None],
    )

    # Atomic updates for scale and base gradients (with boundary check)
    tmp_res = d_comb_init * comb_slice
    tmp_res = tl.where(pid_mask[:, None, None], tmp_res, 0.0)
    d_comb_init = tl.where(pid_mask[:, None, None], d_comb_init, 0.0)

    tl.atomic_add(grad_hc_scale_ptr + 2, tl.sum(tmp_res))
    d_comb_init_sum = tl.sum(d_comb_init, axis=0)
    tl.atomic_add(grad_hc_base_ptr + arange_val, d_comb_init_sum.reshape(hc_mult * BLOCK_ALIGN))


def _padded_comb_buffer(rows: int, hc_mult: int, block_align: int, ref: Tensor, fill: float, slot: str) -> Tensor:
    """Return a cached ``[rows, hc_mult, block_align]`` buffer with pad columns
    pre-filled with ``fill``.

    The caller rewrites only the leading ``hc_mult`` columns (slice copy), so
    the pad columns keep their fill value forever and the per-call ``F.pad``
    dispatch disappears. ``slot`` distinguishes the concurrently-live buffers
    of one call (e.g. ``mixes_pad`` and ``grad_comb_flat_pad`` share shape,
    dtype and fill in the backward — one shared buffer would clobber the
    other's leading columns).

    Args:
        rows (int): Leading dimension (``batch_seq_size``).
        hc_mult (int): HC dimension (4); the leading columns kept per row.
        block_align (int): Row stride of the buffer (8).
        ref (Tensor): Reference tensor for device and dtype.
        fill (float): Value pre-filled into the pad columns (``0.0`` or
            ``float("-inf")``).
        slot (str): Role tag distinguishing simultaneously-live buffers.

    Returns:
        Tensor: The cached padded buffer.
    """
    # hc_mult/block_align join the key: mixed-hc_mult callers in one process must
    # not hit a cached buffer of the wrong padded shape (aclnn copy would reject it).
    key = (slot, rows, hc_mult, block_align, str(ref.device), ref.dtype, fill)
    buf = _PADDED_COMB_CACHE.get(key)
    if buf is None:
        if len(_PADDED_COMB_CACHE) > 64:
            _PADDED_COMB_CACHE.clear()
        buf = torch.empty((rows, hc_mult, block_align), dtype=ref.dtype, device=ref.device)
        buf[:, :, hc_mult:].fill_(fill)
        _PADDED_COMB_CACHE[key] = buf
    return buf


def _comb_scratch_buffer(shape: tuple[int, ...], ref: Tensor) -> Tensor:
    """Return a cached fully-rewritten scratch buffer of ``shape``.

    Args:
        shape (tuple[int, ...]): Shape of the scratch buffer.
        ref (Tensor): Reference tensor for device and dtype.

    Returns:
        Tensor: The cached scratch buffer.
    """
    key = (shape, str(ref.device), ref.dtype)
    buf = _COMB_SCRATCH_CACHE.get(key)
    if buf is None:
        if len(_COMB_SCRATCH_CACHE) > 64:
            _COMB_SCRATCH_CACHE.clear()
        buf = torch.empty(shape, dtype=ref.dtype, device=ref.device)
        _COMB_SCRATCH_CACHE[key] = buf
    return buf


class SinkhornFunction(torch.autograd.Function):
    """MHC split + Sinkhorn projection as two fused triton kernels."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        mixes: Tensor,
        hc_scale: Tensor,
        hc_base: Tensor,
        hc_mult: int = 4,
        sinkhorn_iters: int = 20,
        eps: float = 1e-6,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Split ``mixes`` into pre/post/comb and Sinkhorn-project comb.

        Args:
            ctx (FunctionCtx): Autograd context.
            mixes (Tensor): mHC mix logits ``[B, S, (2+hc_mult)*hc_mult]``.
            hc_scale (Tensor): Per-output learned scales ``[3]``.
            hc_base (Tensor): Learned biases ``[(2+hc_mult)*hc_mult]``.
            hc_mult (int): HC dimension; a power of two in [2, 8] is served (HC=4
            keeps the verbatim lane face, 2/8 run the generic tile face).
            sinkhorn_iters (int): Sinkhorn-Knopp iteration count.
            eps (float): Stabilising epsilon.

        Returns:
            tuple[Tensor, Tensor, Tensor]: ``pre`` ``[B, S, hc_mult]``, ``post``
            ``[B, S, hc_mult]`` and ``comb`` ``[B, S, hc_mult, hc_mult]``.
        """
        if len(mixes.shape) != 3:
            raise ValueError(f"this op is not supported when mixes.shape != 3, got {tuple(mixes.shape)}")
        if not (2 <= hc_mult <= 8 and hc_mult & (hc_mult - 1) == 0):
            # Fused-face range verified on this toolchain: the lane face (hc=4) and
            # the generic tile face (2/8). Beyond 8 the padded comb row overflows UB
            # at kernel compile; non-pow2 has no tile representation. Set
            # XTUNER_MHC_SINKHORN_FUSED=0 to run the eager chain instead.
            raise ValueError(f"hc_mult must be a power of two in [2, 8] for the fused sinkhorn, got {hc_mult}")

        # Flatten batch and sequence dimensions for triton processing
        b, s, _ = mixes.shape
        feat_dim = (2 + hc_mult) * hc_mult
        batch_seq_size = b * s
        mixes_flat = mixes.reshape(-1, feat_dim).contiguous()

        # Initialize output tensors (comb_tmp is a cached fully-rewritten
        # scratch; pre/post are fresh so callers may hold them across calls)
        pre_flat = torch.empty((batch_seq_size, hc_mult), dtype=mixes.dtype, device=mixes.device)
        post_flat = torch.empty((batch_seq_size, hc_mult), dtype=mixes.dtype, device=mixes.device)
        comb_tmp = _comb_scratch_buffer((batch_seq_size, hc_mult, hc_mult), mixes)

        # Configure triton kernel parameters
        block_align = 8
        # Grid sizes at the documented production shape (B=1, S=8192 -> BS=8192):
        # part1 grid = cdiv(8192, 256) = 32, part2 grid = cdiv(8192, 32) = 256.
        # Neither is capped/probed here: both binaries are verbatim MindSpeed
        # ports whose grid extents are validated bit-exact on this fleet, and
        # 32 <= 48 physical vector cores. Revisit both groups if the per-rank S
        # grows.
        group_part1 = 256
        group_part2 = 32

        # Launch Part1 kernel (Pre/Post computation)
        _hc_split_sinkhorn_kernel_part1[(triton.cdiv(batch_seq_size, group_part1),)](
            mixes_flat,
            hc_scale,
            hc_base,
            pre_flat,
            post_flat,
            comb_tmp,
            batch_seq_size,
            eps,
            feat_dim,
            hc_mult,
            group_part1,
        )

        # NOTE: comb_flat_padded stays a fresh empty — the returned comb is a
        # view of it, so a cached buffer would be clobbered by the next call.
        comb_flat_padded = torch.empty((batch_seq_size, hc_mult * block_align), dtype=mixes.dtype, device=mixes.device)

        # Launch Part2 kernel (Comb computation with Sinkhorn normalization).
        # hc_mult == 4 keeps the verbatim MindSpeed lane kernel (production face,
        # bitwise vs the eager chain); other pow2 hc_mult run the HC-generic tile
        # face directly on part1's unpadded comb_tmp (band-equal, see the kernel).
        if hc_mult == 4:
            # Pad comb tensor for memory alignment: cached buffer, pad columns
            # already hold -inf, only the leading hc_mult columns are rewritten.
            comb_tmp_padded = _padded_comb_buffer(
                batch_seq_size, hc_mult, block_align, mixes, float("-inf"), "fwd_comb_tmp"
            )
            comb_tmp_padded[:, :, :hc_mult].copy_(comb_tmp)
            _hc_split_sinkhorn_kernel_part2[(triton.cdiv(batch_seq_size, group_part2),)](
                comb_tmp_padded,
                comb_flat_padded,
                batch_seq_size,
                hc_mult,
                sinkhorn_iters,
                eps,
                group_part2,
                BLOCK_ALIGN=block_align,
            )
        else:
            _hc_sinkhorn_norm_kernel[(triton.cdiv(batch_seq_size, group_part2),)](
                comb_tmp,
                comb_flat_padded,
                batch_seq_size,
                hc_mult,
                sinkhorn_iters,
                eps,
                group_part2,
                BLOCK_ALIGN=block_align,
            )

        # Reshape outputs and restore original layout
        pre = pre_flat.view(b, s, hc_mult)
        post = post_flat.view(b, s, hc_mult)
        comb = comb_flat_padded.view(b, s, hc_mult, block_align)[:, :, :, :hc_mult]

        ctx.save_for_backward(mixes, hc_scale, hc_base)  # type: ignore[attr-defined]

        ctx.hc_mult = hc_mult  # type: ignore[attr-defined]
        ctx.sinkhorn_iters = sinkhorn_iters  # type: ignore[attr-defined]
        ctx.eps = eps  # type: ignore[attr-defined]

        return pre, post, comb

    @staticmethod
    @once_differentiable
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        grad_pre: Tensor,
        grad_post: Tensor,
        grad_comb: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, None, None, None]:
        """Gradients of the fused forward (mixes / hc_scale / hc_base).

        Args:
            ctx (FunctionCtx): Autograd context.
            grad_pre (Tensor): Upstream gradient of pre ``[B, S, hc_mult]``.
            grad_post (Tensor): Upstream gradient of post ``[B, S, hc_mult]``.
            grad_comb (Tensor): Upstream gradient of comb ``[B, S, hc_mult, hc_mult]``.

        Returns:
            tuple[Tensor, Tensor, Tensor, None, None, None]: Gradients w.r.t.
            ``mixes`` / ``hc_scale`` / ``hc_base`` and three ``None`` for the
            non-tensor arguments.
        """
        mixes, hc_scale, hc_base = ctx.saved_tensors  # type: ignore[attr-defined]
        hc_mult = ctx.hc_mult  # type: ignore[attr-defined]
        sinkhorn_iters = ctx.sinkhorn_iters  # type: ignore[attr-defined]
        eps = ctx.eps  # type: ignore[attr-defined]

        # The backward kernels index rows with raw ``pid * feat_dim`` /
        # ``pid * hc_mult`` pointer arithmetic (packed layouts only), and
        # ``reshape`` below may hand back a non-packed *view* without copying.
        # The forward defensively contiguifies mixes; mirror that for every
        # tensor fed to a kernel here. No-op for today's callers (all fresh
        # contiguous tensors), but it prevents a future slice/transpose view
        # from silently misreading gradients (matches mhc_norm_linear's
        # backward, which contiguifies its dmixes the same way).
        mixes = mixes.contiguous()
        grad_pre = grad_pre.contiguous()
        grad_post = grad_post.contiguous()

        # Input dimension retrieval
        b, s, _ = mixes.shape
        batch_seq_size = b * s

        # Initialize gradient tensors with zeros (both backward kernels
        # accumulate with atomic_add, so they must start zeroed). The five
        # buffers are carved as contiguous views of one zeroed flat buffer per
        # dtype: at 128K this backward runs ~950 times per training step, and
        # five separate zeros allocations cost ~4 extra device ops each call
        # (~1.5s/step of host-bound free). Views are contiguous, so the kernels'
        # pointer math and the in-place slice merges below see byte-identical
        # layouts.
        block_align = 8
        feat_dim = (2 + hc_mult) * hc_mult
        n_mixes = batch_seq_size * feat_dim
        n_base = hc_base.numel()
        n_scale = hc_scale.numel()
        if hc_scale.dtype == hc_base.dtype:
            scale_base_flat = torch.zeros(
                n_scale + n_base + hc_mult * block_align, dtype=hc_scale.dtype, device=hc_base.device
            )
            grad_hc_scale = scale_base_flat[:n_scale]
            grad_hc_base = scale_base_flat[n_scale : n_scale + n_base]
            grad_hc_base_pad = scale_base_flat[n_scale + n_base :].view(hc_mult, block_align)
        else:
            grad_hc_scale = torch.zeros_like(hc_scale, device=hc_scale.device)
            grad_hc_base = torch.zeros_like(hc_base, device=hc_base.device)
            grad_hc_base_pad = torch.zeros(
                (hc_mult, block_align), dtype=grad_hc_base.dtype, device=grad_hc_base.device
            )
        bf16_flat = torch.zeros(
            n_mixes + batch_seq_size * hc_mult * block_align, dtype=mixes.dtype, device=mixes.device
        )
        grad_mixes = bf16_flat[:n_mixes].view(b, s, feat_dim)
        grad_mixes_pad = bf16_flat[n_mixes:].view(batch_seq_size, hc_mult, block_align)
        comb_tmp = _comb_scratch_buffer((batch_seq_size, hc_mult, hc_mult), mixes)

        # Flatten gradient tensors for triton processing
        grad_pre_flat = grad_pre.reshape(-1, hc_mult)
        grad_post_flat = grad_post.reshape(-1, hc_mult)

        # Configure triton kernel parameters
        group_part1 = 256  # matches the forward launch (see the grid note there)
        group_part2 = 32

        # Launch Part1 kernel (Pre/Post gradients)
        _hc_split_sinkhorn_backward_kernel_part1[(triton.cdiv(batch_seq_size, group_part1),)](
            grad_pre_flat,
            grad_post_flat,
            mixes,
            hc_scale,
            hc_base,
            comb_tmp,
            grad_mixes,
            grad_hc_scale,
            grad_hc_base,
            batch_seq_size,
            hc_mult=hc_mult,
            group=group_part1,
        )

        # Prepare comb slice for Part2 backward kernel (padding for alignment,
        # via the cached pad-columns-prefilled buffers)
        mixes_flat = mixes.view(-1, (2 + hc_mult) * hc_mult)
        mixes_slice = mixes_flat[:, 2 * hc_mult :].view(-1, hc_mult, hc_mult)
        mixes_pad = _padded_comb_buffer(batch_seq_size, hc_mult, block_align, mixes, 0.0, "bwd_mixes")
        mixes_pad[:, :, :hc_mult].copy_(mixes_slice)

        # Pad comb gradient tensor
        grad_comb_flat = grad_comb.reshape(-1, hc_mult, hc_mult)
        grad_comb_flat_pad = _padded_comb_buffer(batch_seq_size, hc_mult, block_align, mixes, 0.0, "bwd_grad_comb")
        grad_comb_flat_pad[:, :, :hc_mult].copy_(grad_comb_flat)
        comb_tmp_padded = _padded_comb_buffer(
            batch_seq_size, hc_mult, block_align, mixes, float("-inf"), "bwd_comb_tmp"
        )
        comb_tmp_padded[:, :, :hc_mult].copy_(comb_tmp)

        # If batch_seq_size is not an integer multiple of group_part2, the last
        # block would read beyond the end of the tensor. The rows of the three
        # inputs are padded up to a multiple while batch_seq_size passed to the
        # kernel stays unchanged.
        row_pad = -batch_seq_size % group_part2
        if row_pad:
            mixes_pad = F.pad(mixes_pad, (0, 0, 0, 0, 0, row_pad))
            grad_comb_flat_pad = F.pad(grad_comb_flat_pad, (0, 0, 0, 0, 0, row_pad))
            comb_tmp_padded = F.pad(comb_tmp_padded, (0, 0, 0, 0, 0, row_pad))
        # Launch Part2 kernel (Comb gradients)
        _hc_split_sinkhorn_backward_kernel_part2[(triton.cdiv(batch_seq_size, group_part2),)](
            grad_comb_flat_pad,
            mixes_pad,
            hc_scale,
            comb_tmp_padded,
            grad_mixes_pad,
            grad_hc_scale,
            grad_hc_base_pad,
            batch_seq_size,
            hc_mult,
            sinkhorn_iters,
            eps,
            BLOCK_ALIGN=block_align,
            group=group_part2,
        )

        # Merge padded gradients back to original shape
        grad_mixes_slice = grad_mixes_pad[:, :, :hc_mult].reshape(b, s, hc_mult * hc_mult)
        grad_hc_base_slice = grad_hc_base_pad[:, :hc_mult].reshape(hc_mult * hc_mult)

        # Update final gradients
        grad_mixes[:, :, 2 * hc_mult :] = grad_mixes_slice
        grad_hc_base[2 * hc_mult :] = grad_hc_base_slice

        return grad_mixes, grad_hc_scale, grad_hc_base, None, None, None


def hc_split_sinkhorn_fused(
    mixes: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused split + Sinkhorn projection; mirrors MindSpeed-MM's entry (HC=4
    verbatim lane face; hc_mult 2/8 run the generic tile face; pow2 > 8
    raises).

    Args:
        mixes (Tensor): mHC mix logits ``[B, S, (2+hc_mult)*hc_mult]``.
        hc_scale (Tensor): Per-output learned scales ``[3]``.
        hc_base (Tensor): Learned biases ``[(2+hc_mult)*hc_mult]``.
        hc_mult (int): HC dimension; any power of two is served (HC=4 keeps the
            verbatim lane face, other pow2 run the generic tile face).
        sinkhorn_iters (int): Sinkhorn-Knopp iteration count.
        eps (float): Stabilising epsilon.

    Returns:
        tuple[Tensor, Tensor, Tensor]: ``pre``, ``post`` and ``comb`` of shapes
        ``[B, S, hc_mult]`` / ``[B, S, hc_mult]`` / ``[B, S, hc_mult, hc_mult]``.
    """

    def _local(x: Tensor) -> Tensor:
        return x.to_local() if isinstance(x, DTensor) else x

    return SinkhornFunction.apply(_local(mixes), _local(hc_scale), _local(hc_base), hc_mult, sinkhorn_iters, eps)


# ------------------------------------------------------------------------------
# -- Stream combine / collapse (fused decoder-layer stream update + pre-collapse)
# ------------------------------------------------------------------------------
@triton.jit
def _hc_combine_fwd_kernel(
    post_ptr,
    comb_ptr,
    out_ptr,
    res_ptr,
    new_ptr,
    T,
    D,
    POST_ST_T: tl.constexpr,
    COMB_ST_T: tl.constexpr,
    COMB_ST_K: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Token-tiled (BLOCK_T rows) rewrite of the original per-token kernel: the
    # 20 per-token scalar loads (post[4] + comb[4x4]) become ~2.8 vector loads
    # per token and the grid covers all aiv blocks. Static-unrolled over HC
    # with plain 2D tiles only
    # (BiShengIR rejects the 4D broadcast product). post/comb and every
    # mul/matmul compute in fp32 and round once at the bf16 store (native
    # mhc_post-aligned).
    # BiShengIR promotes bf16 arithmetic to fp32 without intermediate rounding,
    # so a bf16-typed mul does NOT reproduce the eager mul cast (bitwise-tested,
    # 1-ulp drift) -- while the final add is rounded by the bf16 store cast
    # itself (RTNE of the already-rounded add), dropping one of the three round
    # ops per output element.
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for blk in range(pid, tl.cdiv(T, BLOCK_T), nprogs):
        t_off = (blk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        t_mask = t_off < T
        pb = post_ptr + t_off * POST_ST_T
        p0 = tl.load(pb + 0, mask=t_mask, other=0.0).to(tl.float32)
        p1 = tl.load(pb + 1, mask=t_mask, other=0.0).to(tl.float32)
        p2 = tl.load(pb + 2, mask=t_mask, other=0.0).to(tl.float32)
        p3 = tl.load(pb + 3, mask=t_mask, other=0.0).to(tl.float32)
        cb = comb_ptr + t_off * COMB_ST_T
        c00 = tl.load(cb + 0 * COMB_ST_K + 0, mask=t_mask, other=0.0).to(tl.float32)
        c01 = tl.load(cb + 0 * COMB_ST_K + 1, mask=t_mask, other=0.0).to(tl.float32)
        c02 = tl.load(cb + 0 * COMB_ST_K + 2, mask=t_mask, other=0.0).to(tl.float32)
        c03 = tl.load(cb + 0 * COMB_ST_K + 3, mask=t_mask, other=0.0).to(tl.float32)
        c10 = tl.load(cb + 1 * COMB_ST_K + 0, mask=t_mask, other=0.0).to(tl.float32)
        c11 = tl.load(cb + 1 * COMB_ST_K + 1, mask=t_mask, other=0.0).to(tl.float32)
        c12 = tl.load(cb + 1 * COMB_ST_K + 2, mask=t_mask, other=0.0).to(tl.float32)
        c13 = tl.load(cb + 1 * COMB_ST_K + 3, mask=t_mask, other=0.0).to(tl.float32)
        c20 = tl.load(cb + 2 * COMB_ST_K + 0, mask=t_mask, other=0.0).to(tl.float32)
        c21 = tl.load(cb + 2 * COMB_ST_K + 1, mask=t_mask, other=0.0).to(tl.float32)
        c22 = tl.load(cb + 2 * COMB_ST_K + 2, mask=t_mask, other=0.0).to(tl.float32)
        c23 = tl.load(cb + 2 * COMB_ST_K + 3, mask=t_mask, other=0.0).to(tl.float32)
        c30 = tl.load(cb + 3 * COMB_ST_K + 0, mask=t_mask, other=0.0).to(tl.float32)
        c31 = tl.load(cb + 3 * COMB_ST_K + 1, mask=t_mask, other=0.0).to(tl.float32)
        c32 = tl.load(cb + 3 * COMB_ST_K + 2, mask=t_mask, other=0.0).to(tl.float32)
        c33 = tl.load(cb + 3 * COMB_ST_K + 3, mask=t_mask, other=0.0).to(tl.float32)
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            m2 = t_mask[:, None] & (d_off < D)[None, :]
            out_v = tl.load(out_ptr + t_off[:, None] * D + d_off[None, :], mask=m2, other=0.0).to(tl.float32)
            r0 = tl.load(res_ptr + (t_off * HC + 0)[:, None] * D + d_off[None, :], mask=m2, other=0.0).to(tl.float32)
            r1 = tl.load(res_ptr + (t_off * HC + 1)[:, None] * D + d_off[None, :], mask=m2, other=0.0).to(tl.float32)
            r2 = tl.load(res_ptr + (t_off * HC + 2)[:, None] * D + d_off[None, :], mask=m2, other=0.0).to(tl.float32)
            r3 = tl.load(res_ptr + (t_off * HC + 3)[:, None] * D + d_off[None, :], mask=m2, other=0.0).to(tl.float32)
            base = (t_off * HC)[:, None] * D + d_off[None, :]
            # Eager-sequential accumulation, bitwise-matching the original
            # eager face (_hc_post_eager broadcast form): p*x seeds the
            # accumulator, then one comb_k*res_k product + add per stream
            # in k order -- every fp32 mul and add rounds individually
            # exactly as the torch chain does, one bf16 round at the store.
            a0 = p0[:, None] * out_v
            a0 = a0 + c00[:, None] * r0
            a0 = a0 + c10[:, None] * r1
            a0 = a0 + c20[:, None] * r2
            a0 = a0 + c30[:, None] * r3
            tl.store(new_ptr + base + 0 * D, a0.to(tl.bfloat16), mask=m2)
            a1 = p1[:, None] * out_v
            a1 = a1 + c01[:, None] * r0
            a1 = a1 + c11[:, None] * r1
            a1 = a1 + c21[:, None] * r2
            a1 = a1 + c31[:, None] * r3
            tl.store(new_ptr + base + 1 * D, a1.to(tl.bfloat16), mask=m2)
            a2 = p2[:, None] * out_v
            a2 = a2 + c02[:, None] * r0
            a2 = a2 + c12[:, None] * r1
            a2 = a2 + c22[:, None] * r2
            a2 = a2 + c32[:, None] * r3
            tl.store(new_ptr + base + 2 * D, a2.to(tl.bfloat16), mask=m2)
            a3 = p3[:, None] * out_v
            a3 = a3 + c03[:, None] * r0
            a3 = a3 + c13[:, None] * r1
            a3 = a3 + c23[:, None] * r2
            a3 = a3 + c33[:, None] * r3
            tl.store(new_ptr + base + 3 * D, a3.to(tl.bfloat16), mask=m2)


@triton.jit
def _hc_combine_bwd_kernel(
    post_ptr,
    comb_ptr,
    out_ptr,
    res_ptr,
    g_ptr,
    d_post_ptr,
    d_comb_ptr,
    d_out_ptr,
    d_res_ptr,
    T,
    D,
    POST_ST_T: tl.constexpr,
    COMB_ST_T: tl.constexpr,
    COMB_ST_K: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Token-tiled (BLOCK_T rows) rewrite of the original per-token kernel.
    # post/comb and every product stay fp32 end to end (native mhc_post-aligned;
    # d_post/d_comb stored fp32 without any bf16 round-trip).
    # d_out / d_res accumulate element-wise over D, so they stay bitwise-equal to the
    # per-token kernel; d_post / d_comb reduce over D inside BLOCK_D-wide tiles, so
    # their fp32 sums may differ by one ulp where BLOCK_D differs from the old launch.
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for blk in range(pid, tl.cdiv(T, BLOCK_T), nprogs):
        t_off = (blk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        t_mask = t_off < T
        pb = post_ptr + t_off * POST_ST_T
        p0 = tl.load(pb + 0, mask=t_mask, other=0.0).to(tl.float32)
        p1 = tl.load(pb + 1, mask=t_mask, other=0.0).to(tl.float32)
        p2 = tl.load(pb + 2, mask=t_mask, other=0.0).to(tl.float32)
        p3 = tl.load(pb + 3, mask=t_mask, other=0.0).to(tl.float32)
        cb = comb_ptr + t_off * COMB_ST_T
        c00 = tl.load(cb + 0 * COMB_ST_K + 0, mask=t_mask, other=0.0).to(tl.float32)
        c01 = tl.load(cb + 0 * COMB_ST_K + 1, mask=t_mask, other=0.0).to(tl.float32)
        c02 = tl.load(cb + 0 * COMB_ST_K + 2, mask=t_mask, other=0.0).to(tl.float32)
        c03 = tl.load(cb + 0 * COMB_ST_K + 3, mask=t_mask, other=0.0).to(tl.float32)
        c10 = tl.load(cb + 1 * COMB_ST_K + 0, mask=t_mask, other=0.0).to(tl.float32)
        c11 = tl.load(cb + 1 * COMB_ST_K + 1, mask=t_mask, other=0.0).to(tl.float32)
        c12 = tl.load(cb + 1 * COMB_ST_K + 2, mask=t_mask, other=0.0).to(tl.float32)
        c13 = tl.load(cb + 1 * COMB_ST_K + 3, mask=t_mask, other=0.0).to(tl.float32)
        c20 = tl.load(cb + 2 * COMB_ST_K + 0, mask=t_mask, other=0.0).to(tl.float32)
        c21 = tl.load(cb + 2 * COMB_ST_K + 1, mask=t_mask, other=0.0).to(tl.float32)
        c22 = tl.load(cb + 2 * COMB_ST_K + 2, mask=t_mask, other=0.0).to(tl.float32)
        c23 = tl.load(cb + 2 * COMB_ST_K + 3, mask=t_mask, other=0.0).to(tl.float32)
        c30 = tl.load(cb + 3 * COMB_ST_K + 0, mask=t_mask, other=0.0).to(tl.float32)
        c31 = tl.load(cb + 3 * COMB_ST_K + 1, mask=t_mask, other=0.0).to(tl.float32)
        c32 = tl.load(cb + 3 * COMB_ST_K + 2, mask=t_mask, other=0.0).to(tl.float32)
        c33 = tl.load(cb + 3 * COMB_ST_K + 3, mask=t_mask, other=0.0).to(tl.float32)
        dp0 = tl.zeros([BLOCK_T], dtype=tl.float32)  # d_post[t, n], accumulated across D chunks
        dp1 = tl.zeros([BLOCK_T], dtype=tl.float32)
        dp2 = tl.zeros([BLOCK_T], dtype=tl.float32)
        dp3 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q00 = tl.zeros([BLOCK_T], dtype=tl.float32)  # d_comb[t, k, n], accumulated across D chunks
        q01 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q02 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q03 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q10 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q11 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q12 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q13 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q20 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q21 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q22 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q23 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q30 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q31 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q32 = tl.zeros([BLOCK_T], dtype=tl.float32)
        q33 = tl.zeros([BLOCK_T], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            m2 = t_mask[:, None] & (d_off < D)[None, :]
            row = (t_off * HC)[:, None] * D + d_off[None, :]  # stream row: (t*HC + h) * D + d
            orow = t_off[:, None] * D + d_off[None, :]  # single-stream row: t * D + d
            out_v = tl.load(out_ptr + orow, mask=m2, other=0.0).to(tl.float32)
            g0 = tl.load(g_ptr + row + 0 * D, mask=m2, other=0.0).to(tl.float32)
            g1 = tl.load(g_ptr + row + 1 * D, mask=m2, other=0.0).to(tl.float32)
            g2 = tl.load(g_ptr + row + 2 * D, mask=m2, other=0.0).to(tl.float32)
            g3 = tl.load(g_ptr + row + 3 * D, mask=m2, other=0.0).to(tl.float32)
            r0 = tl.load(res_ptr + row + 0 * D, mask=m2, other=0.0).to(tl.float32)
            r1 = tl.load(res_ptr + row + 1 * D, mask=m2, other=0.0).to(tl.float32)
            r2 = tl.load(res_ptr + row + 2 * D, mask=m2, other=0.0).to(tl.float32)
            r3 = tl.load(res_ptr + row + 3 * D, mask=m2, other=0.0).to(tl.float32)
            # d_out[t, d] = sum_n bf16(post[n] * g[n, d])  (Mul-bwd + ReduceSum, sequential over HC)
            do_acc = p0[:, None] * g0
            do_acc += p1[:, None] * g1
            do_acc += p2[:, None] * g2
            do_acc += p3[:, None] * g3
            tl.store(d_out_ptr + orow, do_acc.to(tl.bfloat16), mask=m2)
            # d_post[t, n] = sum_d bf16(g[n, d] * out[d])  (Mul-bwd + ReduceSum over D)
            dp0 += tl.sum(g0 * out_v, axis=1)
            dp1 += tl.sum(g1 * out_v, axis=1)
            dp2 += tl.sum(g2 * out_v, axis=1)
            dp3 += tl.sum(g3 * out_v, axis=1)
            # d_res[t, k, d] = sum_n comb[k, n] * g[n, d]  (MatMul-bwd, fp32 accumulation)
            dr0 = c00[:, None] * g0 + c01[:, None] * g1 + c02[:, None] * g2 + c03[:, None] * g3
            dr1 = c10[:, None] * g0 + c11[:, None] * g1 + c12[:, None] * g2 + c13[:, None] * g3
            dr2 = c20[:, None] * g0 + c21[:, None] * g1 + c22[:, None] * g2 + c23[:, None] * g3
            dr3 = c30[:, None] * g0 + c31[:, None] * g1 + c32[:, None] * g2 + c33[:, None] * g3
            tl.store(d_res_ptr + row + 0 * D, dr0.to(tl.bfloat16), mask=m2)
            tl.store(d_res_ptr + row + 1 * D, dr1.to(tl.bfloat16), mask=m2)
            tl.store(d_res_ptr + row + 2 * D, dr2.to(tl.bfloat16), mask=m2)
            tl.store(d_res_ptr + row + 3 * D, dr3.to(tl.bfloat16), mask=m2)
            # d_comb[t, k, n] = sum_d res[k, d] * g[n, d]  (MatMul-bwd, fp32 accumulation)
            q00 += tl.sum(r0 * g0, axis=1)
            q01 += tl.sum(r0 * g1, axis=1)
            q02 += tl.sum(r0 * g2, axis=1)
            q03 += tl.sum(r0 * g3, axis=1)
            q10 += tl.sum(r1 * g0, axis=1)
            q11 += tl.sum(r1 * g1, axis=1)
            q12 += tl.sum(r1 * g2, axis=1)
            q13 += tl.sum(r1 * g3, axis=1)
            q20 += tl.sum(r2 * g0, axis=1)
            q21 += tl.sum(r2 * g1, axis=1)
            q22 += tl.sum(r2 * g2, axis=1)
            q23 += tl.sum(r2 * g3, axis=1)
            q30 += tl.sum(r3 * g0, axis=1)
            q31 += tl.sum(r3 * g1, axis=1)
            q32 += tl.sum(r3 * g2, axis=1)
            q33 += tl.sum(r3 * g3, axis=1)
        tl.store(d_post_ptr + t_off * HC + 0, dp0.to(d_post_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_post_ptr + t_off * HC + 1, dp1.to(d_post_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_post_ptr + t_off * HC + 2, dp2.to(d_post_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_post_ptr + t_off * HC + 3, dp3.to(d_post_ptr.dtype.element_ty), mask=t_mask)
        qb = t_off * (HC * HC)
        tl.store(d_comb_ptr + qb + 0, q00.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 1, q01.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 2, q02.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 3, q03.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 4, q10.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 5, q11.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 6, q12.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 7, q13.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 8, q20.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 9, q21.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 10, q22.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 11, q23.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 12, q30.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 13, q31.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 14, q32.to(d_comb_ptr.dtype.element_ty), mask=t_mask)
        tl.store(d_comb_ptr + qb + 15, q33.to(d_comb_ptr.dtype.element_ty), mask=t_mask)


@triton.jit
def _hc_collapse_fwd_kernel(
    pre_ptr,
    res_ptr,
    out_ptr,
    T,
    D,
    PRE_ST_T: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for t_i in range(pid, T, nprogs):
        t = t_i.to(tl.int64)  # type: ignore[attr-defined] # triton: device-side loop index
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            mask = d_off < D
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            # sequential k accumulation matches the eager Sum(dim=2) reduction order
            for k in tl.static_range(HC):
                pre_k = tl.load(pre_ptr + t * PRE_ST_T + k).to(tl.float32)
                res_v = tl.load(res_ptr + (t * HC + k) * D + d_off, mask=mask, other=0.0).to(tl.float32)
                acc += pre_k * res_v
            tl.store(out_ptr + t * D + d_off, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _hc_collapse_bwd_kernel(
    pre_ptr,
    res_ptr,
    g_ptr,
    d_pre_ptr,
    d_res_ptr,
    T,
    D,
    PRE_ST_T: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    h_off = tl.arange(0, HC)
    for t_i in range(pid, T, nprogs):
        t = t_i.to(tl.int64)  # type: ignore[attr-defined] # triton: device-side loop index
        pre_v = tl.load(pre_ptr + t * PRE_ST_T + h_off).to(tl.float32)  # [HC]
        d_pre_acc = tl.zeros([HC], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            mask = d_off < D
            g_v = tl.load(g_ptr + t * D + d_off, mask=mask, other=0.0).to(tl.float32)
            res_tile = tl.load(
                res_ptr + (t * HC + h_off[:, None]) * D + d_off[None, :], mask=mask[None, :], other=0.0
            ).to(tl.float32)  # [HC, BLOCK_D]
            # eager: fp32 promotion product rounded to bf16 at the stream-dtype cast
            tl.store(
                d_res_ptr + (t * HC + h_off[:, None]) * D + d_off[None, :],
                (pre_v[:, None] * g_v[None, :]).to(tl.bfloat16),
                mask=mask[None, :],
            )
            # eager: fp32 promotion product, fp32 accumulation (no bf16 rounding)
            d_pre_acc += tl.sum(g_v[None, :] * res_tile, axis=1)
        tl.store(d_pre_ptr + t * HC + h_off, d_pre_acc)


@triton.jit
def _hc_combine_fwd_kernel_generic(
    post_ptr,
    comb_ptr,
    out_ptr,
    res_ptr,
    new_ptr,
    T,
    D,
    POST_ST_T: tl.constexpr,
    COMB_ST_T: tl.constexpr,
    COMB_ST_K: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # Token-tiled (BLOCK_T rows) HC-generic face, structurally the hand-unrolled
    # production kernel with its 4-lanes spelled as ``tl.static_range`` unrolls:
    # scalar [BLOCK_T] post/comb lane loads at static offsets (no padded tile /
    # extract_slice -- this backend rejects tensor containers in jit and compiles
    # extract_slice forms far slower). Every mul/add computes in fp32 and rounds
    # once at the store (native mhc_post-aligned), accumulating in k order
    # exactly as the eager chain.
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for blk in range(pid, tl.cdiv(T, BLOCK_T), nprogs):
        t_off = (blk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        t_mask = t_off < T
        pb = post_ptr + t_off * POST_ST_T
        cb = comb_ptr + t_off * COMB_ST_T
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            m2 = t_mask[:, None] & (d_off < D)[None, :]
            out_v = tl.load(out_ptr + t_off[:, None] * D + d_off[None, :], mask=m2, other=0.0).to(tl.float32)
            base = (t_off * HC)[:, None] * D + d_off[None, :]
            for n in tl.static_range(HC):
                p_n = tl.load(pb + n, mask=t_mask, other=0.0).to(tl.float32)
                acc = p_n[:, None] * out_v
                for k in tl.static_range(HC):
                    # comb elements ride [BLOCK_T] loads at static (k, n)
                    # offsets; the 2D res tiles are L2-resident re-reads.
                    c_kn = tl.load(cb + k * COMB_ST_K + n, mask=t_mask, other=0.0).to(tl.float32)
                    r_k = tl.load(res_ptr + base + k * D, mask=m2, other=0.0).to(tl.float32)
                    acc = acc + c_kn[:, None] * r_k
                tl.store(new_ptr + base + n * D, acc.to(new_ptr.dtype.element_ty), mask=m2)


@triton.jit
def _hc_combine_bwd_kernel_generic(
    post_ptr,
    comb_ptr,
    out_ptr,
    res_ptr,
    g_ptr,
    dp_ptr,
    q_ptr,
    d_out_ptr,
    d_res_ptr,
    T,
    D,
    POST_ST_T: tl.constexpr,
    COMB_ST_T: tl.constexpr,
    COMB_ST_K: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # HC-generic twin of the production backward face: scalar [BLOCK_T] post/comb
    # lane loads at static offsets (no padded tiles / extract_slice -- this
    # backend rejects tensor containers in jit and compiles extract_slice forms
    # far slower). d_post and d_comb accumulate across D chunks in the fp32 RMW
    # scratches the caller zero-fills: one program per token tile, so the RMW
    # chain is program-sequential and deterministic, and the [BLOCK_T]
    # load-add-store pairs stay L2-resident. d_out / d_res accumulate
    # element-wise over D (no cross-D reduction); the k-order reference tests pin
    # this sequence against the eager chain.
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for blk in range(pid, tl.cdiv(T, BLOCK_T), nprogs):
        t_off = (blk * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
        t_mask = t_off < T
        pb = post_ptr + t_off * POST_ST_T
        cb = comb_ptr + t_off * COMB_ST_T
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            m2 = t_mask[:, None] & (d_off < D)[None, :]
            row = (t_off * HC)[:, None] * D + d_off[None, :]  # stream row: (t*HC + h) * D + d
            orow = t_off[:, None] * D + d_off[None, :]  # single-stream row: t * D + d
            out_v = tl.load(out_ptr + orow, mask=m2, other=0.0).to(tl.float32)
            # d_out[t, d] = sum_n bf16(post[n] * g[n, d])  (Mul-bwd + ReduceSum, sequential over HC)
            do_acc = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
            for n in tl.static_range(HC):
                p_n = tl.load(pb + n, mask=t_mask, other=0.0).to(tl.float32)
                g_n = tl.load(g_ptr + row + n * D, mask=m2, other=0.0).to(tl.float32)
                do_acc += p_n[:, None] * g_n
                # d_post[t, n] = sum_d g[n, d] * out[d]  (Mul-bwd + ReduceSum over D;
                # fp32 RMW into the dp scratch -- cross-chunk fp32 accumulation,
                # no intermediate rounding)
                dp_slot = dp_ptr + t_off * HC + n
                dp_prev = tl.load(dp_slot, mask=t_mask, other=0.0)
                tl.store(dp_slot, dp_prev + tl.sum(g_n * out_v, axis=1), mask=t_mask)
            tl.store(d_out_ptr + orow, do_acc.to(d_out_ptr.dtype.element_ty), mask=m2)
            for k in tl.static_range(HC):
                r_k = tl.load(res_ptr + row + k * D, mask=m2, other=0.0).to(tl.float32)
                # d_res[t, k, d] = sum_n comb[k, n] * g[n, d]  (MatMul-bwd, fp32 accumulation)
                dr = tl.zeros([BLOCK_T, BLOCK_D], dtype=tl.float32)
                for n in tl.static_range(HC):
                    g_n = tl.load(g_ptr + row + n * D, mask=m2, other=0.0).to(tl.float32)
                    c_kn = tl.load(cb + k * COMB_ST_K + n, mask=t_mask, other=0.0).to(tl.float32)
                    dr = dr + c_kn[:, None] * g_n
                    # d_comb[t, k, n] = sum_d res[k, d] * g[n, d]  (fp32 RMW into the
                    # q scratch; the [BLOCK_T] pair is L2-resident)
                    q_slot = q_ptr + t_off * (HC * HC) + k * HC + n
                    q_prev = tl.load(q_slot, mask=t_mask, other=0.0)
                    tl.store(q_slot, q_prev + tl.sum(r_k * g_n, axis=1), mask=t_mask)
                tl.store(d_res_ptr + row + k * D, dr.to(d_res_ptr.dtype.element_ty), mask=m2)


@triton.jit
def _hc_collapse_fwd_kernel_generic(
    pre_ptr,
    res_ptr,
    out_ptr,
    T,
    D,
    PRE_ST_T: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for t_i in range(pid, T, nprogs):
        t = t_i.to(tl.int64)  # type: ignore[attr-defined] # triton: device-side loop index
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            mask = d_off < D
            acc = tl.zeros([BLOCK_D], dtype=tl.float32)
            # sequential k accumulation matches the eager Sum(dim=2) reduction order
            for k in tl.static_range(HC):
                pre_k = tl.load(pre_ptr + t * PRE_ST_T + k).to(tl.float32)
                res_v = tl.load(res_ptr + (t * HC + k) * D + d_off, mask=mask, other=0.0).to(tl.float32)
                acc += pre_k * res_v
            tl.store(out_ptr + t * D + d_off, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _hc_collapse_bwd_kernel_generic(
    pre_ptr,
    res_ptr,
    g_ptr,
    d_pre_ptr,
    d_res_ptr,
    T,
    D,
    PRE_ST_T: tl.constexpr,
    HC: tl.constexpr,
    HC_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # HC-generic via a padded h tile (keeps the tile power-of-two-sized whatever
    # the backend requires; padded lanes load zeros and never store).
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    h_off = tl.arange(0, HC_PAD)
    h_mask = h_off < HC
    for t_i in range(pid, T, nprogs):
        t = t_i.to(tl.int64)  # type: ignore[attr-defined] # triton: device-side loop index
        pre_v = tl.load(pre_ptr + t * PRE_ST_T + h_off, mask=h_mask, other=0.0).to(tl.float32)  # [HC_PAD]
        d_pre_acc = tl.zeros([HC_PAD], dtype=tl.float32)
        for d0 in range(0, D, BLOCK_D):
            d_off = d0 + tl.arange(0, BLOCK_D)
            mask = d_off < D
            g_v = tl.load(g_ptr + t * D + d_off, mask=mask, other=0.0).to(tl.float32)
            res_tile = tl.load(
                res_ptr + (t * HC + h_off[:, None]) * D + d_off[None, :],
                mask=h_mask[:, None] & mask[None, :],
                other=0.0,
            ).to(tl.float32)  # [HC_PAD, BLOCK_D]
            # eager: fp32 promotion product rounded once at the stream-dtype cast
            tl.store(
                d_res_ptr + (t * HC + h_off[:, None]) * D + d_off[None, :],
                (pre_v[:, None] * g_v[None, :]).to(d_res_ptr.dtype.element_ty),
                mask=h_mask[:, None] & mask[None, :],
            )
            # eager: fp32 promotion product, fp32 accumulation (no intermediate rounding)
            d_pre_acc += tl.sum(g_v[None, :] * res_tile, axis=1)
        tl.store(
            d_pre_ptr + t * HC + h_off,
            d_pre_acc.to(d_pre_ptr.dtype.element_ty),
            mask=h_mask,
        )


def _probe_max_progs(device: torch.device) -> int:
    """Verify the 48-program persistent grid fully executes (NaN sentinel).

    One-shot probe mirroring ``causal_conv1d_ascendc._conv_bwd_probe_max_progs``:
    launches each production-constexpr binary over exactly ``_MAX_PROGS``
    tiles / token rows (combine: ``_COMBINE_BLOCK_T * _MAX_PROGS`` tokens, one
    tile per program; collapse: one token row per program) with outputs
    prefilled with NaN and zero inputs. Under ``TRITON_ALL_BLOCKS_PARALLEL=1``
    the launcher clamps blockNum to the physical block count and silently drops
    the blocks past the clamp (aiv mode 48, aicore mode 24), so any surviving
    NaN means the binary does not fully execute at the cap and the launchers
    must fall back to ``_MAX_PROGS_FALLBACK``. Zero inputs keep every computed
    value finite -- NaN can only come from the sentinel.

    Args:
        device (torch.device): Device to probe on.

    Returns:
        int: ``_MAX_PROGS`` when all four binaries fully executed, else
        ``_MAX_PROGS_FALLBACK``.
    """
    progs = _MAX_PROGS
    t = _COMBINE_BLOCK_T * _MAX_PROGS
    d = _COMBINE_BLOCK_D
    # Mirror the *production* specialization exactly: POST_ST_T / COMB_ST_T /
    # COMB_ST_K are tl.constexpr and triton additionally specializes on pointer
    # element dtypes, so any mismatch compiles a *different* binary than the one
    # production launches. Production sees fp32 post/comb (the sinkhorn mixes
    # are fp32 on both norm paths) with comb as the padded [B, S, HC, 8]
    # buffer's ``[:, :, :, :HC]`` slice view: POST_ST_T=4, COMB_ST_T=32,
    # COMB_ST_K=8; out/res/new/d_out/d_res are bf16 and d_post/d_comb follow
    # post/comb's fp32. A probe that does not mirror these dtypes/strides would
    # compile and verify different binaries than production launches, leaving the
    # real cap-48 grid unguarded. Runtime ints T/D only specialize
    # on (==1, %16), which the probe values share with the training shape.
    pad_align = 8  # the sinkhorn forward's block_align: the padded comb row stride
    post = torch.zeros(1, t, _PROD_HC, dtype=torch.float32, device=device)
    comb_padded = torch.zeros(1, t, _PROD_HC, pad_align, dtype=torch.float32, device=device)
    comb = comb_padded[:, :, :, :_PROD_HC]
    feat = torch.zeros(t, d, dtype=torch.bfloat16, device=device)
    res = torch.zeros(t, _PROD_HC, d, dtype=torch.bfloat16, device=device)
    new = torch.full((t, _PROD_HC, d), float("nan"), dtype=torch.bfloat16, device=device)
    grid = (min(triton.cdiv(t, _COMBINE_BLOCK_T), progs),)
    _hc_combine_fwd_kernel[grid](
        post,
        comb,
        feat,
        res,
        new,
        t,
        d,
        POST_ST_T=post.stride(1),
        COMB_ST_T=comb.stride(1),
        COMB_ST_K=comb.stride(2),
        HC=_PROD_HC,
        BLOCK_T=_COMBINE_BLOCK_T,
        BLOCK_D=d,
    )
    if torch.isnan(new).any().item():
        return _MAX_PROGS_FALLBACK
    d_post = torch.full((t, _PROD_HC), float("nan"), dtype=torch.float32, device=device)
    d_comb = torch.full((t, _PROD_HC, _PROD_HC), float("nan"), dtype=torch.float32, device=device)
    d_out = torch.full((t, d), float("nan"), dtype=torch.bfloat16, device=device)
    d_res = torch.full((t, _PROD_HC, d), float("nan"), dtype=torch.bfloat16, device=device)
    _hc_combine_bwd_kernel[grid](
        post,
        comb,
        feat,
        res,
        torch.zeros_like(res),
        d_post,
        d_comb,
        d_out,
        d_res,
        t,
        d,
        POST_ST_T=post.stride(1),
        COMB_ST_T=comb.stride(1),
        COMB_ST_K=comb.stride(2),
        HC=_PROD_HC,
        BLOCK_T=_COMBINE_BLOCK_T,
        BLOCK_D=d,
    )
    if any(torch.isnan(x).any().item() for x in (d_post, d_comb, d_out, d_res)):
        return _MAX_PROGS_FALLBACK
    tc = _MAX_PROGS
    dc = _BLOCK_D
    pre = torch.zeros(tc, _PROD_HC, dtype=torch.float32, device=device)
    streams = torch.zeros(tc, _PROD_HC, dc, dtype=torch.bfloat16, device=device)
    cout = torch.full((tc, dc), float("nan"), dtype=torch.bfloat16, device=device)
    cgrid = (min(tc, progs),)
    _hc_collapse_fwd_kernel[cgrid](pre, streams, cout, tc, dc, PRE_ST_T=pre.stride(1), HC=_PROD_HC, BLOCK_D=dc)
    if torch.isnan(cout).any().item():
        return _MAX_PROGS_FALLBACK
    d_pre = torch.full((tc, _PROD_HC), float("nan"), dtype=torch.float32, device=device)
    d_streams = torch.full((tc, _PROD_HC, dc), float("nan"), dtype=torch.bfloat16, device=device)
    _hc_collapse_bwd_kernel[cgrid](
        pre,
        streams,
        torch.zeros_like(cout),
        d_pre,
        d_streams,
        tc,
        dc,
        PRE_ST_T=pre.stride(1),
        HC=_PROD_HC,
        BLOCK_D=dc,
    )
    if torch.isnan(d_pre).any().item() or torch.isnan(d_streams).any().item():
        return _MAX_PROGS_FALLBACK
    return progs


def _resolve_max_progs(device: torch.device) -> None:
    """Lazily fill ``_TRITON_MAX_PROGS[0]`` from the one-shot NaN-sentinel
    probe."""
    if _TRITON_MAX_PROGS[0] is None:
        try:
            _TRITON_MAX_PROGS[0] = _probe_max_progs(device)
        except Exception as exc:  # noqa: BLE001 - same blanket probe as the fused conv
            # Make the fallback reason visible: any probe failure (including a
            # transient first-call OOM) latches the conservative cap for the
            # whole process, and the engagement prints below do not distinguish
            # a probed cap from a fallback one.
            print(
                f"[glm53] max-progs probe failed ({exc!r}); latching fallback cap {_MAX_PROGS_FALLBACK}",
                flush=True,
            )
            _TRITON_MAX_PROGS[0] = _MAX_PROGS_FALLBACK


class _HcCombineFunction(torch.autograd.Function):
    """Fused combine forward/backward.

    The forward replicates the eager broadcast chain (``_hc_post_eager``)
    bitwise -- ``p·x`` seeds the accumulator, one ``comb_k·res_k`` product +
    add per stream in k order, one bf16 round at the store. The backward
    returns ``d_x`` / ``d_res`` bitwise equal to the eager autograd face;
    ``d_post`` / ``d_comb`` differ only in fp32 D-reduction order.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx,
        post: torch.Tensor,
        comb: torch.Tensor,
        out: torch.Tensor,
        res: torch.Tensor,
    ) -> torch.Tensor:
        t_tokens = res.shape[0] * res.shape[1]
        hc = res.shape[2]
        feat = res.shape[3]
        _combine_grid = (min(triton.cdiv(t_tokens, _COMBINE_BLOCK_T), _TRITON_MAX_PROGS[0] or _MAX_PROGS),)
        # Fast path (production shape: hc4 + bf16 + fold-consistent post/comb +
        # contiguous out/res): the eligibility chain is inlined and the hc4 face
        # launches with no other per-call host work. Anything off this shape
        # falls through to layout self-healing + the HC-generic face below.
        if (
            hc == _PROD_HC
            and res.dtype is torch.bfloat16
            and post.dim() >= 2
            and post.stride(-1) == 1
            and post.stride(0) == post.shape[1] * post.stride(1)
            and comb.dim() >= 2
            and comb.stride(-1) == 1
            and comb.stride(0) == comb.shape[1] * comb.stride(1)
        ):
            out2 = out.reshape(t_tokens, feat)
            res2 = res.reshape(t_tokens, hc, feat)
            if out2.is_contiguous() and res2.is_contiguous():
                new = torch.empty_like(res2)
                _hc_combine_fwd_kernel[_combine_grid](
                    post,
                    comb,
                    out2,
                    res2,
                    new,
                    t_tokens,
                    feat,
                    POST_ST_T=post.stride(1),
                    COMB_ST_T=comb.stride(1),
                    COMB_ST_K=comb.stride(2),
                    HC=hc,
                    BLOCK_T=_COMBINE_BLOCK_T,
                    BLOCK_D=_COMBINE_BLOCK_D,
                )
                ctx.save_for_backward(post, comb, out2, res2)  # type: ignore[attr-defined]
                ctx.orig_shapes = (post.shape, comb.shape, out.shape, res.shape)  # type: ignore[attr-defined]
                return new.view(res.shape)
        # Slow path: layout self-healing (post/comb ride stride params that cover
        # fold-consistent layouts, so production's padded sinkhorn views stay
        # uncopied); non-foldable or non-contiguous tensors are normalized once.
        post = post if _fold_strided(post) else post.contiguous()
        comb = comb if _fold_strided(comb) else comb.contiguous()
        out2 = out.reshape(t_tokens, feat)
        res2 = res.reshape(t_tokens, hc, feat)
        if not out2.is_contiguous():
            out2 = out2.contiguous()
        if not res2.is_contiguous():
            res2 = res2.contiguous()
        new = torch.empty_like(res2)
        _hc_combine_fwd_kernel_generic[_combine_grid](
            post,
            comb,
            out2,
            res2,
            new,
            t_tokens,
            feat,
            POST_ST_T=post.stride(1),
            COMB_ST_T=comb.stride(1),
            COMB_ST_K=comb.stride(2),
            HC=hc,
            BLOCK_T=_COMBINE_BLOCK_T,
            BLOCK_D=_COMBINE_BLOCK_D,
        )
        ctx.save_for_backward(post, comb, out2, res2)  # type: ignore[attr-defined]
        ctx.orig_shapes = (post.shape, comb.shape, out.shape, res.shape)  # type: ignore[attr-defined]
        return new.view(res.shape)

    @staticmethod
    @once_differentiable
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, grad_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        post2, comb2, out2, res2 = ctx.saved_tensors  # type: ignore[attr-defined]
        t_tokens, hc, feat = res2.shape
        g = grad_new.reshape(t_tokens, hc, feat).contiguous()
        d_out = torch.empty(t_tokens, feat, dtype=res2.dtype, device=res2.device)
        d_res = torch.empty_like(res2)
        if hc == _PROD_HC and res2.dtype is torch.bfloat16:
            d_post = torch.empty(t_tokens, hc, dtype=post2.dtype, device=res2.device)
            d_comb = torch.empty(t_tokens, hc, hc, dtype=comb2.dtype, device=res2.device)
            _hc_combine_bwd_kernel[
                (min(triton.cdiv(t_tokens, _COMBINE_BLOCK_T), _TRITON_MAX_PROGS[0] or _MAX_PROGS),)
            ](
                post2,
                comb2,
                out2,
                res2,
                g,
                d_post,
                d_comb,
                d_out,
                d_res,
                t_tokens,
                feat,
                POST_ST_T=post2.stride(1),
                COMB_ST_T=comb2.stride(1),
                COMB_ST_K=comb2.stride(2),
                HC=hc,
                BLOCK_T=_COMBINE_BLOCK_T,
                BLOCK_D=_COMBINE_BLOCK_D,
            )
        else:
            # fp32 RMW scratches for the cross-chunk accumulators (d_post /
            # d_comb): the kernel load-add-stores [BLOCK_T] 1D pairs per chunk,
            # deterministic per the one-program-per-tile ownership. Both cast to
            # their leaf dtypes once here (no-ops for fp32).
            dp_buf = torch.zeros(t_tokens, hc, dtype=torch.float32, device=res2.device)
            q_buf = torch.zeros(t_tokens, hc, hc, dtype=torch.float32, device=res2.device)
            _hc_combine_bwd_kernel_generic[
                (min(triton.cdiv(t_tokens, _COMBINE_BLOCK_T), _TRITON_MAX_PROGS[0] or _MAX_PROGS),)
            ](
                post2,
                comb2,
                out2,
                res2,
                g,
                dp_buf,
                q_buf,
                d_out,
                d_res,
                t_tokens,
                feat,
                POST_ST_T=post2.stride(1),
                COMB_ST_T=comb2.stride(1),
                COMB_ST_K=comb2.stride(2),
                HC=hc,
                BLOCK_T=_COMBINE_BLOCK_T,
                BLOCK_D=_COMBINE_BLOCK_D,
            )
            d_comb = q_buf.to(comb2.dtype)
            d_post = dp_buf.to(post2.dtype)
        post_shape, comb_shape, out_shape, res_shape = ctx.orig_shapes  # type: ignore[attr-defined]
        return (
            d_post.view(post_shape),
            d_comb.view(comb_shape),
            d_out.view(out_shape),
            d_res.view(res_shape),
        )


class _HcCollapseFunction(torch.autograd.Function):
    """Fused collapse forward/backward matching the eager autograd chain."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, pre: torch.Tensor, streams: torch.Tensor
    ) -> torch.Tensor:
        t_tokens = streams.shape[0] * streams.shape[1]
        hc = streams.shape[2]
        feat = streams.shape[3]
        # Fast path (production shape: hc4 + bf16 + fold-consistent pre +
        # contiguous streams): the eligibility chain is inlined and the hc4 face
        # launches with no other per-call host work (BLOCK_D is the hc4 constant
        # here). Anything off this shape falls through to layout self-healing +
        # the HC-generic face below.
        if (
            hc == _PROD_HC
            and streams.dtype is torch.bfloat16
            and pre.dim() >= 2
            and pre.stride(-1) == 1
            and pre.stride(0) == pre.shape[1] * pre.stride(1)
        ):
            streams2 = streams.reshape(t_tokens, hc, feat)
            if streams2.is_contiguous():
                out = torch.empty(t_tokens, feat, dtype=streams.dtype, device=streams.device)
                _hc_collapse_fwd_kernel[(min(t_tokens, _TRITON_MAX_PROGS[0] or _MAX_PROGS),)](
                    pre, streams2, out, t_tokens, feat, PRE_ST_T=pre.stride(1), HC=hc, BLOCK_D=_BLOCK_D
                )
                ctx.save_for_backward(pre, streams2)  # type: ignore[attr-defined]
                ctx.orig_shapes = (pre.shape, streams.shape)  # type: ignore[attr-defined]
                return out.view(streams.shape[0], streams.shape[1], feat)
        # Slow path: layout self-healing (pre rides the PRE_ST_T stride param,
        # which only covers fold-consistent layouts -- anything else is normalized
        # once here) + BLOCK_D shrunk with HC as a tile-size heuristic.
        block_d = min(_BLOCK_D, _COLLAPSE_UB_ELEMS // hc)
        pre_f = pre if _fold_strided(pre) else pre.contiguous()
        streams2 = streams.reshape(t_tokens, hc, feat)
        if not streams2.is_contiguous():
            streams2 = streams2.contiguous()
        out = torch.empty(t_tokens, feat, dtype=streams.dtype, device=streams.device)
        # hc_mult==4 + bf16 rides the verbatim hand-unrolled production face (its
        # BiShengIR code quality is far above the generic loop form); every other
        # shape takes the HC-generic face.
        if hc == _PROD_HC and streams.dtype is torch.bfloat16:
            _hc_collapse_fwd_kernel[(min(t_tokens, _TRITON_MAX_PROGS[0] or _MAX_PROGS),)](
                pre_f, streams2, out, t_tokens, feat, PRE_ST_T=pre_f.stride(1), HC=hc, BLOCK_D=block_d
            )
        else:
            _hc_collapse_fwd_kernel_generic[(min(t_tokens, _TRITON_MAX_PROGS[0] or _MAX_PROGS),)](
                pre_f, streams2, out, t_tokens, feat, PRE_ST_T=pre_f.stride(1), HC=hc, BLOCK_D=block_d
            )
        ctx.save_for_backward(pre_f, streams2)  # type: ignore[attr-defined]
        ctx.orig_shapes = (pre.shape, streams.shape)  # type: ignore[attr-defined]
        return out.view(streams.shape[0], streams.shape[1], feat)

    @staticmethod
    @once_differentiable
    def backward(  # type: ignore[override]
        ctx: torch.autograd.function.FunctionCtx, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pre2, streams2 = ctx.saved_tensors  # type: ignore[attr-defined]
        t_tokens, hc, feat = streams2.shape
        block_d = min(_BLOCK_D, _COLLAPSE_UB_ELEMS // hc)
        g = grad_out.reshape(t_tokens, feat).contiguous()
        d_pre = torch.empty(t_tokens, hc, dtype=pre2.dtype, device=streams2.device)
        d_res = torch.empty_like(streams2)
        if hc == _PROD_HC and streams2.dtype is torch.bfloat16:
            _hc_collapse_bwd_kernel[(min(t_tokens, _TRITON_MAX_PROGS[0] or _MAX_PROGS),)](
                pre2, streams2, g, d_pre, d_res, t_tokens, feat, PRE_ST_T=pre2.stride(1), HC=hc, BLOCK_D=block_d
            )
        else:
            # tl.arange needs a power of two: pad the h tile for non-pow2 HC.
            hc_pad = triton.next_power_of_2(hc)
            _hc_collapse_bwd_kernel_generic[(min(t_tokens, _TRITON_MAX_PROGS[0] or _MAX_PROGS),)](
                pre2,
                streams2,
                g,
                d_pre,
                d_res,
                t_tokens,
                feat,
                PRE_ST_T=pre2.stride(1),
                HC=hc,
                HC_PAD=hc_pad,
                BLOCK_D=block_d,
            )
        pre_shape, streams_shape = ctx.orig_shapes  # type: ignore[attr-defined]
        return d_pre.view(pre_shape), d_res.view(streams_shape)


def _fold_strided(t: torch.Tensor) -> bool:
    """``[B, S, ...]`` fold-consistent strides with a unit innermost axis.

    Covers both the contiguous fresh buffers and the padded / split views the mHC producers hand out (``comb`` is a
    ``[.., HC, 8]`` slice view); folding ``B`` into ``S`` needs ``stride(0) == S * stride(1)``.
    """
    return t.dim() >= 2 and t.stride(-1) == 1 and t.stride(0) == t.shape[1] * t.stride(1)


def _combine_native_servable(post: torch.Tensor, comb: torch.Tensor) -> bool:
    """Preconditions for the native ``mhc_post`` call.

    The aclnn/GE contract pins ``h_res``/``h_post`` to DT_FLOAT (the fp32 sinkhorn mixes); without this check a bf16
    call would reach the native op and raise.
    """
    return post.dtype == torch.float32 and comb.dtype == torch.float32


def hc_combine(
    post: torch.Tensor,
    comb: torch.Tensor,
    out: torch.Tensor,
    res: torch.Tensor,
) -> torch.Tensor:
    """Apply the mHC stream update ``new = post ⊙ out + combᵀ @ res``.

    Args:
        post (torch.Tensor): Stream placement weights ``[B, S, H]``.
        comb (torch.Tensor): Stream mixer matrix ``[B, S, H, H]`` (indexed ``comb[k, n]``).
        out (torch.Tensor): Sublayer output ``[B, S, D]``.
        res (torch.Tensor): Residual streams ``[B, S, H, D]``.

    Returns:
        torch.Tensor: Updated streams ``[B, S, H, D]``.
    """
    if res.device.type != _MHC_DEVICE:
        raise ValueError(f"mHC fused inputs must live on the process device ({_MHC_DEVICE}), got {res.device.type}")
    # Native arm keeps the full precondition set the triton face self-heals around:
    # the external op takes hc4/bf16/fold-consistent/contiguous tensors only, and a
    # rejection inside it latches the triton fallback for the whole process.
    if (
        MHC_COMBINE_BACKEND == "cann"
        and _COT_MHC_POST is not None
        and res.shape[2] == _PROD_HC
        and res.dtype is torch.bfloat16
        and out.dtype is torch.bfloat16
        and out.is_contiguous()
        and res.is_contiguous()
        and _fold_strided(post)
        and _fold_strided(comb)
        and _combine_native_servable(post, comb)
    ):
        if not _NATIVE_STATE["latched"]:
            try:
                if not _NATIVE_STATE["engaged"]:
                    _NATIVE_STATE["engaged"] = True
                    try:
                        rank = torch.distributed.get_rank()
                    except Exception:  # not launched under torch.distributed (unit tests)
                        rank = 0
                    print(f"[glm53] hc_combine native mhc_post engaged (rank {rank})", flush=True)
                return _COT_MHC_POST(res, comb, out, post)
            except Exception as exc:
                # Latch after the first rejection so a broken op-side contract costs one
                # failed call instead of one failed call per hc_combine invocation for the
                # rest of the process; the exception text is logged, never swallowed.
                _NATIVE_STATE["latched"] = True
                print(
                    f"[glm53] hc_combine native mhc_post rejected ({exc!r}); "
                    "latching the triton fallback for the rest of this process",
                    flush=True,
                )
    _resolve_max_progs(res.device)
    if not _LOG_STATE["combine"]:
        _LOG_STATE["combine"] = True
        print(f"[glm53] hc_combine fused engaged: token-tiled kernels, max_progs={_TRITON_MAX_PROGS[0]}", flush=True)
    return _HcCombineFunction.apply(post, comb, out, res)


def hc_collapse(pre: torch.Tensor, streams: torch.Tensor) -> torch.Tensor:
    """Collapse streams into the sublayer input ``collapsed = Σₖ preₖ ·
    streamₖ``.

    Pure fused entry: the caller (``mhc.py`` ``hc_pre``) gates it with
    ``MHC_COLLAPSE_FUSED`` (plus the process-level device and the entry point).

    Args:
        pre (torch.Tensor): Collapse weights ``[B, S, H]`` (fp32 mHC mixes).
        streams (torch.Tensor): Residual streams ``[B, S, H, D]``.

    Returns:
        torch.Tensor: Collapsed sublayer input ``[B, S, D]``.
    """
    if streams.device.type != _MHC_DEVICE:
        raise ValueError(
            f"mHC fused inputs must live on the process device ({_MHC_DEVICE}), got {streams.device.type}"
        )
    _resolve_max_progs(streams.device)
    if not _LOG_STATE["collapse"]:
        _LOG_STATE["collapse"] = True
        print(f"[glm53] hc_collapse fused engaged: max_progs={_TRITON_MAX_PROGS[0]}", flush=True)
    return _HcCollapseFunction.apply(pre, streams)
