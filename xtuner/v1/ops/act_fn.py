import os
from functools import partial
from typing import Callable

import torch
import triton
import triton.language as tl
from torch.nn import functional as F

from xtuner.v1.utils.device import get_device


# Persistent-grid cap, at the aiv-mode physical block count (48): binaries compiled
# WITH TRITON_ALL_BLOCKS_PARALLEL=1 replay correctly past the physical count (see
# kda_op._SEG_COPY_MAX_PROGS; conv-bwd/mhc_fused have run
# 48, this kernel family probed NaN-free and bitwise-equal at 48 vs 24), while a
# stale cache compiled without the flag still silently drops blocks past the
# aicore-mode clamp of 24 -- the same guard every capped kernel here carries.
_GATED_ACT_MAX_PROGS = 48

try:
    _NPU_AVAILABLE = torch.npu.is_available()  # type: ignore[attr-defined]
except (ImportError, AttributeError):  # pragma: no cover - CPU-only environments
    _NPU_AVAILABLE = False

# Process-level device family, judged exactly once per process (the same latch as the mHC
# family): every fused-vs-eager dispatch condition keys on this constant -- no per-call
# tensor-device reads (a foreign-device tensor fails loudly at the kernel launch instead).
_DEVICE = get_device()

# Old-face arm, resolved once at import (never on the hot path): ``XTUNER_MOE_GATED_ACT_FORCE_EAGER=1``
# routes BOTH clamped-SwiGLU entry points -- ``get_gated_act_fn``'s separate-projection
# dispatch and the fused-projection ``npu_clamped_swiglu_bitexact`` -- to the retired
# bf16-materialized eager chains, the only reachable form of the pre-fusion numerics.
_GATED_ACT_FORCE_EAGER = os.environ.get("XTUNER_MOE_GATED_ACT_FORCE_EAGER", "0") == "1"

# Regime switch, resolved once at import (never on the hot path): ``XTUNER_NPU_FUSED_CLAMPED_ACT=0``
# pins both clamped-SwiGLU faces to the canonical pure-torch fp32 chain
# (:class:`_TorchClampedSiluFn` / :class:`_TorchClampedSwigluFaceFn`) -- bitwise-identical
# numerics, different implementation. Unset (=1) serves the fully fused triton kernels.
_FUSED_CLAMPED_ACT = os.environ.get("XTUNER_NPU_FUSED_CLAMPED_ACT", "1") == "1"


@triton.jit
def _clamped_silu_mul_fwd_kernel(
    g_ptr,
    u_ptr,
    o_ptr,
    R,
    C,
    GS,
    US,
    U_OFF,
    limit,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """out = silu(gate.clamp(max=limit)) * up.clamp(±limit), one pass.

    Serves both layouts: separate projections (``g_ptr``/``u_ptr`` distinct,
    ``U_OFF=0``) and the fused ``[..., 2C]`` gate/up tensor (same base pointer,
    ``GS=US=2C``, ``U_OFF=C``). Strict fp32 regime: every intermediate stays
    fp32 and rounds once at the store cast, bit for bit the pure-torch fp32
    chain (the canonical reference the ``=0`` arm serves). Any ``C`` is
    served: partial tiles are masked inside the loop.
    """
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    n_tiles = (C + BC - 1) // BC
    r_off = tl.arange(0, BR)
    c_off = tl.arange(0, BC)
    for t in range(pid, tl.cdiv(R, BR) * n_tiles, nprogs):
        rt = t // n_tiles
        ct = t % n_tiles
        rows = rt * BR + r_off
        rmask = rows < R
        cols = ct * BC + c_off
        m2 = rmask[:, None] & (cols < C)[None, :]
        r64 = rows[:, None].to(tl.int64)
        base_g = r64 * GS + cols[None, :]
        base_u = r64 * US + U_OFF + cols[None, :]
        g = tl.load(g_ptr + base_g, mask=m2, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + base_u, mask=m2, other=0.0).to(tl.float32)
        # PropagateNan.ALL: the default (NONE) would clamp a NaN input to a finite
        # bound and silently swallow it, while the eager clamp/silu chain propagates
        # NaN -- the fused path must keep the loud failure the zero-nan acceptance
        # invariant relies on. Finite inputs are unaffected bit for bit.
        g = tl.minimum(g, limit, propagate_nan=tl.PropagateNan.ALL)
        u = tl.minimum(
            tl.maximum(u, -limit, propagate_nan=tl.PropagateNan.ALL), limit, propagate_nan=tl.PropagateNan.ALL
        )
        # division-form silu: bit for bit what aclnnSilu/F.silu computes (the
        # x*sigmoid(x) spelling differs by 1 fp32 ulp)
        s = g / (1.0 + tl.exp(-g))
        tl.store(o_ptr + r64 * C + cols[None, :], (s * u).to(o_ptr.dtype.element_ty), mask=m2)


@triton.jit
def _clamped_silu_mul_bwd_kernel(
    g_ptr,
    u_ptr,
    dout_ptr,
    dg_ptr,
    du_ptr,
    R,
    C,
    GS,
    US,
    U_OFF,
    DGS,
    DUS,
    DU_OFF,
    limit,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Backward of the fused clamped SwiGLU (both layouts).

    Follows the canonical fp32 backward's op order: ``d_silu_in = dout * up_c``,
    silu-backward in fp32, then the two clamp select masks. The masks test the
    ORIGINAL (pre-clamp) values and pass the boundary inclusive -- ``g <=
    limit`` / ``|u| <= limit`` -- identical to aten clamp backward. Any ``C``
    is served: partial tiles are masked inside the loop.
    """
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    n_tiles = (C + BC - 1) // BC
    r_off = tl.arange(0, BR)
    c_off = tl.arange(0, BC)
    for t in range(pid, tl.cdiv(R, BR) * n_tiles, nprogs):
        rt = t // n_tiles
        ct = t % n_tiles
        rows = rt * BR + r_off
        rmask = rows < R
        cols = ct * BC + c_off
        m2 = rmask[:, None] & (cols < C)[None, :]
        r64 = rows[:, None].to(tl.int64)
        g0 = tl.load(g_ptr + r64 * GS + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        u0 = tl.load(u_ptr + r64 * US + U_OFF + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + r64 * C + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        # PropagateNan.ALL mirrors the forward clamp and aten clamp semantics: the
        # select masks below still zero the NaN positions' own clamp gradient (NaN
        # fails both comparisons, as in eager), while the cross terms keep the NaN.
        g = tl.minimum(g0, limit, propagate_nan=tl.PropagateNan.ALL)
        u = tl.minimum(
            tl.maximum(u0, -limit, propagate_nan=tl.PropagateNan.ALL), limit, propagate_nan=tl.PropagateNan.ALL
        )
        # explicit division-form sigmoid and silu: bit for bit what torch.sigmoid
        # and the materialized F.silu output compute (tl.sigmoid lowers
        # context-dependently inside a mul chain)
        sig = 1.0 / (1.0 + tl.exp(-g))
        s = g / (1.0 + tl.exp(-g))
        d_silu_in = dout * u
        dg = d_silu_in * sig * (1.0 + g * (1.0 - sig))
        du = dout * s
        dg = tl.where(g0 <= limit, dg, 0.0)
        du = tl.where((u0 >= -limit) & (u0 <= limit), du, 0.0)
        tl.store(dg_ptr + r64 * DGS + cols[None, :], dg.to(dg_ptr.dtype.element_ty), mask=m2)
        tl.store(du_ptr + r64 * DUS + DU_OFF + cols[None, :], du.to(du_ptr.dtype.element_ty), mask=m2)


def _gated_fused_ok(gate: torch.Tensor, up: torch.Tensor) -> bool:
    """Gate for the fused separate-gate/up path: NPU, floating dtype pair, sane shapes.

    Any activation-axis width is served (partial tiles are masked inside the
    kernel). Contiguity is normalized by the caller, not gated here. Mixed
    gate/up dtypes are not served: like the other rejections here, they route
    to the canonical torch face.

    Args:
        gate (torch.Tensor): Gate projection output ``[..., C]``.
        up (torch.Tensor): Up projection output, same shape and dtype as ``gate``.

    Returns:
        bool: Whether :class:`_GatedClampedSiluFn` can serve the pair.
    """
    return (
        _NPU_AVAILABLE
        and _DEVICE == "npu"
        and gate.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and up.dtype == gate.dtype
        and gate.shape == up.shape
        and gate.dim() >= 1
        and gate.shape[-1] > 0
        and gate.numel() > 0
    )


class _GatedClampedSiluFn(torch.autograd.Function):
    """Fused ``silu(clamp_max(gate, L)) * clamp(up, ±L)`` for separate projections.

    One triton kernel per direction replaces the eager 4-op forward chain
    (aclnnClamp x2, aclnnSilu, aclnnMul) -- the per-call cost of the shared
    expert / dense MLP activations. Strict fp32 regime: every intermediate
    stays fp32 and rounds once at the store cast, bit for bit the canonical
    pure-torch face (:class:`_TorchClampedSiluFn`), which
    tests/model/test_glm53_gated_act_fuse.py asserts bitwise on NPU.

    Backward consumes ``grad_out`` as given and stores ``dg``/``du`` in the
    inputs' dtype (``empty_like``); an fp32 ``grad_out`` into a 16-bit graph
    would be silently narrowed.
    """

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:  # noqa: ANN001
        c = gate.shape[-1]
        rows = gate.numel() // c
        out = torch.empty_like(gate)
        bc = _fused_tile_bc(c)
        _clamped_silu_mul_fwd_kernel[(_GATED_ACT_MAX_PROGS,)](
            gate,
            up,
            out,
            rows,
            c,
            c,
            c,
            0,
            limit,
            BR=_fused_tile_br(bc),
            BC=bc,
            num_warps=_fused_num_warps(gate.dtype),
        )
        ctx.save_for_backward(gate, up)
        ctx.limit = limit
        return out

    @staticmethod
    def backward(  # noqa: ANN001
        ctx, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        gate, up = ctx.saved_tensors
        c = gate.shape[-1]
        rows = gate.numel() // c
        # Both buffers are allocated whenever either half is needed: the kernel
        # stores both halves unconditionally, so neither lane can alias an input.
        grad_gate = torch.empty_like(gate)
        grad_up = torch.empty_like(up)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            bc = _fused_tile_bc(c)
            br = _fused_tile_br(bc)
            _clamped_silu_mul_bwd_kernel[(_GATED_ACT_MAX_PROGS,)](
                gate,
                up,
                grad_out.contiguous(),
                grad_gate,
                grad_up,
                rows,
                c,
                c,
                c,
                0,
                c,
                c,
                0,
                ctx.limit,
                BR=br,
                BC=bc,
                num_warps=_fused_num_warps(gate.dtype),
            )
        return (grad_gate if ctx.needs_input_grad[0] else None, grad_up if ctx.needs_input_grad[1] else None, None)


class _TorchClampedSiluFn(torch.autograd.Function):
    """Canonical pure-torch fp32 face of the clamped SwiGLU (separate projections).

    The ``=0`` arm and every gate-rejected pair route here: strict fp32 math
    with one store cast, op for op the fused kernel's chain (clamp x2, silu,
    mul; backward ``dg = ((dout*u)*sig)*(1+g*(1-sig))`` with the same inclusive
    pre-clamp masks). This face -- not the retired bf16-materialized eager
    chain -- defines the numerics the fused kernel must match bit for bit.
    """

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:  # noqa: ANN001
        g = gate.float().clamp(max=limit)
        u = up.float().clamp(min=-limit, max=limit)
        s = F.silu(g)
        out = (s * u).to(gate.dtype)
        # save the original (narrow-dtype) inputs: the upcast is exact, so the
        # backward recomputes identical fp32 operands at half the stashed bytes
        ctx.save_for_backward(gate, up)
        ctx.limit = limit
        ctx.source_dtype = gate.dtype
        return out

    @staticmethod
    def backward(  # noqa: ANN001
        ctx, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        if not (ctx.needs_input_grad[0] or ctx.needs_input_grad[1]):
            return None, None, None
        g0, u0 = ctx.saved_tensors
        go32 = grad_out.float()
        g = g0.float().clamp(max=ctx.limit)
        u = u0.float().clamp(min=-ctx.limit, max=ctx.limit)
        sig = torch.sigmoid(g)
        s = F.silu(g)
        dg = go32 * u * sig * (1.0 + g * (1.0 - sig))
        du = go32 * s
        dg = torch.where(g0 <= ctx.limit, dg, 0.0)
        du = torch.where((u0 >= -ctx.limit) & (u0 <= ctx.limit), du, 0.0)
        return dg.to(ctx.source_dtype), du.to(ctx.source_dtype), None


class _TorchClampedSwigluFaceFn(torch.autograd.Function):
    """Canonical pure-torch fp32 face of the clamped SwiGLU (fused ``[..., 2C]`` layout).

    Same numerics as :class:`_TorchClampedSiluFn` on the two chunk halves;
    backward writes both halves of ``dx``. Works for any ``split_dim``.
    """

    @staticmethod
    def forward(ctx, fused_x: torch.Tensor, split_dim: int, limit: float) -> torch.Tensor:  # noqa: ANN001
        g0, u0 = fused_x.chunk(2, dim=split_dim)
        g = g0.float().clamp(max=limit)
        u = u0.float().clamp(min=-limit, max=limit)
        s = F.silu(g)
        out = (s * u).to(fused_x.dtype)
        ctx.save_for_backward(g0, u0)
        ctx.limit = limit
        ctx.split_dim = split_dim
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None
        g0, u0 = ctx.saved_tensors
        go32 = grad_out.float()
        g = g0.float().clamp(max=ctx.limit)
        u = u0.float().clamp(min=-ctx.limit, max=ctx.limit)
        sig = torch.sigmoid(g)
        s = F.silu(g)
        dg = go32 * u * sig * (1.0 + g * (1.0 - sig))
        du = go32 * s
        dg = torch.where(g0.float() <= ctx.limit, dg, 0.0)
        du = torch.where((u0.float() >= -ctx.limit) & (u0.float() <= ctx.limit), du, 0.0)
        d = ctx.split_dim % g0.dim()
        shape = list(g0.shape)
        shape[d] *= 2
        dx = torch.empty(shape, dtype=g0.dtype, device=g0.device)
        halves = dx.chunk(2, dim=d)
        halves[0].copy_(dg.to(dx.dtype))
        halves[1].copy_(du.to(dx.dtype))
        return dx, None, None


def _fused_gated_clamped_silu(
    limit: float, act_fn: Callable[[torch.Tensor], torch.Tensor]
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Build the NPU fused callable for ``(gate, up) -> silu(gate.clamp(max=L)) * up.clamp(±L)``.

    Args:
        limit (float): ``swiglu_limit`` clamp bound.
        act_fn (Callable[[torch.Tensor], torch.Tensor]): The gate activation resolved by
            ``get_gated_act_fn``; serves foreign-device tensors, whose device the
            process-level latch cannot judge.

    Returns:
        Callable[[torch.Tensor, torch.Tensor], torch.Tensor]: The activation; any pair the
        fused gate cannot serve routes to the canonical torch face.
    """

    def _act(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.device.type != _DEVICE:
            # Foreign-device tensors (CPU tensors on an NPU build, e.g. the vision
            # tower's CPU-side tests) keep the eager chain: the process latch is
            # device-level, so the fused gate cannot judge them and the triton
            # launch would neither reject nor compute them correctly.
            return act_fn(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)
        if _gated_fused_ok(gate, up):
            gc, uc = gate.contiguous(), up.contiguous()
            if _FUSED_CLAMPED_ACT:
                return _GatedClampedSiluFn.apply(gc, uc, limit)
            return _TorchClampedSiluFn.apply(gc, uc, limit)
        return _TorchClampedSiluFn.apply(gate, up, limit)

    return _act


def _fused_tile_bc(c: int) -> int:
    """Pow2 tile width for the norm axis ``c``, capped at 512 lanes per tile.

    Wider axes loop over column tiles inside the kernel, so every width is
    served; narrower axes are masked inside the tile.

    Args:
        c (int): Norm-axis width (positive).

    Returns:
        int: The per-tile width.
    """
    bc = 64
    while bc < c and bc < 512:
        bc *= 2
    return bc


def _fused_tile_br(bc: int) -> int:
    return max(8, 4096 // bc)


def _fused_num_warps(dtype: torch.dtype) -> int:
    # fp32 tiles hold twice the register bytes at the same 4096-element block;
    # fp32 keeps 8 warps, the 16-bit dtypes run 4.
    return 8 if dtype == torch.float32 else 4


def rms_norm_gated_fusable(x: torch.Tensor, g: torch.Tensor, weight: torch.Tensor) -> bool:
    """Public gate: whether the fully fused kernel can serve this triple.

    Args:
        x (torch.Tensor): Input ``[..., C]`` (bf16, fp16 or fp32).
        g (torch.Tensor): Gate, same shape and dtype as ``x``.
        weight (torch.Tensor): Norm scale ``[C]`` (fp32).

    Returns:
        bool: Whether :func:`fused_rms_norm_gated` can serve the triple.
    """
    return _rms_norm_gated_ok(x, g, weight)


@triton.jit
def _rms_norm_gated_fwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    o_ptr,
    R,
    C: tl.constexpr,
    XS,
    GS,
    OS,
    eps,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """out = (sigmoid(g) * rmsnorm(x)).to(store dtype), fp32 regime, full fusion.

    Serves the GLM-5.3 KDA ``o_norm`` gate: ``x`` is upcast in-register, the
    fp32 rms-norm row reduction runs in-kernel, and the gated result rounds once
    at the store -- the canonical pure-torch chain in one kernel with no fp32
    intermediate round-trips. Norm axes fitting one tile take the single-pass
    branch (production); wider axes loop over column tiles with a sequential
    cross-tile reduction (deterministic, near-bitwise vs the canonical chain).
    """
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    r_off = tl.arange(0, BR)
    cols = tl.arange(0, BC)
    cmask = cols < C
    n_tiles = (C + BC - 1) // BC
    w = tl.load(w_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
    if n_tiles == 1:
        for t in range(pid, tl.cdiv(R, BR), nprogs):
            rows = t * BR + r_off
            rmask = rows < R
            m2 = rmask[:, None] & cmask[None, :]
            r64 = rows[:, None].to(tl.int64)
            x = tl.load(x_ptr + r64 * XS + cols[None, :], mask=m2, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + r64 * GS + cols[None, :], mask=m2, other=0.0).to(tl.float32)
            ssq = tl.sum(x * x, axis=1) / C
            rstd = tl.rsqrt(ssq + eps)
            y = x * rstd[:, None] * w[None, :]
            s = tl.sigmoid(g)
            # unfoldable identity barrier: the backend reassociates fp expressions
            # whose operands are produced in-register, regrouping the chain and
            # shifting rounding by 1 ulp; a select on the runtime row mask cannot
            # be folded through, so the product keeps the canonical grouping bit
            # for bit
            sb = tl.where(m2, s, 0.0)
            tl.store(o_ptr + r64 * OS + cols[None, :], (sb * y).to(o_ptr.dtype.element_ty), mask=m2)
    else:
        for t in range(pid, tl.cdiv(R, BR), nprogs):
            rows = t * BR + r_off
            rmask = rows < R
            r64 = rows[:, None].to(tl.int64)
            ssq_acc = tl.zeros([BR], dtype=tl.float32)
            for ct in range(n_tiles):
                cols_t = ct * BC + cols
                m2 = rmask[:, None] & (cols_t < C)
                x = tl.load(x_ptr + r64 * XS + cols_t[None, :], mask=m2, other=0.0).to(tl.float32)
                ssq_acc += tl.sum(x * x, axis=1)
            rstd = tl.rsqrt(ssq_acc / C + eps)
            for ct in range(n_tiles):
                cols_t = ct * BC + cols
                m2 = rmask[:, None] & (cols_t < C)
                r64 = rows[:, None].to(tl.int64)
                x = tl.load(x_ptr + r64 * XS + cols_t[None, :], mask=m2, other=0.0).to(tl.float32)
                g = tl.load(g_ptr + r64 * GS + cols_t[None, :], mask=m2, other=0.0).to(tl.float32)
                w_t = tl.load(w_ptr + cols_t, mask=cols_t < C, other=0.0).to(tl.float32)
                y = x * rstd[:, None] * w_t[None, :]
                s = tl.sigmoid(g)
                sb = tl.where(m2, s, 0.0)
                tl.store(o_ptr + r64 * OS + cols_t[None, :], (sb * y).to(o_ptr.dtype.element_ty), mask=m2)


@triton.jit
def _rms_norm_gated_bwd_kernel(
    x_ptr,
    g_ptr,
    w_ptr,
    dout_ptr,
    dx_ptr,
    dg_ptr,
    dgamma_ptr,
    R,
    C: tl.constexpr,
    XS,
    GS,
    DXS,
    DGS,
    eps,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    """Backward of the fully fused fp32-regime gated rms-norm, one kernel.

    Recomputes the norm reduction (deterministic, same code path as forward)
    and chains both backward parts: the gate backward mirrors the canonical
    backward's association ``((dout*y)*s)*(1-s)``, and the norm backward applies
    the x-form ``dx = (dy*w - x*rstd^2*mean(dy*w*x)) * rstd`` (``y`` carries
    gamma, so reducing over ``dy*w*y`` would double-count gamma). Single-tile
    widths take the production branch; wider axes loop over column tiles with a
    sequential cross-tile reduction. ``dgamma`` accumulates fp32 per-program
    partials through atomics; its accumulation order is nondeterministic at
    fp32 ulp level.
    """
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    r_off = tl.arange(0, BR)
    cols = tl.arange(0, BC)
    cmask = cols < C
    n_tiles = (C + BC - 1) // BC
    w = tl.load(w_ptr + cols, mask=cmask, other=0.0).to(tl.float32)
    dacc = tl.zeros([BC], dtype=tl.float32)
    if n_tiles == 1:
        for t in range(pid, tl.cdiv(R, BR), nprogs):
            rows = t * BR + r_off
            rmask = rows < R
            m2 = rmask[:, None] & cmask[None, :]
            r64 = rows[:, None].to(tl.int64)
            x = tl.load(x_ptr + r64 * XS + cols[None, :], mask=m2, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + r64 * GS + cols[None, :], mask=m2, other=0.0).to(tl.float32)
            dout = tl.load(dout_ptr + r64 * C + cols[None, :], mask=m2, other=0.0).to(tl.float32)
            ssq = tl.sum(x * x, axis=1) / C
            rstd = tl.rsqrt(ssq + eps)
            t = x * rstd[:, None]
            y = t * w[None, :]
            s = tl.sigmoid(g)
            # unfoldable identity barriers + 2-factor product splits: every
            # multiply takes at least one select or a loaded operand, so the
            # written grouping (the canonical backward's) survives reassociation
            sb = tl.where(m2, s, 0.0)
            rb = tl.where(rmask, rstd, 0.0)
            dy = dout * sb
            ds = dout * y
            dg1 = tl.where(m2, ds * sb, 0.0)
            ob = tl.where(m2, 1.0 - sb, 0.0)
            dg = dg1 * ob
            # norm backward, x-form (y carries gamma, so the reduction term must
            # reduce over dy*w*x, not dy*w*y)
            gyw = dy * w[None, :]
            mx = gyw * x
            m = tl.sum(mx, axis=1) / C
            rrb = rb * rb
            mr = rrb[:, None] * (m[:, None])
            dx = (gyw - x * mr) * rb[:, None]
            tl.store(dx_ptr + r64 * DXS + cols[None, :], dx.to(dx_ptr.dtype.element_ty), mask=m2)
            tl.store(dg_ptr + r64 * DGS + cols[None, :], dg.to(dg_ptr.dtype.element_ty), mask=m2)
            dacc += tl.sum(dy * t, axis=0)
        tl.atomic_add(dgamma_ptr + cols, dacc, mask=cmask)
    else:
        for t in range(pid, tl.cdiv(R, BR), nprogs):
            rows = t * BR + r_off
            rmask = rows < R
            r64 = rows[:, None].to(tl.int64)
            ssq_acc = tl.zeros([BR], dtype=tl.float32)
            for ct in range(n_tiles):
                cols_t = ct * BC + cols
                m2 = rmask[:, None] & (cols_t < C)
                x = tl.load(x_ptr + r64 * XS + cols_t[None, :], mask=m2, other=0.0).to(tl.float32)
                ssq_acc += tl.sum(x * x, axis=1)
            rstd = tl.rsqrt(ssq_acc / C + eps)
            rb = tl.where(rmask, rstd, 0.0)
            m_acc = tl.zeros([BR], dtype=tl.float32)
            for ct in range(n_tiles):
                cols_t = ct * BC + cols
                m2 = rmask[:, None] & (cols_t < C)
                x = tl.load(x_ptr + r64 * XS + cols_t[None, :], mask=m2, other=0.0).to(tl.float32)
                g = tl.load(g_ptr + r64 * GS + cols_t[None, :], mask=m2, other=0.0).to(tl.float32)
                dout = tl.load(dout_ptr + r64 * C + cols_t[None, :], mask=m2, other=0.0).to(tl.float32)
                w_t = tl.load(w_ptr + cols_t, mask=cols_t < C, other=0.0).to(tl.float32)
                sb = tl.where(m2, tl.sigmoid(g), 0.0)
                dy = dout * sb
                gyw = dy * w_t[None, :]
                m_acc += tl.sum(gyw * x, axis=1)
            m = m_acc / C
            rrb = rb * rb
            mr = rrb[:, None] * (m[:, None])
            for ct in range(n_tiles):
                cols_t = ct * BC + cols
                m2 = rmask[:, None] & (cols_t < C)
                r64 = rows[:, None].to(tl.int64)
                x = tl.load(x_ptr + r64 * XS + cols_t[None, :], mask=m2, other=0.0).to(tl.float32)
                g = tl.load(g_ptr + r64 * GS + cols_t[None, :], mask=m2, other=0.0).to(tl.float32)
                dout = tl.load(dout_ptr + r64 * C + cols_t[None, :], mask=m2, other=0.0).to(tl.float32)
                w_t = tl.load(w_ptr + cols_t, mask=cols_t < C, other=0.0).to(tl.float32)
                rstd_t = rstd[:, None]
                y = x * rstd_t * w_t[None, :]
                s = tl.sigmoid(g)
                sb = tl.where(m2, s, 0.0)
                dy = dout * sb
                ds = dout * y
                dg1 = tl.where(m2, ds * sb, 0.0)
                ob = tl.where(m2, 1.0 - sb, 0.0)
                dg = dg1 * ob
                gyw = dy * w_t[None, :]
                dx = (gyw - x * mr) * rb[:, None]
                tl.store(dx_ptr + r64 * DXS + cols_t[None, :], dx.to(dx_ptr.dtype.element_ty), mask=m2)
                tl.store(dg_ptr + r64 * DGS + cols_t[None, :], dg.to(dg_ptr.dtype.element_ty), mask=m2)
                dacc_t = tl.sum(dy * (x * rstd_t), axis=0)
                tl.atomic_add(dgamma_ptr + cols_t, dacc_t, mask=cols_t < C)


def _rms_norm_gated_ok(x: torch.Tensor, g: torch.Tensor, weight: torch.Tensor) -> bool:
    """Gate for the fully fused gated rms-norm: NPU, floating model dtypes, sane shapes.

    Any norm-axis width is served (column tiles loop over the row; narrower
    axes are masked inside the tile). Contiguity is normalized by
    :func:`fused_rms_norm_gated`, not gated here, and the fp32 weight clause
    guards the direct face contract only (the npu backend entry upcasts the
    weight to fp32 before gating). Mixed x/g dtypes are not served (they
    shift the fp32-store rounding): like the other rejections here, they
    route to the canonical pure-torch face.

    Args:
        x (torch.Tensor): Input ``[..., C]`` (bf16, fp16 or fp32).
        g (torch.Tensor): Gate, same shape and dtype as ``x``.
        weight (torch.Tensor): Norm scale ``[C]`` (fp32, 1-D).

    Returns:
        bool: Whether :class:`_RmsNormGatedFn` can serve the triple.
    """
    if not (
        _NPU_AVAILABLE
        and _DEVICE == "npu"
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and g.dtype == x.dtype
        and weight.dtype == torch.float32
        and weight.dim() == 1
        and x.dim() >= 1
        and x.numel() > 0
        and x.shape == g.shape
    ):
        return False
    return x.shape[-1] == weight.shape[-1]


class _RmsNormGatedFn(torch.autograd.Function):
    """Fully fused fp32-regime gated rms-norm ``sigmoid(g) * rmsnorm(x)``.

    One triton kernel per direction replaces the canonical pure-torch chain and
    its backward: the fp32 norm reduction runs in-kernel on in-register bf16
    upcasts with no fp32 intermediate round-trips. Bitwise-equal on NPU to
    :func:`torch_rms_norm_gated`; ``dgamma`` accumulates through fp32 atomics.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, g: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:  # noqa: ANN001
        c = x.shape[-1]
        rows = x.numel() // c
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        bc = _fused_tile_bc(c)
        _rms_norm_gated_fwd_kernel[(_GATED_ACT_MAX_PROGS,)](
            x, g, weight, out, rows, c, c, c, c, eps, BR=_fused_tile_br(bc), BC=bc, num_warps=8
        )
        ctx.save_for_backward(x, g, weight)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(  # noqa: ANN001
        ctx, grad_out: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None]:
        x, g, weight = ctx.saved_tensors
        c = x.shape[-1]
        rows = x.numel() // c
        dx = torch.empty_like(x)
        dg = torch.empty_like(g)
        dgamma = torch.zeros_like(weight)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            bc = _fused_tile_bc(c)
            _rms_norm_gated_bwd_kernel[(_GATED_ACT_MAX_PROGS,)](
                x,
                g,
                weight,
                grad_out.contiguous(),
                dx,
                dg,
                dgamma,
                rows,
                c,
                c,
                c,
                c,
                c,
                ctx.eps,
                BR=_fused_tile_br(bc),
                BC=bc,
                num_warps=8,
            )
        return (
            dx if ctx.needs_input_grad[0] else None,
            dg if ctx.needs_input_grad[1] else None,
            dgamma if ctx.needs_input_grad[2] else None,
            None,
        )


def fused_rms_norm_gated(x: torch.Tensor, g: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """NPU fully fused fp32-regime ``sigmoid(g) * rmsnorm(x)`` for the KDA ``o_norm`` gate.

    Bitwise-equal on NPU to :func:`xtuner.v1.ops.kda.npu_backend.torch_rms_norm_gated`
    for pow2 norm-axis widths up to 512 lanes; near-bitwise for every other
    width (the multi-tile reduction is deterministic, but its order is not
    matched to torch's), with no fp32 intermediate round-trips (one triton
    kernel per direction). Non-contiguous inputs are normalized by copy.
    Structurally broken inputs (shape/dtype mismatches) raise -- the caller
    (:func:`xtuner.v1.ops.kda.npu_backend.rms_norm_gated`) routes them to the
    canonical pure-torch face instead.

    Args:
        x (torch.Tensor): Input ``[..., C]`` (bf16, fp16 or fp32).
        g (torch.Tensor): Gate, same shape as ``x`` (bf16, fp16 or fp32).
        weight (torch.Tensor): Norm scale ``[C]`` (fp32).
        eps (float): Variance epsilon.

    Returns:
        torch.Tensor: Gated normed output in ``x``'s dtype, same shape.
    """
    if not _rms_norm_gated_ok(x, g, weight):
        raise ValueError("fused_rms_norm_gated: unsupported input; route via rms_norm_gated")
    if not x.is_contiguous():
        x = x.contiguous()
    if not g.is_contiguous():
        g = g.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    return _RmsNormGatedFn.apply(x, g, weight, eps)


def _fused_layout_ok(fused_x: torch.Tensor, split_dim: int) -> bool:
    """Gate for the fused ``[..., 2C]`` clamped-SwiGLU kernel path.

    Any activation-axis width is served (partial tiles are masked inside the
    kernel); contiguity is normalized by the caller, not gated here.

    Args:
        fused_x (torch.Tensor): Concatenated ``[..., gate; up]`` tensor, the
            routed-expert gate_up projection output.
        split_dim (int): The dimension the gate/up halves live along.

    Returns:
        bool: Whether :class:`_ClampedSwigluFusedFn` can serve this tensor.
    """
    return (
        _NPU_AVAILABLE
        and _DEVICE == "npu"
        and split_dim in (-1, fused_x.dim() - 1)
        and fused_x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and fused_x.dim() >= 1
        and fused_x.shape[-1] % 2 == 0
        and fused_x.shape[-1] > 0
        and fused_x.numel() > 0
    )


class _ClampedSwigluFusedFn(torch.autograd.Function):
    """Fused ``silu(clamp_max(gate, L)) * clamp(up, ±L)`` for ``[..., 2C]`` layout.

    The two chunk views are read in-place via strides (no unpack copy), and
    backward writes both halves of ``dx`` in a single kernel. Strict fp32
    regime, bit for bit the canonical pure-torch face
    (:class:`_TorchClampedSwigluFaceFn`); the clamp masks test the pre-clamp
    values with the boundary included (aten clamp-backward semantics).

    Backward consumes ``grad_out`` as given and stores ``dx`` in the input
    dtype; an fp32 ``grad_out`` into a 16-bit graph would be silently narrowed.
    """

    @staticmethod
    def forward(ctx, fused_x: torch.Tensor, split_dim: int, limit: float) -> torch.Tensor:  # noqa: ANN001
        two_c = fused_x.shape[-1]
        c = two_c // 2
        rows = fused_x.numel() // two_c
        out = torch.empty(fused_x.shape[:-1] + (c,), dtype=fused_x.dtype, device=fused_x.device)
        bc = _fused_tile_bc(c)
        _clamped_silu_mul_fwd_kernel[(_GATED_ACT_MAX_PROGS,)](
            fused_x,
            fused_x,
            out,
            rows,
            c,
            two_c,
            two_c,
            c,
            limit,
            BR=_fused_tile_br(bc),
            BC=bc,
            num_warps=_fused_num_warps(fused_x.dtype),
        )
        ctx.save_for_backward(fused_x)
        ctx.limit = limit
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, None, None]:  # noqa: ANN001
        (fused_x,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        two_c = fused_x.shape[-1]
        c = two_c // 2
        rows = fused_x.numel() // two_c
        dx = torch.empty_like(fused_x)
        bc = _fused_tile_bc(c)
        br = _fused_tile_br(bc)
        _clamped_silu_mul_bwd_kernel[(_GATED_ACT_MAX_PROGS,)](
            fused_x,
            fused_x,
            grad_out.contiguous(),
            dx,
            dx,
            rows,
            c,
            two_c,
            two_c,
            c,
            two_c,
            two_c,
            c,
            ctx.limit,
            BR=br,
            BC=bc,
            num_warps=_fused_num_warps(fused_x.dtype),
        )
        return dx, None, None


def npu_clamped_swiglu_bitexact(fused_x: torch.Tensor, split_dim: int = -1, limit: float = 10.0) -> torch.Tensor:
    """Fused (one kernel per direction) clamped SwiGLU over ``[..., 2C]`` input.

    Drop-in for :func:`native_clamped_swiglu` on NPU -- the routed experts'
    gate_up activation. Replaces the eager chunk + clamp + silu + mul chain
    (Clamp_Slice / ClipByValueV2 / Silu / Mul launches per call) with one
    triton kernel per direction in the strict fp32 regime, bit for bit the
    canonical pure-torch face (:class:`_TorchClampedSwigluFaceFn`); anything
    failing the fused gate (:func:`_fused_layout_ok`) routes to that face.

    Args:
        fused_x (torch.Tensor): Concatenated ``[..., gate; up]`` tensor.
        split_dim (int): Dimension holding the gate/up halves; only the last
            dimension is fused, others take the face path.
        limit (float): ``clip_limit`` clamp bound.

    Returns:
        torch.Tensor: ``silu(clamp_max(gate, limit)) * clamp(up, -limit, limit)``
        of shape ``fused_x.shape[:-1] + (fused_x.shape[-1] // 2,)``.
    """
    if _GATED_ACT_FORCE_EAGER:
        return native_clamped_swiglu(fused_x, split_dim=split_dim, limit=limit)
    if _fused_layout_ok(fused_x, split_dim):
        xc = fused_x.contiguous()
        if _FUSED_CLAMPED_ACT:
            return _ClampedSwigluFusedFn.apply(xc, split_dim, limit)
        return _TorchClampedSwigluFaceFn.apply(xc, split_dim, limit)
    return _TorchClampedSwigluFaceFn.apply(fused_x, split_dim, limit)


def native_swiglu(fused_x: torch.Tensor, split_dim=-1) -> torch.Tensor:
    x1, x2 = torch.chunk(fused_x, 2, dim=split_dim)
    return F.silu(x1) * x2


def npu_swiglu(fused_x: torch.Tensor, split_dim: int = -1) -> torch.Tensor:
    import torch_npu

    return torch_npu.npu_swiglu(fused_x, dim=split_dim)


def native_clipped_swiglu(fused_x: torch.Tensor, split_dim=-1, alpha=1.702, limit=7) -> torch.Tensor:
    gate, up = torch.chunk(fused_x, 2, dim=split_dim)
    gate = gate.clamp(min=None, max=limit)
    up = up.clamp(min=-limit, max=limit)
    glu = gate * torch.sigmoid(gate * alpha)
    gated_output = (up + 1) * glu
    return gated_output


def native_clamped_swiglu(fused_x: torch.Tensor, split_dim=-1, limit=10.0) -> torch.Tensor:
    """GLM-5.3-Flash's clamped SwiGLU: ``silu(clamp_max(gate, limit)) *
    clamp(up, -limit, limit)``.

    Distinct from :func:`native_clipped_swiglu` (GPT-OSS's ``(up+1) * gate * sigmoid(alpha*gate)``)
    -- same activation family, different formula, so this is a separate function rather than a
    parameterization of the existing one.
    """
    gate, up = torch.chunk(fused_x, 2, dim=split_dim)
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


def get_gated_act_fn(hidden_act: str, swiglu_limit: float | None = None) -> Callable[..., torch.Tensor]:
    """Build the gated activation for MLPs that keep gate/up in **separate**
    projections.

    The fused-``gate_up`` counterpart is :class:`~xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEActFnConfig`
    (routed experts); this is its unfused twin, used by ``DenseMLP`` / ``MoEMLP``. Resolving the
    variant once here keeps the formula -- and the branch -- out of every MLP's forward.

    Args:
        hidden_act (str): Elementwise activation applied to the gate, as named in
            ``transformers.activations.ACT2CLS``.
        swiglu_limit (float | None): ``None`` gives the plain ``act_fn(gate) * up`` every model
            uses. A float selects GLM-5.3-Flash's clamped SwiGLU,
            ``act_fn(clamp_max(gate, limit)) * clamp(up, -limit, limit)``.

    Returns:
        Callable[..., torch.Tensor]: ``(gate, up) -> activated``.
    """
    act_fn = get_act_fn(hidden_act)
    if swiglu_limit is None:
        return lambda gate, up: act_fn(gate) * up
    if hidden_act == "silu" and _NPU_AVAILABLE and not _GATED_ACT_FORCE_EAGER:
        # One fused triton kernel instead of the 4-op aclnn chain (Clamp x2 +
        # Silu + Mul); any width and 16/32-bit dtype are served, and a pair the
        # fused gate cannot accept (mixed dtypes, mismatched shapes, empty)
        # routes to the canonical torch face.
        return _fused_gated_clamped_silu(swiglu_limit, act_fn)
    return lambda gate, up: act_fn(gate.clamp(max=swiglu_limit)) * up.clamp(min=-swiglu_limit, max=swiglu_limit)


def native_gelu(x: torch.Tensor, approximate: str | None = None) -> torch.Tensor:
    if approximate is not None:
        return F.gelu(x, approximate=approximate)
    return F.gelu(x)


def npu_gelu(x: torch.Tensor, approximate: str | None = None) -> torch.Tensor:
    import torch_npu

    if approximate is not None:
        return torch_npu.npu_gelu(x, approximate=approximate)
    return torch_npu.npu_gelu(x)


def npu_clipped_swiglu(fused_x: torch.Tensor, split_dim=-1, alpha=1.702, limit=7) -> torch.Tensor:
    raise NotImplementedError


def native_silu(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)


def npu_silu(x: torch.Tensor) -> torch.Tensor:
    """Silu via the NPU op, falling back to :func:`native_silu` off-device.

    The ``act_fn_type_map_npu["silu"]`` entry, shaped like its ``npu_*`` siblings (swiglu,
    gelu). ``torch_npu.npu_silu`` lowers to the same aclnn Silu kernel ``F.silu`` dispatches
    to on NPU tensors -- forward and backward are bitwise-equal on bf16/fp16/fp32 (asserted
    in tests/model/test_glm53_npu_silu.py) -- so the entry is behaviour-preserving and only
    gives the map a uniform ``npu_*`` surface with a single place for a future
    specialization.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: ``silu(x)``.
    """
    try:
        import torch_npu  # noqa: F401
    except ImportError:  # pragma: no cover - CPU-only environments
        return native_silu(x)
    if x.device.type != "npu":
        return native_silu(x)
    return torch_npu.npu_silu(x)


act_fn_type_map_cuda = {
    "swiglu": native_swiglu,
    "clipped_swiglu": native_clipped_swiglu,
    "clamped_swiglu": native_clamped_swiglu,
    "gelu": native_gelu,
    "gelu_pytorch_tanh": partial(native_gelu, approximate="tanh"),
    "silu": native_silu,
}
act_fn_type_map_npu = {
    "swiglu": npu_swiglu,
    "clipped_swiglu": npu_clipped_swiglu,
    "clamped_swiglu": npu_clamped_swiglu_bitexact,
    "gelu": npu_gelu,
    "gelu_pytorch_tanh": partial(npu_gelu, approximate="tanh"),
    "silu": npu_silu,
}


def get_act_fn(act_type):
    from xtuner.v1.utils.device import get_device

    device = get_device()
    if device == "npu":
        return act_fn_type_map_npu[act_type]
    else:
        return act_fn_type_map_cuda[act_type]
