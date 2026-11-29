# Copyright (c) OpenMMLab. All rights reserved.
"""NPU DSA top-k indexer backend for GLM-5.2.

:func:`npu_dsa_topk_indices` runs the fused per-token kernel and packs each
row into the span-dense packed layout (see :func:`kpool_npu.pack_visible_tail_into`):
slots ``[0, v)`` hold the row's distinct valid tokens and slots ``[v, K)`` hold
-1, where ``v = min(span_len, K)`` equals the row's causal read span. This is
the same -1 topology the GLM-5.3 kpool producer emits, so the ``torch_npu``
sparse-MLA consumer sees a single layout for both models. (The raw kernel
output pads -1 at arbitrary in-span slots; the pack relocates them beyond the
read span. The legacy rewrite-to-self consumer was removed with the
packed-layout owner decision, xtuner#153/#176.)

Fused kernel paths:
  - Single sequence, SP=1 (no packing): BSND layout, kernel handles causal
    internally. Weights get the same ``Di**-0.5`` pre-scaling as the TND paths.
  - Packed multi-sequence (SP=1): TND layout + global cu_seq_lens, V1 kernel.
  - Packed multi-sequence (SP>1): TND layout + prefix-extended KV slice, V2
    kernel. KV slice extends before shard_start to include the full segment
    prefix, enabling the indexer to select top-k from the complete segment KV
    (not just the local shard). cu_seq_q and cu_seq_kv have the same segment
    count but different per-segment lengths (V2 supports this natively).
    SP>1 shards always route here -- even a single global segment -- because
    the BSND path assumes identical query/KV lengths. Verified under SP=2
    (property test + full training loop).

Reference:
  - MindSpeed: mindspeed/core/transformer/experimental_attention_variant/
    dsa_kvallgather_context_parallel.py — get_cu_seqlens_qkv_before_attn
  - CANN 9.1.0: cann_ops_transformer.ops.lightning_indexer (LightningIndexerV2)
"""

import weakref
from collections.abc import Callable

import torch

from xtuner.v1.data_proto import SequenceContext


def npu_dsa_topk_indices(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    seq_ctx: SequenceContext,
    *,
    index_head_dim: int,
    index_topk: int,
    query_chunk_size: int | None = None,
) -> torch.Tensor:
    """NPU fused DSA top-k index computation (GLM-5.2 per-token producer).

    Runs the fused kernel and returns span-dense packed rows (see the module
    docstring for the layout and the kernel paths).

    Contract (see DSATopKIndicesProtocol): implementations own the full Indexer
    score scaling, including ``Ni**-0.5``; the caller passes the raw float32
    ``weights_proj`` output. The TND/BSND paths additionally apply the
    ``Di**-0.5`` factor their fused kernels expect.

    Args:
        q: Indexer query ``[1, S, Ni, Di]``.
        k: Indexer key ``[1, S_g, Di]`` (SP-gathered).
        weights: Per-token weights ``[1, S, Ni]``.
        seq_ctx: Sequence context for packed causal masking.
        index_head_dim: Indexer head dimension (128 for GLM-5.2).
        index_topk: Number of top-k tokens to select (2048 for GLM-5.2).
        query_chunk_size: Protocol parameter for chunked TileLang selection;
            ignored here — the fused NPU kernel scores all queries in one
            launch, and non-``None`` values are rejected upstream by
            ``_validate_query_chunk_size``.

    Returns:
        ``[S, 1, K]`` int32 tensor in the span-dense packed layout.
    """
    import torch_npu  # noqa: F401 -- lazy: keeps this module importable off NPU

    weights = weights * (q.shape[2] ** -0.5)
    query_len = q.shape[1]
    kv_len = k.shape[1]
    topk = min(index_topk, kv_len)

    cu_seq_lens = seq_ctx.cu_seq_lens_q
    # Route on BOTH segment count and SP sharding: under SP>1 even a single
    # global segment is sharded across ranks, so the local query/KV lengths
    # diverge and the BSND single-sequence path (which assumes query i attends
    # KV i over identical lengths) would be wrong -- such shards must take the
    # TND path (V2 prefix-extended KV slice).
    sp_mesh = getattr(seq_ctx, "sequence_parallel_mesh", None)
    if sp_mesh is None:
        sp_size = 1
    else:
        # XTuner's SP mesh is ("dp", "sp") -- the SP dim is the last one;
        # DeviceMesh.size() requires an explicit dim when ndim > 1.
        sp_size = sp_mesh.size(sp_mesh.ndim - 1)
    if sp_size > 1 or cu_seq_lens.numel() - 1 > 1:
        topk_indices = _indexer_tnd_packed(
            q,
            k,
            weights,
            seq_ctx,
            cu_seq_lens,
            query_len,
            kv_len,
            topk,
            index_head_dim,
        )
    else:
        topk_indices = _indexer_bsnd_single(q, k, weights, seq_ctx, query_len, kv_len, topk)
    # Both paths return int32 [S, 1, K]: indices are bounded by the global
    # kv_len (< 2**31), every consumer (ring remap, _global_to_local_indices,
    # npu_sparse_flash_attention[_grad]) is dtype-following, and the kernel
    # takes int32.
    return _pack_rows_span_dense(topk_indices)


# ---------------------------------------------------------------------------
# Shared SP-mode / KV-slice cache (also consumed by npu_sparse_mla)
# ---------------------------------------------------------------------------

# (cu_seq_q_local, cu_seq_k_local, kv_start, kv_end) as produced by the
# prefix-extended KV-slice helpers in the sparse-MLA and indexer backends.
SpSliceMeta = tuple[torch.Tensor, torch.Tensor, int, int]

# Entries are keyed by (shard_start, seq_len) and additionally bake in the
# first caller's device. A context lives on exactly one device per process,
# so the device is not part of the key.
_SP_SLICE_CACHE: weakref.WeakKeyDictionary[
    SequenceContext, dict[tuple[int, int], tuple[bool, torch.Tensor, SpSliceMeta | None]]
] = weakref.WeakKeyDictionary()


def get_sp_mode_and_slice(
    seq_ctx: SequenceContext,
    shard_start: int,
    seq_len: int,
    device: torch.device,
    compute_slice: Callable[[torch.Tensor, int, int, torch.device], SpSliceMeta],
) -> tuple[bool, torch.Tensor, SpSliceMeta | None]:
    """Per-``SequenceContext`` cache of the SP-mode flag and KV-slice metadata.

    Replaces the per-layer ``.item()`` SP-mode probe and the prefix-extended
    KV-slice recomputation (``.tolist()`` host sync, Python segment loop and
    per-call H2D tensor builds) with one computation per (context, shard,
    length). The cached values are identical to the per-call computation
    because ``cu_seq_lens_q`` and ``_shard_start`` are immutable for the
    lifetime of a context; a new batch builds a new context object, and the
    weak-reference cache drops entries with it.

    Read-only contract: the returned tensors are shared with every later
    consumer of the same context (all layers, both autograd saves and the
    backend kernels), so they must never be modified in place, and
    ``seq_ctx.cu_seq_lens_q`` must be treated as immutable for the lifetime
    of the context. The backends additionally pass them to kernels as
    read-only metadata inputs (``actual_seq_lengths_query``/``key`` and the
    cu-seqlens arguments); a kernel that mutates its metadata arguments in
    place would corrupt the shared entry for every later layer.

    Args:
        seq_ctx (SequenceContext): Sequence context of the current forward.
        shard_start (int): Global start position of this rank's SP shard.
        seq_len (int): Local query length of this shard.
        device (torch.device): Device for the cumulative-length tensors.
        compute_slice (Callable[[torch.Tensor, int, int, torch.device], SpSliceMeta]):
            The backend-local prefix-extended KV-slice helper, invoked at most
            once per (context, shard, length) with SP>1.

    Returns:
        tuple[bool, torch.Tensor, SpSliceMeta | None]: ``(is_sp1,
        cu_seq_q_global, slice_meta)`` where ``slice_meta`` is ``(cu_seq_q_local,
        cu_seq_k_local, kv_start, kv_end)`` for SP>1 and ``None`` for SP=1.
    """
    key = (shard_start, seq_len)
    per_ctx = _SP_SLICE_CACHE.get(seq_ctx)
    if per_ctx is None:
        per_ctx = {}
        _SP_SLICE_CACHE[seq_ctx] = per_ctx
    entry = per_ctx.get(key)
    if entry is None:
        cu_seq_q_global = seq_ctx.cu_seq_lens_q_on(device).to(torch.int32)
        # Host-side SP=1 probe: the CPU cu map already knows its last cumulative length, so
        # the device readback (.item()) is avoided -- it parked the host behind the queue.
        is_sp1 = shard_start == 0 and seq_len == seq_ctx.cu_seq_lens_q_list[-1]
        slice_meta: SpSliceMeta | None = None
        if not is_sp1:
            slice_meta = compute_slice(cu_seq_q_global, shard_start, shard_start + seq_len, device)
        entry = (is_sp1, cu_seq_q_global, slice_meta)
        per_ctx[key] = entry
    return entry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _compute_prefix_extended_kv_slice(
    cu_seq_q_global: torch.Tensor,
    shard_start: int,
    shard_end: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Compute prefix-extended KV slice range and local cu_seq_lens.

    Implements MindSpeed's ``get_cu_seqlens_qkv_before_attn`` logic:
    for each segment overlapping the shard, Q overlap is clipped to
    ``[max(seg_start, shard_start), min(seg_end, shard_end)]`` while
    KV overlap starts from ``seg_start`` (including prefix tokens before
    shard_start). When a segment starts before shard_start, kv_start
    is extended backward to that segment's start.

    Returns:
        cu_seq_q_local:  Local Q cu_seq_lens ``[0, q1, q1+q2, ...]``.
        cu_seq_k_local:  Local KV cu_seq_lens (same segment count, possibly
                         different per-segment lengths).
        kv_start:        Start of KV slice in global coordinates.
        kv_end:          End of KV slice (= shard_end).
    """
    seg_boundaries = cu_seq_q_global.tolist()
    kv_start = shard_start
    rank_cu_q = [0]
    rank_cu_kv = [0]
    cur_q = 0
    cur_kv = 0

    for i in range(1, len(seg_boundaries)):
        seg_start = seg_boundaries[i - 1]
        seg_end = seg_boundaries[i]
        if seg_end <= shard_start:
            continue
        if seg_start >= shard_end:
            break

        # Q: clipped to shard range
        q_len = min(seg_end, shard_end) - max(seg_start, shard_start)
        if q_len > 0:
            cur_q += q_len
            rank_cu_q.append(cur_q)

        # KV: from segment start to shard_end (includes prefix)
        kv_len = min(seg_end, shard_end) - seg_start
        if kv_len > 0:
            cur_kv += kv_len
            rank_cu_kv.append(cur_kv)

        # Extend kv_start backward when segment starts before shard
        if seg_start < shard_start:
            kv_start = seg_start

    kv_end = shard_end
    cu_q = torch.tensor(rank_cu_q, dtype=torch.int32, device=device)
    cu_kv = torch.tensor(rank_cu_kv, dtype=torch.int32, device=device)
    return cu_q, cu_kv, kv_start, kv_end


def _pack_rows_span_dense(topk_indices: torch.Tensor) -> torch.Tensor:
    """Stable-pack each row: valid indices first in selection order, -1 last.

    Turns the fused kernel's -1-padded rectangle -- pads may sit at arbitrary
    slots inside the causal read span -- into the span-dense packed layout the
    sparse_mode=3 kernels require (see the module docstring): after the pack,
    slots ``[0, v)`` hold the row's distinct valid tokens and slots ``[v, K)``
    hold -1, where ``v = min(span_len, K)``. For short rows (``span_len < K``)
    every span token is a valid kernel candidate, so ``v`` equals the read span
    and the row is dense exactly where the kernel reads. Pure permutation: the
    valid set per row is unchanged, and no duplicate is introduced (the
    kernel's top-k of distinct per-segment candidates maps to distinct globals
    in ``_local_to_global_indices``).

    The pack is ALWAYS required -- never skippable by segment-length metadata:
    the first query of every segment has ``span_len = 1 < K``, so some -1
    padding exists in every pack.

    Args:
        topk_indices (Tensor): ``[S, 1, K]`` int32 rows; -1 marks an unused
            slot, other entries are global KV indices.

    Returns:
        Tensor: same shape/dtype; each row packed so that valid entries keep
        the kernel's selection order and -1 trails.
    """
    # Cumsum+scatter pack (no sort): the k-th valid entry of a row targets slot
    # k-1, so a single scatter restores selection order; invalid entries all
    # target the last slot where their value (-1) is already the wanted output,
    # making the colliding writes deterministic. Bitwise identical to the
    # stable-argsort formulation and ~4.5x faster at 16K-row packs (the sort's
    # int64 order tensor is also avoided).
    valid = topk_indices >= 0
    width = topk_indices.shape[-1]
    dest = valid.cumsum(-1) - 1
    dest = dest.masked_fill(~valid, width - 1)
    return torch.full_like(topk_indices, -1).scatter(-1, dest, topk_indices)


def _local_to_global_indices(
    topk_indices: torch.Tensor,
    cu_seq_q_local: torch.Tensor,
    cu_seq_k_local: torch.Tensor,
    kv_slice_offset: int,
    query_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Convert per-segment local indices to global indices.

    Both V1 and V2 kernels return per-segment local indices (each segment
    starts from 0). This function converts them to global indices via::

        global = local + kv_seg_start + kv_slice_offset

    where ``kv_seg_start`` is the KV segment's start in the local KV slice
    (from ``cu_seq_k_local[:-1]``), and ``kv_slice_offset`` is the global
    offset of the KV slice (``kv_start`` for SP>1, 0 for SP=1).
    """
    kv_seg_starts = cu_seq_k_local[:-1]
    q_positions = torch.arange(query_len, device=device)
    seg_idx = torch.searchsorted(cu_seq_q_local[1:], q_positions, right=True)
    seg_offsets = kv_seg_starts[seg_idx] + kv_slice_offset

    topk_indices = topk_indices.squeeze(1)  # [S, K]
    valid = topk_indices >= 0
    topk_indices = torch.where(valid, topk_indices + seg_offsets[:, None], topk_indices)
    return topk_indices.unsqueeze(1)  # [S, 1, K]


def _apply_packed_causal_mask(
    topk_indices: torch.Tensor,
    seq_ctx: SequenceContext,
    query_len: int,
    kv_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Clamp kernel selections to the query's causal read span, filling -1.

    Defensive pass, currently a no-op: the lightning indexer's ``sparse_mode=3``
    selections are span-strict on the shipped CANN build (0/176 rows carry a
    selection outside ``[seg_start, query position]`` on the property-test
    geometry, measured). It is kept because the strictness is a kernel-version
    property this contract cannot verify at runtime: a future build that
    selects past the span would otherwise leave out-of-range indices inside
    the packed rows, and the SFA backward would read past the span (AICORE
    exception). The clamp makes the pipeline independent of that behavior.

    Sets indices to -1 for KV positions beyond the query's causal range
    (query at global position ``p`` can only attend to ``[seg_start, p+1)``).
    """
    starts, ends = seq_ctx.packed_causal_query_ranges(query_len, device)
    safe = topk_indices.clamp(min=0, max=kv_len - 1)
    # Broadcast range check: valid[q,j] = starts[q] <= safe[q,j] < ends[q].
    # Avoids building a [query_len, kv_len] bool mask and gathering over it.
    valid = (safe >= starts[:, None, None]) & (safe < ends[:, None, None])
    # Arithmetic fill (not masked_fill): valid slot -> topk_indices, invalid -> -1.
    # Keep the fill in the indices' own dtype (int32); index values are
    # bounded by kv_len so the products stay representable.
    fill = valid.to(topk_indices.dtype)
    return topk_indices * fill - (~valid).to(topk_indices.dtype)


# ---------------------------------------------------------------------------
# Single-sequence path (BSND)
# ---------------------------------------------------------------------------


def _indexer_bsnd_single(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    seq_ctx: SequenceContext,
    query_len: int,
    kv_len: int,
    topk: int,
) -> torch.Tensor:
    """Single-sequence, SP=1: BSND layout, sparse_mode=3 handles causal.

    The kernel expects the weights pre-scaled by ``Di**-0.5`` on top of the
    caller's ``Ni**-0.5`` (same contract as the TND paths). Top-k selection is
    invariant to this positive rescaling, but keep both paths consistent so no
    consumer can ever observe the unscaled variant.
    """
    q_bsnd = q.contiguous().to(torch.bfloat16)
    k_bsnd = k.unsqueeze(2).contiguous().to(torch.bfloat16)
    w_bsnd = (weights * (q.shape[-1] ** -0.5)).contiguous().to(torch.bfloat16)

    import torch_npu

    # return_value=False still returns a (indices, empty-values) tuple -- the
    # values tensor is simply not computed/filled.
    topk_indices, _ = torch_npu.npu_lightning_indexer(
        q_bsnd,
        k_bsnd,
        w_bsnd,
        layout_query="BSND",
        layout_key="BSND",
        sparse_count=topk,
        sparse_mode=3,
        return_value=False,
    )
    # Same loose-span behavior as the TND kernel: clamp to the read span.
    topk_indices = topk_indices.squeeze(0).to(torch.int32)  # [S, 1, K]
    return _apply_packed_causal_mask(topk_indices, seq_ctx, query_len, kv_len, q.device)


# ---------------------------------------------------------------------------
# Packed multi-sequence path (TND)
# ---------------------------------------------------------------------------


def _indexer_tnd_packed(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    seq_ctx: SequenceContext,
    cu_seq_lens: torch.Tensor,
    query_len: int,
    kv_len: int,
    topk: int,
    index_head_dim: int,
) -> torch.Tensor:
    """Packed multi-sequence: TND layout + cu_seq_lens.

    SP=1: V1 ``npu_lightning_indexer`` with global KV and global cu_seq_lens.
    SP>1: V2 ``cann_ops_transformer.lightning_indexer`` with prefix-extended
          KV slice and asymmetric cu_seq_q / cu_seq_kv (same segment count,
          different per-segment lengths -- V2 supports this natively).
    """
    device = q.device
    shard_start = getattr(seq_ctx, "_shard_start", 0)

    # BSND → TND: [1, S, N, D] → [S, N, D]
    q_tnd = q.squeeze(0).contiguous().to(torch.bfloat16)  # [S, Ni, Di]
    # V2 requires float32 weights; V1 also accepts float32
    w_tnd = (weights.squeeze(0) * (index_head_dim**-0.5)).contiguous().to(torch.float32)

    is_sp1, cu_seq_q_global, slice_meta = get_sp_mode_and_slice(
        seq_ctx, shard_start, query_len, device, _compute_prefix_extended_kv_slice
    )

    if is_sp1:
        # ── SP=1: V1 kernel with global KV ──
        k_tnd = k.squeeze(0).unsqueeze(1).contiguous().to(torch.bfloat16)
        cu_seq_q_local = cu_seq_q_global
        cu_seq_k_local = seq_ctx.cu_seq_lens_k_on(device).to(torch.int32)
        kv_slice_offset = 0

        import torch_npu

        topk_indices, _ = torch_npu.npu_lightning_indexer(
            q_tnd,
            k_tnd,
            w_tnd,
            actual_seq_lengths_query=cu_seq_q_local,
            actual_seq_lengths_key=cu_seq_k_local,
            layout_query="TND",
            layout_key="TND",
            sparse_count=topk,
            sparse_mode=3,
            return_value=False,
        )
    else:
        # ── SP>1: V2 kernel with prefix-extended KV slice ──
        from cann_ops_transformer.ops import lightning_indexer as _li_v2
        from cann_ops_transformer.ops import lightning_indexer_metadata as _li_v2_meta

        assert slice_meta is not None
        cu_seq_q_local, cu_seq_k_local, kv_start, kv_end = slice_meta

        # Slice KV to [kv_start, kv_end] -- may be wider than [shard_start, shard_end]
        k_tnd = k.squeeze(0)[kv_start:kv_end].unsqueeze(1).contiguous().to(torch.bfloat16)
        kv_slice_offset = kv_start

        meta = _li_v2_meta(
            num_heads_q=q.shape[2],
            num_heads_k=1,
            head_dim=index_head_dim,
            topk=topk,
            cu_seqlens_q=cu_seq_q_local,
            cu_seqlens_k=cu_seq_k_local,
            batch_size=cu_seq_q_local.numel() - 1,
            max_seqlen_q=query_len,
            max_seqlen_k=kv_end - kv_start,
            layout_q="TND",
            layout_k="TND",
            mask_mode=3,
            cmp_ratio=1,
        )
        topk_indices, _ = _li_v2(
            q_tnd,
            k_tnd,
            w_tnd,
            topk,
            cu_seqlens_q=cu_seq_q_local,
            cu_seqlens_k=cu_seq_k_local,
            metadata=meta,
            max_seqlen_q=query_len,
            layout_q="TND",
            layout_k="TND",
            mask_mode=3,
            cmp_ratio=1,
            return_value=0,
        )

    # ── Common: per-segment local → global indices ──
    # Stay in the kernel's native int32: every value is bounded by the
    # global kv_len and the returned cache dtype is int32 anyway.
    topk_indices = topk_indices.to(torch.int32)
    topk_indices = _local_to_global_indices(
        topk_indices,
        cu_seq_q_local,
        cu_seq_k_local,
        kv_slice_offset,
        query_len,
        device,
    )
    # Clamp to the read span (the kernel's sparse_mode=3 does NOT strictly
    # clip per-query spans -- see _apply_packed_causal_mask).
    return _apply_packed_causal_mask(
        topk_indices,
        seq_ctx,
        query_len,
        kv_len,
        device,
    )
