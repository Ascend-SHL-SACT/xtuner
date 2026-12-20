# Copyright (c) OpenMMLab. All rights reserved.
"""Differentiable context-parallel exchanges for DeepSeek-V4.1 sequence parallelism.

The reference CP wrappers exchange the sliding-window halo and restore the flat
compressor input with plain ``all_to_all_single``; on torch 2.10 that op returns an
``AsyncCollectiveTensor`` without autograd support, so gradients stop at the exchange.
The compressor and indexer also receive rank-local slabs of the compressed KV and
index keys while the rank-local metadata addresses the whole packed row. This module
replaces those hops with their autograd counterparts and gathers the shared row-wide
tensors on demand.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed._functional_collectives import (
    all_gather_tensor_autograd,
    all_to_all_single_autograd,
)


def cp_doc_alignment(compress_ratios: Sequence[int], cp_size: int) -> int:
    """The per-document alignment the doc-chunk CP layout requires.

    Args:
        compress_ratios (Sequence[int]): Compression ratio of every layer, 0 for window-only layers.
        cp_size (int): Context-parallel degree.

    Returns:
        int: ``cp_size`` times the least common multiple of the positive compression ratios.
    """
    positive = [int(ratio) for ratio in compress_ratios if ratio > 0]
    ratio_lcm = math.lcm(*positive) if positive else 1
    return cp_size * ratio_lcm


def as_process_group(group: Any) -> Any:
    """Return a process group for a ``ProcessGroup`` or a ``DeviceMesh``.

    Args:
        group (Any): A ``ProcessGroup`` or a ``DeviceMesh``.

    Returns:
        Any: The ``ProcessGroup``.
    """
    if hasattr(group, "get_group"):
        return group.get_group()
    return group


def gather_full_row(tensor: torch.Tensor, group: Any, dim: int = 1) -> torch.Tensor:
    """Gather rank-local plain slabs back into the full packed row, without autograd.

    Args:
        tensor (torch.Tensor): This rank's plain slab of the row.
        group (Any): The context-parallel process group or mesh.
        dim (int): Sequence dimension to concatenate on.

    Returns:
        torch.Tensor: The full row.
    """
    degree = dist_size(group)
    if degree <= 1:
        return tensor
    local = tensor.contiguous()
    parts = [torch.empty_like(local) for _ in range(degree)]
    dist.all_gather(parts, local, group=as_process_group(group))
    return torch.cat(parts, dim=dim)


def remap_loss_ctx(
    loss_ctx: Any,
    *,
    group: Any,
    permutation: torch.Tensor,
    chunk: slice,
    local_width: int,
) -> Any:
    """Move every loss context from the plain chunk order to this rank's doc-chunk order.

    The trainer builds each loss context on the plain packed row and splits it into plain
    chunks. The attention stack runs on the doc-chunk shard, so the labels and weights of
    every sequence-indexed tensor in ``loss_kwargs`` are restored to the full row, permuted
    by the doc-chunk permutation and sliced to this rank's chunk.

    Args:
        loss_ctx (Any): The loss context dict (or list of them) of one micro-batch.
        group (Any): The context-parallel process group.
        permutation (torch.Tensor): The doc-chunk permutation, ``[full_len]`` or ``[1, full_len]``.
        chunk (slice): This rank's slice of the permuted row.
        local_width (int): Width of this rank's plain slab.

    Returns:
        Any: The remapped loss context, with the same keys.
    """
    if loss_ctx is None:
        return None
    flat_permutation = permutation.reshape(-1)
    if isinstance(loss_ctx, dict):
        return {
            key: _remap_loss_context(value, group, flat_permutation, chunk, local_width)
            for key, value in loss_ctx.items()
        }
    if isinstance(loss_ctx, list):
        return [_remap_loss_context(value, group, flat_permutation, chunk, local_width) for value in loss_ctx]
    return _remap_loss_context(loss_ctx, group, flat_permutation, chunk, local_width)


def restore_flat_local(x: torch.Tensor, plan: Any, group: Any) -> torch.Tensor:
    """Restore this rank's contiguous slab of the plain row from its doc-chunk window.

    Args:
        x (torch.Tensor): This rank's window in doc-chunk order, ``[1, width, ...]``.
        plan (Any): The ``FlattenMetadata`` exchange plan of the forward.
        group (Any): The context-parallel process group.

    Returns:
        torch.Tensor: The rank's plain slab, same shape as ``x``.
    """
    if plan is None:
        return x
    if group is None:
        raise RuntimeError("restoring a flat CP input requires a CP process group")
    tokens = x.squeeze(0)
    if plan.send_index is not None:
        tokens = tokens.index_select(0, plan.send_index)
    received = all_to_all_single_autograd(
        tokens.contiguous(),
        output_split_sizes=plan.recv_counts.tolist(),
        input_split_sizes=plan.send_counts.tolist(),
        group=group,
    )
    return received.index_select(0, plan.recv_index).unsqueeze(0)


def gather_row_autograd(
    x: torch.Tensor | None,
    full_len: int,
    group: Any,
) -> torch.Tensor | None:
    """Gather a rank-local compressed slab to the whole packed row.

    Args:
        x (torch.Tensor | None): The local slab ``[1, N_local, D]``, or ``None``.
        full_len (int): The whole-row compressed length the CP metadata addresses.
        group (Any): The context-parallel process group.

    Returns:
        torch.Tensor | None: ``x`` when it already spans the row, the gathered row otherwise.
    """
    if x is None:
        return x
    if full_len <= 0:
        raise RuntimeError("gathering a CP shared row requires its whole-row length")
    if x.size(1) == full_len:
        return x
    degree = dist_size(group)
    if degree <= 1:
        return x
    if x.size(1) * degree != full_len:
        raise ValueError(
            f"local slab length {x.size(1)} times CP degree {degree} does not match the whole-row length {full_len}"
        )
    return all_gather_tensor_autograd(x.contiguous(), gather_dim=1, group=group)


def shared_row_full_len(attention_metadata: Any, x: torch.Tensor) -> int:
    """The whole-row length of the compressed/index key stream for this geometry.

    Args:
        attention_metadata (Any): The rank-local attention metadata of this layer; its
            exchange plan carries this rank's plain slab width on CPU.
        x (torch.Tensor): The local key-stream slab, used when there is no CP metadata.

    Returns:
        int: Number of entries in the whole-row compressed or index key stream.
    """
    ratio = int(getattr(attention_metadata, "ratio", 1))
    if ratio <= 0:
        return int(x.size(1))
    xchg = getattr(attention_metadata, "xchg", None)
    if xchg is None or xchg.cmp is None:
        return int(x.size(1))
    counts = xchg.cmp.recv_counts
    if not torch.is_tensor(counts) or counts.numel() == 0:
        return int(x.size(1))
    # FlattenMetadata builds its counts on CPU, so this stays a host-side scalar.
    local_plain = int(counts.sum().item())
    return local_plain * int(counts.numel()) // ratio


def dist_size(group: Any) -> int:
    """Return the size of a process group or device mesh.

    Args:
        group (Any): A ``ProcessGroup``, a ``DeviceMesh``, or ``None``.

    Returns:
        int: Number of ranks in the group (1 for ``None``).
    """
    if group is None:
        return 1
    if hasattr(group, "get_group"):
        group = group.get_group()
    size = getattr(group, "size", None)
    if callable(size):
        return int(size())
    return int(dist.get_world_size(group))


def install_cp_autograd_ops() -> None:
    """Install the differentiable CP exchanges on the reference wrappers once."""
    from torchtitan_npu.models.deepseek_v4.context_parallel import (
        ContextParallelCompressorMixin,
        CPAttention,
        CPIndexer,
    )

    if getattr(CPAttention, "_v41_cp_autograd_ops", False):
        return

    def _restore_flat_input(self, x, metadata):
        if metadata is None:
            return x
        return restore_flat_local(x, metadata, self.group)

    def _exchange_window(self, win_k, metadata):
        if self.group is None:
            raise RuntimeError("exchanging a CP window requires a CP process group")
        local = win_k.squeeze(0)
        sent = local.index_select(0, metadata.send_index)
        received = all_to_all_single_autograd(
            sent.contiguous(),
            output_split_sizes=metadata.recv_counts.tolist(),
            input_split_sizes=metadata.send_counts.tolist(),
            group=self.group,
        )
        available = torch.cat((local, received))
        head = available.index_select(0, metadata.head_index).unsqueeze(0)
        tail = None
        if metadata.tail_index is not None:
            tail = available.index_select(0, metadata.tail_index).unsqueeze(0)
        return head, tail

    original_attention_forward = CPAttention.forward

    def _attention_forward(
        self, q, swa_k, attn_sink, attention_metadata, *, cmp_k=None, topk_indices=None, topk_scores=None
    ):
        if cmp_k is not None:
            cmp_k = gather_row_autograd(cmp_k, shared_row_full_len(attention_metadata, cmp_k), self.group)
        return original_attention_forward(
            self,
            q,
            swa_k,
            attn_sink,
            attention_metadata,
            cmp_k=cmp_k,
            topk_indices=topk_indices,
            topk_scores=topk_scores,
        )

    original_indexer_forward = CPIndexer.forward

    def _indexer_forward(self, idx_q_BLHiDi, idx_k_BNDi, idx_w_BLHi, attention_metadata, **kwargs):
        if idx_k_BNDi is not None:
            idx_k_BNDi = gather_row_autograd(
                idx_k_BNDi, shared_row_full_len(attention_metadata, idx_k_BNDi), self.group
            )
        return original_indexer_forward(self, idx_q_BLHiDi, idx_k_BNDi, idx_w_BLHi, attention_metadata, **kwargs)

    ContextParallelCompressorMixin._restore_flat_input = _restore_flat_input
    CPAttention._exchange_window = _exchange_window
    CPAttention.forward = _attention_forward
    CPIndexer.forward = _indexer_forward
    CPAttention._v41_cp_autograd_ops = True


def _remap_loss_context(
    ctx: Any,
    group: Any,
    permutation: torch.Tensor,
    chunk: slice,
    local_width: int,
) -> Any:
    """Permute the sequence-indexed tensors of one loss context into doc-chunk order.

    Args:
        ctx (Any): One loss context (``None`` passes through).
        group (Any): The context-parallel process group.
        permutation (torch.Tensor): The doc-chunk permutation, ``[full_len]``.
        chunk (slice): This rank's slice of the permuted row.
        local_width (int): Width of this rank's plain slab.

    Returns:
        Any: A shallow copy of ``ctx`` with its permuted ``loss_kwargs``.
    """
    if ctx is None:
        return None
    loss_kwargs = getattr(ctx, "loss_kwargs", None)
    if loss_kwargs is None:
        return ctx
    declared = getattr(type(loss_kwargs), "sequence_fields", None)
    field_names = (
        tuple(type(loss_kwargs).model_fields)
        if hasattr(type(loss_kwargs), "model_fields")
        else tuple(vars(loss_kwargs))
    )
    if declared is None:
        # An undeclared per-token tensor would be silently left in plain order; the
        # loss class must name its sequence fields.
        undeclared = [
            name
            for name in field_names
            if (value := getattr(loss_kwargs, name, None)) is not None
            and torch.is_tensor(value)
            and value.dim() >= 2
            and value.shape[1] == local_width
        ]
        if undeclared:
            raise ValueError(
                f"loss kwargs {type(loss_kwargs).__name__} has sequence tensors {undeclared} "
                "but does not declare sequence_fields"
            )
        return ctx
    updates: dict[str, torch.Tensor] = {}
    for name in declared:
        value = getattr(loss_kwargs, name, None)
        if value is None:
            continue
        if not torch.is_tensor(value) or value.dim() < 2 or value.shape[1] != local_width:
            raise ValueError(
                f"loss field {name!r} of {type(loss_kwargs).__name__} is declared a sequence field "
                f"but is not a [B, {local_width}, ...] tensor"
            )
        full = gather_full_row(value, group, dim=1)
        if full.shape[1] != permutation.numel():
            raise ValueError(
                f"loss field {name!r} gathers to length {full.shape[1]}, which does not match the "
                f"packed row length {permutation.numel()}"
            )
        updates[name] = full.index_select(-1, permutation)[..., chunk].contiguous()
    if not updates:
        return ctx
    if hasattr(loss_kwargs, "model_copy"):
        new_loss_kwargs = loss_kwargs.model_copy(update=updates)
    else:
        new_loss_kwargs = copy.copy(loss_kwargs)
        for name, value in updates.items():
            setattr(new_loss_kwargs, name, value)
    new_ctx = copy.copy(ctx)
    new_ctx.loss_kwargs = new_loss_kwargs
    return new_ctx
