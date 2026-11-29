from typing import Protocol, Tuple

import torch
import torch.nn.functional as F


class GroupGemmProtocol(Protocol):
    def __call__(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        split_sizes: torch.Tensor,
    ) -> torch.Tensor: ...


class MoePermuteProtocol(Protocol):
    def __call__(
        self,
        input_act: torch.Tensor,
        indices: torch.Tensor,
        num_topK: int | None = None,
        num_out_tokens: int | None = None,
        num_negative_one_in_indices: int | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...


class MoeUnpermuteProtocol(Protocol):
    def __call__(
        self, input_act: torch.Tensor, row_id_map: torch.Tensor, probs: torch.Tensor | None = None
    ) -> torch.Tensor: ...


def cpu_group_gemm(
    x: torch.Tensor,
    weights: torch.Tensor,
    split_sizes: torch.Tensor,
) -> torch.Tensor:
    """Reference face of the NPU grouped GEMM: per-expert ``F.linear`` over the
    ``split_sizes`` segments (HF's per-expert loop, the alignment reference for N2).

    ``weights`` is ``[E, out, in]`` (the native GroupedLinear layout, pre-transpose) and
    ``split_sizes[e]`` counts the tokens routed to expert ``e`` (sum == x.shape[0]; an
    empty segment contributes zero rows)."""
    outs = []
    start = 0
    for e in range(weights.shape[0]):
        n = int(split_sizes[e])
        outs.append(F.linear(x[start : start + n], weights[e]))
        start += n
    return torch.cat(outs, dim=0)


def cpu_permute(
    input_act: torch.Tensor,
    indices: torch.Tensor,
    num_topK: int | None = None,
    num_out_tokens: int | None = None,
    num_negative_one_in_indices: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference face of ``npu_moe_token_permute``: expert-major stable sort of the
    flattened (token, slot) pairs.

    ``permuted[i] = input_act[flat[order[i]] // topk]`` with ``order = argsort(flat,
    stable)`` over the flattened ``indices`` (token-major), and ``row_id_map[order[i]] = i``
    (the scatter inverse: unpermuted pair row j reads ``permuted[row_id_map[j]]``; int32,
    the vendor's dtype).
    Outside the production contract (the router always yields valid expert ids and the
    wrapper never overrides the inferred geometry) -- raise instead of silently
    mis-permuting: negative-one indices, ``num_topK``/``num_out_tokens`` overrides (the
    vendor's truncate interplay and dropped-row map holes are not reproduced).
    """
    if num_negative_one_in_indices is not None and num_negative_one_in_indices > 0:
        raise NotImplementedError("cpu_permute does not handle negative-one indices")
    if num_topK is not None or num_out_tokens is not None:
        raise NotImplementedError("cpu_permute does not handle num_topK/num_out_tokens overrides")
    topk = indices.shape[-1]
    flat = indices.reshape(-1)
    if (flat < 0).any():
        raise NotImplementedError("cpu_permute does not handle negative-one indices")
    order = torch.argsort(flat, stable=True)
    permuted = input_act.reshape(-1, input_act.shape[-1]).index_select(0, order // topk)
    row_id_map = torch.empty(order.numel(), dtype=torch.int32, device=order.device)
    row_id_map[order.long()] = torch.arange(order.numel(), device=order.device).to(torch.int32)
    return permuted, row_id_map


def cpu_unpermute(
    input_act: torch.Tensor, row_id_map: torch.Tensor, probs: torch.Tensor | None = None
) -> torch.Tensor:
    """Reference face of ``npu_moe_token_unpermute``: scatter by ``row_id_map`` (pair rows)
    then, with ``probs``, the per-token fp32 weighted sum over the topk slots.

    The production wrapper passes fp32 probs straight to the vendor kernel, which matches
    this fp32-multiply reference bitwise; without ``probs`` the output is the per-pair
    inverse permutation.
    """
    pair_rows = input_act.index_select(0, row_id_map)
    if probs is None:
        return pair_rows
    topk = probs.shape[-1]
    dim = pair_rows.shape[-1]
    combined = pair_rows.reshape(-1, topk, dim).float() * probs.float().unsqueeze(-1)
    return combined.sum(dim=1).to(input_act.dtype)
