# Copyright (c) OpenMMLab. All rights reserved.
"""Per-layer config builders for DeepSeek-V4.1-Flash.

The builder functions below are copied verbatim from the torchtitan-npu
training implementation (``torchtitan_npu/models/deepseek_v4_1/__init__.py``),
together with the constants they read. They are kept in their own file because the
rest of that module belongs to the torchtitan training framework.
"""

from __future__ import annotations

import dataclasses
from functools import partial
from typing import TYPE_CHECKING

import torch.nn as nn
from torchtitan.models.common import ComplexRoPE, Linear, RMSNorm
from torchtitan.models.common.config_utils import (
    make_ffn_config,
    make_moe_config,
    make_routed_experts_config,
    make_router_config,
)
from torchtitan.models.common.param_init import depth_scaled_std


from . import _torchtitan_imports as _torchtitan_imports  # noqa: F401  (must come first)  # isort: skip
from torchtitan_npu.models.deepseek_v4.indexer_loss import IndexerLoss
from torchtitan_npu.models.deepseek_v4_1.attention import Attention, CompressedSparseInnerAttention2
from torchtitan_npu.models.deepseek_v4_1.compressor import Compressor
from torchtitan_npu.models.deepseek_v4_1.indexer import FULL, REINDEX, REUSE, Indexer, InnerIndexer
from torchtitan_npu.patches.torchtitan.models.common.linear import BatchedLinear


if TYPE_CHECKING:
    from torchtitan.models.common.moe import MoE

# Initialization recipes of the copied builders, verbatim from the reference.
_LINEAR_INIT = {
    "weight": partial(nn.init.trunc_normal_, std=0.02),
    "bias": nn.init.zeros_,
}
_NORM_INIT = {"weight": nn.init.ones_}
_SINK_INIT = {"attn_sink": partial(nn.init.trunc_normal_, std=0.02)}
_HC_PARAM_INIT = {
    "hc_fn": partial(nn.init.trunc_normal_, std=0.02),
    "hc_base": partial(nn.init.trunc_normal_, std=0.02),
    "hc_scale": partial(nn.init.trunc_normal_, std=0.02),
}
_SWIGLU_LIMIT = 10.0

CANDIDATE_BLOCK_SIZE = 8

def _depth_init(layer_id: int) -> dict:
    return {
        "weight": partial(nn.init.trunc_normal_, std=depth_scaled_std(0.02, layer_id)),
        "bias": nn.init.zeros_,
    }


def _depth_experts_init(layer_id: int) -> dict:
    return {
        "w1_EFD": partial(nn.init.trunc_normal_, std=0.02),
        "w2_EDF": partial(nn.init.trunc_normal_, std=depth_scaled_std(0.02, layer_id)),
        "w3_EFD": partial(nn.init.trunc_normal_, std=depth_scaled_std(0.02, layer_id)),
    }


def _make_compressor_config(
    *,
    dim: int,
    head_dim: int,
    compress_ratio: int,
    norm_eps: float,
    is_source: bool,
    rope: ComplexRoPE.Config | None,
) -> Compressor.Config:
    """Main-KV compressor config. A reusing layer holds no weights of its own.

    ``head_dim`` sizes the projections and the norm; the rotated span of the rope is
    carried by the rope config's own ``dim``/``split``.
    """
    return Compressor.Config(
        compress_ratio=compress_ratio,
        is_source=is_source,
        rope=dataclasses.replace(rope) if rope is not None else None,
        wkv=(
            Linear.Config(
                in_features=dim,
                out_features=head_dim,
                bias=False,
                param_init=_LINEAR_INIT,
            )
            if is_source
            else None
        ),
        # The softmax gate only exists when there is more than one token to pool.
        wgate=(
            Linear.Config(
                in_features=dim,
                out_features=head_dim,
                bias=False,
                param_init=_LINEAR_INIT,
            )
            if is_source and compress_ratio > 1
            else None
        ),
        norm=(
            RMSNorm.Config(
                normalized_shape=head_dim,
                eps=norm_eps,
                param_init=_NORM_INIT,
            )
            if is_source
            else None
        ),
    )


def _make_indexer_config(
    *,
    dim: int,
    q_lora_rank: int,
    head_dim: int,
    index_head_dim: int,
    num_index_heads: int,
    index_topk: int,
    compress_ratio: int,
    norm_eps: float,
    is_source: bool,
    owns_k: bool,
    is_candidate_source: bool,
    uses_candidates: bool,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    rope: ComplexRoPE.Config | None,
) -> Indexer.Config:
    """The indexer config for one layer, in the mode its role implies.

    A layer that owns the compressed KV is Full Mode (it projects its own index keys); an
    index source without it is Reindex Mode (it rescores the shared keys); every other
    layer is Reuse Mode.  The candidate pool is built by the Full Mode source and searched
    by the Reindex Mode layers after it, so only those carry a pool capacity; every other
    layer spells the pool off with the kernels' own sentinel.
    """
    owns_index_k = owns_k and is_source
    if not is_source:
        mode = REUSE
    elif owns_index_k:
        mode = FULL
    else:
        mode = REINDEX
    wants_pool = is_candidate_source or uses_candidates
    # A layer outside the hierarchy spells the pool off with the kernels' negative sentinel;
    # only the source and the Reindex Mode layers after it carry a capacity.
    pool_capacity = candidate_topk_blocks if wants_pool else -1
    pool_block_size = candidate_block_size if wants_pool else -1
    return Indexer.Config(
        mode=mode,
        inner_indexer=InnerIndexer.Config(
            mode=mode,
            compress_ratio=compress_ratio,
            num_index_heads=num_index_heads,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            candidate_topk_blocks=pool_capacity,
            candidate_block_size=pool_block_size,
        ),
        num_index_heads=num_index_heads,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        compress_ratio=compress_ratio,
        rope=dataclasses.replace(rope) if rope is not None else None,
        wq_b=(
            Linear.Config(
                in_features=q_lora_rank,
                out_features=num_index_heads * index_head_dim,
                bias=False,
                param_init=_LINEAR_INIT,
            )
            if is_source
            else None
        ),
        weights_proj=(
            Linear.Config(
                in_features=dim,
                out_features=num_index_heads,
                bias=False,
                param_init=_LINEAR_INIT,
            )
            if is_source
            else None
        ),
        wk=(
            Linear.Config(
                in_features=head_dim,
                out_features=index_head_dim,
                bias=False,
                param_init=_LINEAR_INIT,
            )
            if owns_index_k
            else None
        ),
        k_norm=(
            RMSNorm.Config(
                normalized_shape=index_head_dim,
                eps=norm_eps,
                param_init=_NORM_INIT,
            )
            if owns_index_k
            else None
        ),
    )


def _make_v41_attn_config(
    *,
    dim: int,
    n_heads: int,
    head_dim: int,
    rope_head_dim: int,
    q_lora_rank: int,
    o_lora_rank: int,
    n_groups: int,
    compress_ratio: int,
    window_size: int,
    norm_eps: float,
    index_n_heads: int,
    index_head_dim: int,
    index_topk: int,
    rope: ComplexRoPE.Config,
    owns_compressor: bool,
    owns_indexer: bool,
    source_key: bool,
    external_key: bool,
    is_candidate_source: bool,
    uses_candidates: bool,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    layer_id: int,
    index_source_layers: tuple[int, ...],
) -> Attention.Config:
    if source_key and external_key:
        raise ValueError("an indexer cannot own its source-key projection and consume an external key at the same time")
    if is_candidate_source and not owns_compressor:
        raise ValueError("the candidate-pool source must own the compressed KV it scores")

    hd = head_dim
    # Every rope config rotates the trailing ``rope_head_dim`` channels of its site's
    # head, so each site carries the un-rotated prefix width of that head.
    attention_rope = dataclasses.replace(rope, split=hd - rope_head_dim)
    indexer_rope = dataclasses.replace(rope, split=index_head_dim - rope_head_dim)
    per_group_in = (n_heads * hd) // n_groups
    per_group_out = n_groups * o_lora_rank
    softmax_scale = head_dim**-0.5
    # Every layer carries a compressor; only the sources carry its weights and its rope.
    compressor_cfg = _make_compressor_config(
        dim=dim,
        head_dim=hd,
        compress_ratio=compress_ratio,
        norm_eps=norm_eps,
        is_source=owns_compressor,
        rope=attention_rope if owns_compressor else None,
    )
    # Every layer carries an indexer; only a source carries its weights and its rope.
    indexer_cfg = _make_indexer_config(
        dim=dim,
        q_lora_rank=q_lora_rank,
        head_dim=hd,
        index_head_dim=index_head_dim,
        num_index_heads=index_n_heads,
        index_topk=index_topk,
        compress_ratio=compress_ratio,
        norm_eps=norm_eps,
        is_source=owns_indexer,
        owns_k=source_key,
        is_candidate_source=is_candidate_source,
        uses_candidates=uses_candidates,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
        rope=indexer_rope if owns_indexer else None,
    )

    # The inner config states only what the reference core reads: its window, its scale and
    # its own ratio, which is the divisor that turns the row's boundaries into the pooled
    # axis it addresses.  The *kernel* geometry -- heads, head dim, the indexer's numbers --
    # is not here: only a fused port's records need it, so it is stated where that port is
    # configured (``sparse_attn.asc`` and its arguments, defaulting to the Flash shape), and a
    # stack of three ratios builds three entries rather than every layer carrying the whole
    # ratio table.
    inner_attention_cfg = CompressedSparseInnerAttention2.Config(
        window_size=window_size,
        softmax_scale=softmax_scale,
        compress_ratio=compress_ratio,
        # Every layer that pools consumes a selection -- its own, or one reused from the layer
        # group's source -- so every one of them distils the indexer that produced it.
        aux_loss=IndexerLoss.Config(coeff=1.0) if compress_ratio > 0 else None,
    )
    return Attention.Config(
        n_heads=n_heads,
        head_dim=head_dim,
        q_lora_rank=q_lora_rank,
        compress_ratio=compress_ratio,
        inner_attention=inner_attention_cfg,
        rope=attention_rope,
        wq_a=Linear.Config(
            in_features=dim,
            out_features=q_lora_rank,
            bias=False,
            param_init=_LINEAR_INIT,
        ),
        q_norm=RMSNorm.Config(
            normalized_shape=q_lora_rank,
            eps=norm_eps,
            param_init=_NORM_INIT,
        ),
        wq_b=Linear.Config(
            in_features=q_lora_rank,
            out_features=n_heads * hd,
            bias=False,
            param_init=_LINEAR_INIT,
        ),
        wkv=Linear.Config(
            in_features=dim,
            out_features=hd,
            bias=False,
            param_init=_LINEAR_INIT,
        ),
        kv_norm=RMSNorm.Config(
            normalized_shape=hd,
            eps=norm_eps,
            param_init=_NORM_INIT,
        ),
        wo_a=BatchedLinear.Config(
            n_heads=n_groups,
            in_features=per_group_in,
            out_features=o_lora_rank,
            param_init=_LINEAR_INIT,
        ),
        wo_b=Linear.Config(
            in_features=per_group_out,
            out_features=dim,
            bias=False,
            param_init=_LINEAR_INIT,
        ),
        param_init=_SINK_INIT,
        compressor=compressor_cfg,
        indexer=indexer_cfg,
    )


def _make_v41_moe_config(
    *,
    layer_id: int,
    dim: int,
    moe_inter_dim: int,
    num_experts: int,
    num_shared_experts: int,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    load_balance_coeff: float,
    moe_comm_backend: str,
    non_blocking_capacity_factor: float | None,
    vision_enabled: bool,
) -> MoE.Config:
    # Every block carries the same MoE stack, so one config serves them all; the common
    # factories build it exactly as upstream's V4.1 does (the plugin patch gives them the
    # ``sqrtsoftplus`` score function and the ``swiglu_limit`` passthrough).
    router = make_router_config(
        dim=dim,
        num_experts=num_experts,
        gate_param_init=_depth_init(layer_id),
        top_k=top_k,
        score_func="sqrtsoftplus",  # pyrefly: ignore [bad-argument-type]
        route_norm=route_norm,
        route_scale=route_scale,
    )
    # The plugin's two router extensions, as two independent switches: the
    # image-masked vision bias follows the stack's modality -- a text-only stack has no
    # image token to bias, so it builds no ``bias_vl`` at all -- while the reference's
    # descending selection order holds for every V4.1 layer.
    router = dataclasses.replace(router, vision_enabled=vision_enabled, sorted_topk=True)
    return make_moe_config(
        num_experts=num_experts,
        router=router,
        routed_experts=make_routed_experts_config(
            dim=dim,
            hidden_dim=moe_inter_dim,
            num_experts=num_experts,
            top_k=top_k,
            param_init=_depth_experts_init(layer_id),
            comm_backend=moe_comm_backend,
            non_blocking_capacity_factor=non_blocking_capacity_factor,
            swiglu_limit=_SWIGLU_LIMIT,  # pyrefly: ignore [unexpected-keyword]
        ),
        shared_experts=(
            make_ffn_config(
                dim=dim,
                hidden_dim=moe_inter_dim * num_shared_experts,
                w1_param_init=_LINEAR_INIT,
                w2w3_param_init=_depth_init(layer_id),
                swiglu_limit=_SWIGLU_LIMIT,  # pyrefly: ignore [unexpected-keyword]
            )
            if num_shared_experts > 0
            else None
        ),
        load_balance_coeff=load_balance_coeff,
    )


def _apply_v41_compressor(attention_config: "Attention.Config") -> "Attention.Config":
    """Swap the source layers' compressor for the fused CANN pooling adapter.

    Applied after the overrides and before the CP derivation: the children arrive as the
    overrides built them (the fused norm, the batched linears) and the adapter composes
    with those, while the CP wrapper then wraps the adapter. Called directly from the
    layer build instead of through the override registry -- the whole attention.compressor
    node nests children that other overrides claim, so an override of it conflicts.

    The adapter is a kernel experiment, not the training path: see ``v41_fused`` for why.
    """
    from torchtitan.config import derive
    from torchtitan_npu.models.deepseek_v4_1.compressor import Compressor as Compressor41

    from .v41_fused import AscV41Compressor

    compressor = attention_config.compressor
    if compressor is not None and type(compressor) is Compressor41.Config:
        attention_config.compressor = derive(compressor, AscV41Compressor.Config)
    return attention_config


def _apply_context_parallel(attention_config: "Attention.Config") -> "Attention.Config":
    """Derive the attention tree into the reference's context-parallel form.

    The reference converts the same way (``ContextParallelConverter``): the attention and its
    compressor become the CP wrapper configs, whose modules exchange the window halo with the
    peer ranks and restore the flat compressor input. The V4.1 branch derives only the
    attention's own compressor; the indexer needs no conversion. The eager attention has no
    rank-local form, so a sequence-parallel stack must run the fused overrides under this form.
    """
    from torchtitan.config import derive
    from torchtitan_npu.models.deepseek_v4.context_parallel import (
        ContextParallelAttention41,
        ContextParallelCompressor41,
    )
    # The metadata contract's build stamping (every built module carries its config's
    # attention_metadata_key, which the CP wrappers read) applies at import time and must
    # be active before the first build below.
    from torchtitan_npu.patches.torchtitan.models.common import attention_metadata as _cp_metadata_contract  # noqa: F401

    return derive(
        attention_config,
        ContextParallelAttention41.Config,
        compressor=derive(attention_config.compressor, ContextParallelCompressor41.Config),
    )
