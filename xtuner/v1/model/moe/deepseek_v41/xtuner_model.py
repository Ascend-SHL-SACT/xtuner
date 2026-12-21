# Copyright (c) OpenMMLab. All rights reserved.
"""XTuner model for DeepSeek-V4.1-Flash.

The model math lives in the torchtitan-npu training implementation
(``torchtitan_npu.models.deepseek_v4_1``), used from where it is installed and
assembled per layer by :class:`DeepSeekV41DecoderLayer`. This class is the
XTuner-facing model: it extends :class:`xtuner.v1.model.MoE`, builds one V4.1
layer per config entry, and runs the decoder stack the way the reference
``DeepSeekV41Model.forward`` does. The residual stream is carried as ``hc_mult``
branches, and each layer hands the cross-layer carry to the next one as its
``carry`` argument.
"""

import copy
import json
import os
import re
from collections.abc import Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Any, ClassVar

import torch
import torch.distributed as dist
from pydantic import model_validator
from torch import nn
from torchtitan.models.common.rope import ComplexRoPE
from torchtitan_npu.models.deepseek_v4_1.mhc import HcPost, HcPre
from typing_extensions import override

from xtuner.v1.model.base import DEVICE
from xtuner.v1.model.moe.moe import MoE, MoEConfig
from xtuner.v1.module.attention.mha import MHAConfig
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.utils.activation_offload_npu import (
    activation_offload_npu_enabled,
    make_activation_offload_npu_ctx,
    register_activation_offload_npu_hooks,
)

from . import _overrides, config_builders
from .xtuner_layer import CARRY_KEY, CP_METADATA, DeepSeekV41DecoderLayer, V41Carry


__all__ = ["DeepSeekV41", "DeepSeekV41Config", "DeepSeekV41Flash30BConfig"]

#: The last layer's output of the stack pass in progress; the base stack returns only
#: the hidden states, so the collapse reads the last layer's outgoing mix from here.
_LAST_LAYER_RESULTS: ContextVar[dict | None] = ContextVar("v41_last_layer_results", default=None)


def _rope_config(
    theta: float,
    *,
    scaling: str,
    dim: int,
    max_seq_len: int,
    **kwargs: Any,
) -> "ComplexRoPE.Config":
    """A ``ComplexRoPE`` config, as the reference builds its RoPE sites.

    Args:
        theta (float): Base frequency.
        scaling (str): ``"none"`` or ``"yarn"``.
        dim (int): Number of channels the rotation covers.
        max_seq_len (int): Length of the cache.
        **kwargs (Any): YaRN fields (``rope_factor``, ``beta_fast``,
            ``beta_slow``, ``original_seq_len``).

    Returns:
        ComplexRoPE.Config: The RoPE config.
    """
    return ComplexRoPE.Config(dim=dim, theta=theta, max_seq_len=max_seq_len, scaling=scaling, **kwargs)


def _check_max_seq_len(max_seq_len: int, max_position_embeddings: int) -> None:
    """Keep the RoPE cache length within the model's positional capacity."""
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
    if max_seq_len > max_position_embeddings:
        raise ValueError(
            f"max_seq_len ({max_seq_len}) cannot exceed max_position_embeddings ({max_position_embeddings})"
        )


class DeepSeekV41Config(MoEConfig):
    """Config of DeepSeek-V4.1-Flash for XTuner.

    It adds the V4.1 attention and hyper-connection fields to
    :class:`MoEConfig`. The MoE fields -- experts, router, expert parallelism and
    the linear W8A8 QAT -- are the ones ``MoEConfig`` already defines.

    Args:
        head_dim (int): Width of the latent query and the shared KV head.
        rope_head_dim (int): Number of trailing channels each RoPE rotates.
        q_lora_rank (int): Rank of the low-rank query projection.
        o_lora_rank (int): Rank of the grouped low-rank output projection.
        o_groups (int): Number of head groups of the output projection.
        compress_ratios (list[int]): Pooling ratio of every layer, ``0`` for a
            sliding-window layer.
        window_size (int): Sliding window length.
        kv_source_layer_ids (list[int]): Layers that own a compressor.
        index_source_layer_ids (list[int]): Layers that run an indexer.
        candidate_source_layer_id (int): Layer that builds the candidate pool.
        candidate_topk_blocks (int): Blocks kept by the candidate pool.
        index_n_heads (int): Heads of the indexer.
        index_head_dim (int): Head width of the indexer.
        index_topk (int): Compressed entries each query keeps.
        candidate_block_size (int): Positions per candidate block.
        engram_layer_ids (list[int]): Layers that run Engram.
        engram_num_embeddings (list[int]): Rows of each Engram table.
        engram_max_ngram_size (int): Largest N-gram order.
        engram_vocab_size (int): Tokenizer size the tables hash.
        engram_n_heads (int): Hash heads of one N-gram order.
        engram_head_dim (int): Width of one table row.
        engram_pad_token_id (int): Token the tables hash at a document's start.
        engram_compressed_vocab_size (int): Size of the compressed vocabulary.
        engram_tokenizer_path (str | None): The model's ``tokenizer.json``, which an Engram
            table's compression map is built from.
        engram_parallel_size (int): Ranks each Engram table's rows are sharded over. It divides
            the world size.
        compress_rope_theta (float): RoPE frequency of the compressed KV.
        original_seq_len (int): Sequence length YaRN starts extrapolating from.
        rope_factor (float): YaRN extrapolation factor.
        hc_mult (int): Number of hyper-connection branches.
        hc_sinkhorn_iters (int): Sinkhorn iterations of the hyper-connections.
        hc_eps (float): Sinkhorn stabilizer.
        max_seq_len (int): Length of the RoPE cache. It must cover the longest
            position a row can contain and cannot exceed ``max_position_embeddings``.
    """

    model_type: str = "deepseek_v41"

    # The V4.1 attention builds its own projections. ``attention`` carries its head
    # geometry so the base config's derived fields (``head_dim`` and the head
    # counts) read the right values; the V4.1 layer does not build it.
    attention: MHAConfig
    rope_head_dim: int = 64
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int = 8
    compress_ratios: list[int]
    window_size: int = 128
    kv_source_layer_ids: list[int]
    index_source_layer_ids: list[int]
    candidate_source_layer_id: int
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    # The Engram n-gram tables, as the HF config states them.
    engram_layer_ids: list[int] = []
    engram_num_embeddings: list[int] = []
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 0
    engram_n_heads: int = 0
    engram_head_dim: int = 0
    engram_pad_token_id: int = 0
    engram_compressed_vocab_size: int = 0
    # The model's tokenizer.json: an Engram table hashes the tokenizer's compressed vocabulary.
    engram_tokenizer_path: str | None = None
    # Ranks each Engram table's rows are sharded over. One keeps a table whole on every rank.
    engram_parallel_size: int = 1
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    compress_rope_theta: float = 160000.0
    original_seq_len: int = 65536
    rope_factor: float = 16.0
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    max_seq_len: int = 131072
    # The torchtitan-npu override entries applied to each layer's configs, the same
    # entries its launch scripts pass to ``--override.imports``. The default lists the
    # fused operators that run on this CANN build: the RMSNorm, the rotary embedding and
    # the hyper-connection write-back. The fused sparse-attention stack is not listed: its
    # kernels take the released V4.1-Flash attention geometry only (head_dim 512), which
    # the downscaled configs do not use, and its metadata builder is picked up whenever a
    # config states the override.
    overrides: list[_overrides.OverrideEntry] = [
        "torchtitan_npu.override.common.rms_norm.asc",
        "torchtitan_npu.override.common.rope.asc_complex",
        # The mHC write-back fed token chunks: the CANN mhc_post operator is not
        # tiled and materialises a [rows, hc, D] fp32 workspace (2.50 GiB at the
        # EP1 training shape). Chunking is bitwise-identical (row-independent op);
        # rows are set by XTUNER_HC_POST_CHUNK_ROWS (default 0 = the single unchunked call).
        "xtuner.v1.model.moe.deepseek_v41._mhc_chunked.asc_hc_post_chunked",
    ]
    # Sequence parallelism (>1 ranks per sequence) runs the reference's context-parallel
    # fused stack: the config then states the fused overrides and the layer build derives
    # the attention tree into its context-parallel form. The eager attention has no
    # rank-local form, so sequence parallelism cannot run without this.
    context_parallel: bool = False
    # The eager attention/indexer stack: the fused kernels are the default, and this
    # switch restores the eager ones for numerics comparison (it also keeps the
    # compressor on its eager pooling).
    eager_fused: bool = False

    @model_validator(mode="after")
    def _validate_max_seq_len(self) -> "DeepSeekV41Config":
        """Keep the RoPE cache length within the model's positional capacity."""
        _check_max_seq_len(self.max_seq_len, self.max_position_embeddings)
        return self

    @classmethod
    def from_hf(cls, hf_path: str | Path, max_seq_len: int | None = None) -> "DeepSeekV41Config":
        """Read the HF ``config.json`` of DeepSeek-V4.1-Flash.

        Args:
            hf_path (str | Path): Model directory holding ``config.json``.
            max_seq_len (int | None): Length of the RoPE cache. Defaults to the
                config's bounded default rather than the full 1M context, whose
                caches would take several GiB per rank.

        Returns:
            DeepSeekV41Config: The model config.
        """
        hf = json.loads(Path(hf_path, "config.json").read_text())
        text = hf["text_config"]
        num_layers = text["num_hidden_layers"]
        scaling = text["rope_scaling"]
        if max_seq_len is None:
            max_seq_len = min(cls.model_fields["max_seq_len"].default, text["max_position_embeddings"])
        return cls(
            vocab_size=text["vocab_size"],
            max_position_embeddings=text["max_position_embeddings"],
            max_seq_len=max_seq_len,
            eos_token_id=hf.get("eos_token_id", 1),
            pad_token_id=hf.get("pad_token_id", 2),
            num_hidden_layers=num_layers,
            hidden_size=text["hidden_size"],
            intermediate_size=text["moe_intermediate_size"],
            rms_norm_eps=text["rms_norm_eps"],
            hidden_act=text["hidden_act"],
            tie_word_embeddings=text["tie_word_embeddings"],
            n_routed_experts=text["n_routed_experts"],
            n_shared_experts=text["n_shared_experts"],
            num_experts_per_tok=text["num_experts_per_tok"],
            moe_intermediate_size=text["moe_intermediate_size"],
            router=NoAuxRouterConfig(
                scoring_func=text["scoring_func"],
                router_scaling_factor=text["routed_scaling_factor"],
                norm_topk_prob=text["norm_topk_prob"],
                n_group=1,
                topk_group=1,
            ),
            balancing_loss_cfg=None,
            moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu", clip_limit=text["swiglu_limit"]),
            attention=MHAConfig(
                num_attention_heads=text["num_attention_heads"], num_key_value_heads=1, head_dim=text["head_dim"]
            ),
            rope_head_dim=text["qk_rope_head_dim"],
            q_lora_rank=text["q_lora_rank"],
            o_lora_rank=text["o_lora_rank"],
            o_groups=text["o_groups"],
            compress_ratios=list(text["compress_ratios"])[:num_layers],
            window_size=text["sliding_window"],
            kv_source_layer_ids=list(text["kv_source_layer_ids"]),
            index_source_layer_ids=list(text["index_source_layer_ids"]),
            candidate_source_layer_id=text["candidate_source_layer_id"],
            candidate_topk_blocks=text["candidate_topk_blocks"],
            candidate_block_size=text["candidate_block_size"],
            rope_theta=text["rope_theta"],
            # Engram is not wired into the model yet; drop its layers so the config can build.
            engram_layer_ids=[],
            engram_num_embeddings=[],
            engram_max_ngram_size=text.get("engram_max_ngram_size", 4),
            engram_vocab_size=text.get("engram_vocab_size", 0),
            engram_n_heads=text.get("engram_n_heads", 0),
            engram_head_dim=text.get("engram_head_dim", 0),
            engram_pad_token_id=text.get("engram_pad_token_id", 0),
            engram_compressed_vocab_size=text.get("engram_compressed_vocab_size", 0),
            index_n_heads=text["index_n_heads"],
            index_head_dim=text["index_head_dim"],
            index_topk=text["index_topk"],
            compress_rope_theta=text["compress_rope_theta"],
            original_seq_len=scaling["original_max_position_embeddings"],
            rope_factor=scaling["factor"],
            hc_mult=text["hc_mult"],
            hc_sinkhorn_iters=text["hc_sinkhorn_iters"],
            hc_eps=text["hc_eps"],
        )

    def build(self) -> "DeepSeekV41":
        """Build the model.

        Returns:
            DeepSeekV41: The model.
        """
        return DeepSeekV41(self)


class DeepSeekV41Flash30BConfig(DeepSeekV41Config):
    """The 30B downscaled DeepSeek-V4.1-Flash, with its dimensions as defaults.

    Args:
        **kwargs (Any): Fields of :class:`DeepSeekV41Config` to override.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**{**self._DIMENSIONS, **kwargs})

    #: The dimensions of the 30B config, as its ``config.json`` states them.
    _DIMENSIONS: ClassVar[dict[str, Any]] = dict(
        vocab_size=129280,
        max_position_embeddings=1048576,
        eos_token_id=1,
        pad_token_id=2,
        num_hidden_layers=16,
        hidden_size=2560,
        intermediate_size=1536,
        rms_norm_eps=1e-20,
        hidden_act="silu",
        tie_word_embeddings=False,
        n_routed_experts=64,
        n_shared_experts=1,
        num_experts_per_tok=4,
        moe_intermediate_size=1536,
        router=NoAuxRouterConfig(
            scoring_func="sqrtsoftplus", router_scaling_factor=1.5, norm_topk_prob=True, n_group=1, topk_group=1
        ),
        balancing_loss_cfg=None,
        moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu", clip_limit=10.0),
        attention=MHAConfig(num_attention_heads=32, num_key_value_heads=1, head_dim=512),
        rope_head_dim=64,
        q_lora_rank=640,
        o_lora_rank=512,
        o_groups=4,
        compress_ratios=[0, 0] + [2] * 7 + [1] * 7,
        window_size=128,
        kv_source_layer_ids=[2, 5, 9],
        index_source_layer_ids=[2, 5, 9, 12],
        candidate_source_layer_id=9,
        candidate_topk_blocks=1024,
        candidate_block_size=8,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=256,
        compress_rope_theta=160000.0,
        original_seq_len=65536,
        rope_factor=16.0,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        hc_eps=1e-6,
        # Engram is not wired into the model yet; keep its layers empty by default.
        engram_layer_ids=[],
        engram_num_embeddings=[],
        engram_max_ngram_size=4,
        engram_vocab_size=1000000,
        engram_n_heads=4,
        engram_head_dim=128,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=99092,
    )


class DeepSeekV41(MoE):
    """DeepSeek-V4.1-Flash for XTuner.

    The residual stream is carried as ``hc_mult`` branches through the layers,
    and each layer hands its cross-layer carry to the next one.
    """

    config: DeepSeekV41Config

    @override
    def _model_hf_keys(self, key: str) -> list[str]:
        """Map XTuner parameter names to the official DeepSeek-V4.1 HF keys.

        The official checkpoint stores each routed expert separately and names the
        hyper-connection and attention modules differently; the fused XTuner expert
        tensors expand to one key per projection and expert in row order. The
        official checkpoint is quantized with separate ``.scale`` tensors and also
        contains vision, MTP and Engram tensors, so loading it requires dequantized
        and filtered text-backbone weights.
        """
        if self.config.tie_word_embeddings and "lm_head" in key:
            key = key.replace("lm_head", "embed_tokens")
        if key == "embed_tokens.weight":
            return ["embed.weight"]
        if key == "lm_head.weight":
            return ["head.weight"]
        if key == "norm.weight":
            return ["norm.weight"]

        layer_key = re.sub(r"^layers\.(\d+)\.", "", key)
        layer_prefix = key[: len(key) - len(layer_key)]
        if not layer_prefix:
            return [key]

        if layer_key == "input_layernorm.weight":
            return [layer_prefix + "attn_norm.weight"]
        if layer_key == "post_attention_layernorm.weight":
            return [layer_prefix + "ffn_norm.weight"]
        shared_map = {
            "shared_experts.gate_proj.weight": "ffn.shared_experts.w1.weight",
            "shared_experts.up_proj.weight": "ffn.shared_experts.w3.weight",
            "shared_experts.down_proj.weight": "ffn.shared_experts.w2.weight",
        }
        if layer_key in shared_map:
            return [layer_prefix + shared_map[layer_key]]
        if layer_key == "gate.weight":
            return [layer_prefix + "ffn.gate.weight"]
        if layer_key == "gate.router.e_score_correction_bias":
            return [layer_prefix + "ffn.gate.bias"]

        if layer_key == "experts.fused_w1w3.weight":
            return [
                f"{layer_prefix}ffn.experts.{expert}.{proj}.weight"
                for expert in range(self.config.n_routed_experts)
                for proj in ("w1", "w3")
            ]
        if layer_key == "experts.fused_w2.weight":
            return [f"{layer_prefix}ffn.experts.{expert}.w2.weight" for expert in range(self.config.n_routed_experts)]

        hc_map = {
            "hc_attn_pre.hc_fn": "hc_attn_fn",
            "hc_attn_pre.hc_base": "hc_attn_base",
            "hc_attn_pre.hc_scale": "hc_attn_scale",
            "hc_ffn_pre.hc_fn": "hc_ffn_fn",
            "hc_ffn_pre.hc_base": "hc_ffn_base",
            "hc_ffn_pre.hc_scale": "hc_ffn_scale",
        }
        if layer_key in hc_map:
            return [layer_prefix + hc_map[layer_key]]

        if layer_key.startswith("v41_attention."):
            suffix = layer_key[len("v41_attention.") :]
            return [f"{layer_prefix}attn.{suffix}"]

        raise ValueError(f"Unmapped DeepSeek-V4.1 parameter name: {key}")

    @override
    @torch.no_grad()
    def init_weights(self) -> None:
        super().init_weights()
        # The routed MoE is XTuner's, initialized by XTuner above. Its weights take the
        # initializers of the reference layer, which XTuner's initialization does not know.
        for module in self.modules():
            if isinstance(module, DeepSeekV41DecoderLayer):
                module.init_moe_weights()

    @override
    @torch.no_grad()
    def init_buffers(self) -> None:
        # A resumed run restores the weights from its checkpoint and only rebuilds the
        # buffers the reference modules derive, instead of initializing the weights again.
        for layer in self.layers.values():
            layer.init_buffers()

    def build_layers(self, config: DeepSeekV41Config) -> nn.ModuleDict:
        """Build one V4.1 decoder layer per config entry.

        Args:
            config (DeepSeekV41Config): The model config.

        Returns:
            nn.ModuleDict: The decoder layers.
        """
        from xtuner.v1.model.utils import module_dict_repr

        if len(config.engram_num_embeddings) != len(config.engram_layer_ids):
            raise ValueError("engram_num_embeddings must name one table size per engram layer.")
        # The example config assigns max_seq_len after construction, so re-check it here.
        _check_max_seq_len(config.max_seq_len, config.max_position_embeddings)

        rope = _rope_config(
            config.rope_theta,
            scaling="none",
            dim=config.rope_head_dim,
            max_seq_len=config.max_seq_len,
        )
        compress_rope = _rope_config(
            config.compress_rope_theta,
            scaling="yarn",
            dim=config.rope_head_dim,
            max_seq_len=config.max_seq_len,
            rope_factor=config.rope_factor,
            beta_fast=32.0,
            beta_slow=1.0,
            original_seq_len=config.original_seq_len,
        )
        entries = _overrides.entries_with_geometry(
            _overrides.runnable_entries(config.overrides, hc_mult=config.hc_mult),
            n_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            index_topk=config.index_topk,
            index_n_heads=config.index_n_heads,
            index_head_dim=config.index_head_dim,
        )
        layers = nn.ModuleDict()
        for layer_idx in range(config.num_hidden_layers):
            ratio = config.compress_ratios[layer_idx]
            owns_compressor = layer_idx in config.kv_source_layer_ids
            attention_config = config_builders._make_v41_attn_config(
                dim=config.hidden_size,
                n_heads=config.num_attention_heads,
                head_dim=config.head_dim,
                rope_head_dim=config.rope_head_dim,
                q_lora_rank=config.q_lora_rank,
                o_lora_rank=config.o_lora_rank,
                n_groups=config.o_groups,
                compress_ratio=ratio,
                window_size=config.window_size,
                norm_eps=config.rms_norm_eps,
                index_n_heads=config.index_n_heads,
                index_head_dim=config.index_head_dim,
                index_topk=config.index_topk,
                rope=compress_rope if ratio > 0 else rope,
                owns_compressor=owns_compressor,
                owns_indexer=layer_idx in config.index_source_layer_ids,
                source_key=owns_compressor,
                external_key=False,
                is_candidate_source=layer_idx == config.candidate_source_layer_id,
                uses_candidates=config.candidate_source_layer_id < layer_idx,
                candidate_topk_blocks=config.candidate_topk_blocks,
                candidate_block_size=config.candidate_block_size,
                layer_id=layer_idx,
                index_source_layers=tuple(config.index_source_layer_ids),
            )
            # The hyper-connection configs, as the reference block config states them.
            hyper = dict(
                hc_mult=config.hc_mult,
                dim=config.hidden_size,
                sinkhorn_iters=config.hc_sinkhorn_iters,
                hc_eps=config.hc_eps,
                norm_eps=config.rms_norm_eps,
                param_init=config_builders._HC_PARAM_INIT,
            )
            # The overrides are applied to the layer's whole config tree, the way the
            # reference applies them to its own before anything is built. A replaced
            # node is a new config object set on the tree, so the layer reads the
            # configs back from the tree.
            layer_configs = _overrides.LayerConfigs(
                attention=attention_config,
                hc_attn_pre=HcPre.Config(**hyper),
                hc_ffn_pre=HcPre.Config(**hyper),
                hc_post=HcPost.Config(),
            )
            _overrides.apply(layer_configs, entries)
            # The source layers' compressor runs the fused CANN pooling kernel. Swapped
            # here, after the overrides, rather than as an override of its own: the whole
            # attention.compressor node nests the norm/rope/linear children that the
            # rms_norm/rope/linear overrides claim, and a whole-node override conflicts
            # with them. Applied after them, the children arrive as the overrides built
            # them (the fused norm, the batched linears) and the adapter composes with
            # those; applied before the CP derivation, so the wrapper wraps the adapter.
            # The kernel is not fit for training, so COMPRESSOR_FUSED=1 only builds it for
            # a kernel experiment: its backward returns exact zeros once the incoming
            # gradient falls below ~1e-8 (it loses precision from ~1e-5 down), which is the
            # range the early source layers see, and it is slower than the eager pooling.
            if os.environ.get("COMPRESSOR_FUSED") == "1":
                layer_configs.attention = config_builders._apply_v41_compressor(layer_configs.attention)
            if config.context_parallel:
                # Sequence parallelism runs the reference's CP form: the attention and its
                # compressor become the wrapper configs whose modules exchange the window
                # halo across the SP ranks. Applied after the overrides so the wrappers wrap
                # the fused inner attention the overrides selected.
                layer_configs.attention = config_builders._apply_context_parallel(layer_configs.attention)
            if layer_idx in config.engram_layer_ids:
                raise NotImplementedError(
                    "Engram layers are not built yet: the Engram module was ported but is not wired "
                    "to this model. Leave engram_layer_ids empty."
                )
            layers[str(layer_idx)] = DeepSeekV41DecoderLayer(
                hc_mult=config.hc_mult,
                v41_attention_config=layer_configs.attention,
                hc_attn_pre_config=layer_configs.hc_attn_pre,
                hc_ffn_pre_config=layer_configs.hc_ffn_pre,
                hc_post_config=layer_configs.hc_post,
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                moe_intermediate_size=config.moe_intermediate_size,
                n_routed_experts=config.n_routed_experts,
                n_shared_experts=config.n_shared_experts,
                with_shared_expert_gate=config.with_shared_expert_gate,
                num_experts_per_tok=config.num_experts_per_tok,
                router_config=config.router,
                router_compute_dtype=config.router_compute_dtype,
                router_projection_block_size=0,
                moe_act_fn_cfg=config.moe_act_fn_cfg,
                hidden_factor=config.hidden_factor,
                float8_cfg=config.float8_cfg,
                layer_idx=layer_idx,
                dispatcher=config.dispatcher,
                ep_mesh=self.ep_mesh,
                expert_tp_mesh=self.expert_tp_mesh,
                ep_tp_mesh=self.ep_tp_mesh,
            )
        layers.__class__.__repr__ = module_dict_repr  # type: ignore[method-assign]
        return layers

    @override
    def _configure_model_specific_layers(self) -> None:
        # Gate + wiring for the NPU activation offload, mirroring GLM-5.3's wiring
        # (moe/glm53/glm53.py); the mechanics live in activation_offload_npu.py. Parks each
        # offload-scope layer's input branch stream after the no_grad original forward,
        # refills it at the checkpoint replay entry, and shadows _saved_tensors_offload_ctx
        # so the legacy saved-tensors window stops capturing the streams this mechanism
        # owns (the V4.1 layer call lists no other tensors, so the shadow empties the
        # window entirely).
        if not activation_offload_npu_enabled():
            return
        # The mechanism evacuates the tensors that return_hidden_states also hands back,
        # so the combination would return zero-storage tensors.
        if self.config.return_hidden_states:
            raise RuntimeError("XTUNER_ACTIVATION_OFFLOAD_NPU does not support return_hidden_states=True.")
        # This stack has no dense head layers, so the chain defaults to layer 0;
        # XTUNER_ACT_OFFLOAD_FIRST_LAYER overrides it. Layer 0's input is the hc-expanded
        # embedding copy (hc_mult x hidden_size, fresh storage via _expand_hc), the largest
        # single resident activation of the pass.
        first_offload_layer = int(
            os.environ.get("XTUNER_ACT_OFFLOAD_FIRST_LAYER", str(self.config.first_k_dense_replace))
        )
        register_activation_offload_npu_hooks(
            model_layers=self.layers,
            first_offload_layer=first_offload_layer,
            chain_id="deepseek_v41_text",
        )
        setattr(self, "_saved_tensors_offload_ctx", make_activation_offload_npu_ctx(self._saved_tensors_offload_ctx))

    def _expand_hc(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Expand the embedded stream to ``hc_mult`` branches.

        Args:
            hidden_states (torch.Tensor): Embedded tokens ``[B, S, D]``.

        Returns:
            torch.Tensor: Residual branches ``[B, S, hc_mult, D]``.
        """
        hc_mult = self.config.hc_mult
        return hidden_states.unsqueeze(2).repeat(1, 1, hc_mult, 1)

    def _call_decoder_layer(
        self,
        *,
        decoder_layer: torch.nn.Module,
        layer_idx: int,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        seq_ctx=None,
        previous_layer_results=None,
        **kwargs,
    ):
        """Run one V4.1 layer and hand its carry to the next layer.

        The base decoder loop passes the previous layer's result in
        ``previous_layer_results``; the carry is read from its ``"v41_carry"``
        field, so nothing is stored on the model between forwards.

        Args:
            decoder_layer (torch.nn.Module): The layer to run.
            layer_idx (int): Index of the layer.
            hidden_states (torch.Tensor | list[torch.Tensor]): Residual branches
                ``[B, S, hc_mult, D]``, or one per micro-batch.
            position_embeddings: Position embeddings of the sequence.
            seq_ctx (SequenceContext | list[SequenceContext]): The sequence context.
            previous_layer_results (dict | None): The previous layer's output.
            **kwargs: Other keyword arguments of ``MoE._call_decoder_layer``.

        Returns:
            The layer's output, with its outgoing carry.
        """
        is_micro_batch = isinstance(hidden_states, list)
        if previous_layer_results is None:
            carry_in = None
        elif is_micro_batch:
            carry_in = list(previous_layer_results[CARRY_KEY])
        else:
            carry_in = previous_layer_results[CARRY_KEY]
        offload_block_idx = sum(int(idx) < layer_idx for idx in self.layers)
        with self._saved_tensors_offload_ctx(offload_block_idx, []):
            results = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
                carry=carry_in,
            )
        _LAST_LAYER_RESULTS.set(results)
        return results

    def _decoder_stack(self, *, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        """Expand the stream to branches, run the base stack, collapse the stream.

        The layers are run by ``MoE._decoder_stack``, which records the router
        results and accumulates the balancing loss; it reaches each layer through
        :meth:`_call_decoder_layer`, which threads the carry from one layer to the
        next. The collapse after the last layer uses the mix that layer emitted, the
        reference ``HcPre.collapse(hidden, pre_mix)``.

        Args:
            hidden_states (torch.Tensor): Embedded tokens ``[B, S, D]``.
            **kwargs: The other keyword arguments of ``MoE._decoder_stack``.

        Returns:
            torch.Tensor: The stream after the last layer, ``[B, S, D]``.
        """
        branches = self._expand_hc(hidden_states)
        _LAST_LAYER_RESULTS.set(None)
        out = super()._decoder_stack(hidden_states=branches, **kwargs)
        previous = _LAST_LAYER_RESULTS.get()
        _LAST_LAYER_RESULTS.set(None)
        pre_mix = previous[CARRY_KEY].pre_mix if previous is not None else None
        if pre_mix is None:
            # A stack with no layer: the identity mix selects branch 0.
            return branches[:, :, 0]
        from ._mhc_chunked import chunked_hc_collapse

        return chunked_hc_collapse(out, pre_mix)

    def pre_micro_batch_forward(self, data_batches: Sequence[dict]) -> dict:
        """Count this step's valid tokens and set the indexer loss denominator.

        The indexer is trained by a distillation loss that the reference injects
        on the attention output; it is normalized by the step's global valid-token
        count (every unmasked token, the reference's ``set_step_denominator``
        convention), not by the supervised-token count the main loss uses.

        Args:
            data_batches (Sequence[dict]): The micro-batches of the optimizer step.

        Returns:
            dict: The step's token statistics, as the base class reports them.
        """
        from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss

        num_tokens = sum(int(data["seq_ctx"].mask.sum()) for data in data_batches)
        denominator = torch.tensor(num_tokens, device=DEVICE, dtype=torch.int64)
        if dist.is_initialized():
            dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
        AuxLoss.set_step_denominator(denominator)
        return super().pre_micro_batch_forward(data_batches)

    def _micro_batch_decoder_stack(self, *, hidden_states_list: list[torch.Tensor], **kwargs) -> list[torch.Tensor]:
        """Expand every micro-batch stream, run the base stack, collapse each stream.

        Args:
            hidden_states_list (list[torch.Tensor]): Embedded tokens per micro-batch,
                each ``[B, S, D]``.
            **kwargs: The other keyword arguments of ``MoE._micro_batch_decoder_stack``.

        Returns:
            list[torch.Tensor]: The stream after the last layer per micro-batch, each ``[B, S, D]``.
        """
        branches_list = [self._expand_hc(hidden_states) for hidden_states in hidden_states_list]
        _LAST_LAYER_RESULTS.set(None)
        out_list = super()._micro_batch_decoder_stack(hidden_states_list=branches_list, **kwargs)
        previous = _LAST_LAYER_RESULTS.get()
        _LAST_LAYER_RESULTS.set(None)
        if previous is None:
            return [branches[:, :, 0] for branches in branches_list]
        from ._mhc_chunked import chunked_hc_collapse

        carries: list[V41Carry] = list(previous[CARRY_KEY])
        return [chunked_hc_collapse(out, carry.pre_mix) for out, carry in zip(out_list, carries)]

    def _cp_attention_builders(self) -> dict:
        """The distinct attention-geometry metadata builders of this stack, keyed by metadata key.

        The reference builds one metadata entry per backend key -- a stack of three compress
        ratios carries three geometries -- and the layers read their own entry. The builders
        come from the layers' fused configs; a stack without them cannot run sequence
        parallelism, because the eager attention has no rank-local form.
        """
        builders: dict = {}
        for layer in self.layers.values():
            builder = getattr(layer, "_metadata_builder", None)
            key = getattr(layer.v41_attention, "attention_metadata_key", None)
            if builder is None or key is None:
                raise RuntimeError(
                    "sequence parallelism requires the fused overrides "
                    "(override.deepseek_v4_1.sparse_attn.asc and lightning_indexer.asc): a layer "
                    "has no rank-local metadata builder to rebuild under the doc-chunk shard."
                )
            builders.setdefault(key, builder)
        return builders

    def _forward_sequence_parallel(self, seq_ctx, loss_ctx, return_router_logits: bool):
        """The stack over this rank's doc-chunk shard, with the reference's CP metadata contract.

        The packed row is reordered by the doc-chunk load balancer, every rank takes its chunk,
        and the rank-local metadata (frames, AI_CPU records and the window-exchange plan) is
        rebuilt from the gathered row through the reference's own CP machinery. The loss
        contexts are permuted into the same doc-chunk order, so the LM head compares this
        rank's logits with this rank's labels without a post-stack gather.

        With intra-layer micro-batches every row is sharded by its own permutation and
        metadata, and the stack then runs the shards together, as it does without sequence
        parallelism.
        """
        from torchtitan_npu.models.deepseek_v4.context_parallel import (
            ContextParallelCompressorMixin,
            CPAttention,
            CPIndexer,
        )

        from . import _cp_ops

        rows = seq_ctx if isinstance(seq_ctx, list) else [seq_ctx]
        row_loss_ctxs = loss_ctx if isinstance(seq_ctx, list) else [loss_ctx]
        sp_mesh = rows[0].sequence_parallel_mesh
        group = sp_mesh.get_group()
        _cp_ops.install_cp_autograd_ops()
        builders = self._cp_attention_builders()
        ratios = [int(layer.v41_attention.compress_ratio) for layer in self.layers.values()]
        alignment = _cp_ops.cp_doc_alignment(ratios, sp_mesh.size())
        for module in self.modules():
            if isinstance(module, (CPAttention, CPIndexer, ContextParallelCompressorMixin)):
                module.group = group
        # Every rank walks the rows in the same order, so the exchanges of one row pair up.
        shards = [
            self._shard_sequence_row(row, row_loss_ctx, group, sp_mesh, builders, alignment)
            for row, row_loss_ctx in zip(rows, row_loss_ctxs)
        ]
        CP_METADATA.set(shards[0][0]._v41_cp_metadata)
        try:
            if len(shards) == 1:
                return super().forward(shards[0][0], shards[0][1], return_router_logits)
            return super().forward(
                [local_ctx for local_ctx, _ in shards],
                [local_loss_ctx for _, local_loss_ctx in shards],
                return_router_logits,
            )
        finally:
            CP_METADATA.set(None)

    def _shard_sequence_row(self, seq_ctx, loss_ctx, group, sp_mesh, builders, alignment):
        """Reorder one packed row into the doc-chunk order and cut out this rank's shard.

        Args:
            seq_ctx (SequenceContext): The sequence context of the full row.
            loss_ctx (MoELossContextDict): The loss context of the full row.
            group: The sequence-parallel process group.
            sp_mesh (DeviceMesh): The sequence-parallel mesh.
            builders (dict): The attention metadata builders, keyed by metadata key.
            alignment (int): Document length multiple the doc-chunk layout needs.

        Returns:
            tuple: The rank-local sequence context, carrying the rank-local metadata map, and
                the loss context permuted into the same order.
        """
        from torchtitan_npu.models.deepseek_v4.cp_layout import DOC_CHUNK_LAYOUT
        from torchtitan_npu.patches.torchtitan.distributed.context_parallel import build_load_balancer
        from torchtitan_npu.patches.torchtitan.models.common.attention_metadata import cp_shard_context_set

        from . import _cp_ops

        sp_size = sp_mesh.size()
        lengths = self._cp_document_lengths(seq_ctx)
        misaligned = [length for length in lengths if length % alignment != 0]
        if misaligned:
            raise ValueError(
                f"sequence parallelism runs the doc-chunk layout, which needs every document length "
                f"divisible by {alignment} (CP degree {sp_size} x pooling ratio lcm); {len(misaligned)} "
                f"documents are misaligned (e.g. length {misaligned[0]}). Set the collator "
                f"doc_alignment={alignment}."
            )
        full_positions = _cp_ops.gather_full_row(seq_ctx.position_ids, group, dim=-1)
        expected_len = int(seq_ctx.cu_seq_lens_q[-1])
        if full_positions.size(-1) != expected_len:
            raise ValueError(
                f"gathered positions span {full_positions.size(-1)} tokens, but the sequence context "
                f"describes {expected_len}"
            )
        with cp_shard_context_set(cp_mesh=sp_mesh, load_balancer=DOC_CHUNK_LAYOUT):
            metadata_map = {key: builder(full_positions) for key, builder in builders.items()}
            first_key = next(iter(self.layers.values())).v41_attention.attention_metadata_key
            balancer = build_load_balancer(
                DOC_CHUNK_LAYOUT,
                seq_len=full_positions.size(-1),
                cp_size=sp_size,
                attention_metadata=metadata_map[first_key],
            )
            permutation = balancer.generate_permutation()
            metadata_map = {
                key: type(entry).prepare_cp_metadata(entry, permutation=permutation)
                for key, entry in metadata_map.items()
            }
        perm = permutation[0]
        width = perm.numel() // sp_size
        chunk = slice(sp_mesh.get_local_rank() * width, (sp_mesh.get_local_rank() + 1) * width)
        if seq_ctx.input_ids is None:
            raise NotImplementedError("sequence-parallel DeepSeek-V4.1 requires input_ids")
        local_width = seq_ctx.input_ids.shape[1]
        ids = _cp_ops.gather_full_row(seq_ctx.input_ids, group, dim=-1).index_select(-1, perm)
        positions = full_positions.index_select(-1, perm)
        local_ctx = copy.copy(seq_ctx)
        local_ctx.input_ids = ids[..., chunk].contiguous()
        local_ctx.position_ids = positions[..., chunk].contiguous()
        local_ctx._frozen_mask = None
        local_ctx._v41_cp_metadata = metadata_map
        pad = torch.tensor(int(seq_ctx.num_padding), dtype=torch.int64, device=DEVICE)
        dist.all_reduce(pad, op=dist.ReduceOp.SUM, group=group)
        full_pad = int(pad.item())
        if full_pad % sp_size != 0:
            raise ValueError(f"packed padding tokens ({full_pad}) must divide by CP degree ({sp_size})")
        local_ctx.num_padding = full_pad // sp_size
        local_loss_ctx = _cp_ops.remap_loss_ctx(
            loss_ctx, group=group, permutation=perm, chunk=chunk, local_width=local_width
        )
        return local_ctx, local_loss_ctx

    def _cp_document_lengths(self, seq_ctx) -> list[int]:
        """Document lengths of the packed row, in plain row order.

        Args:
            seq_ctx (SequenceContext): The sequence context whose boundaries describe the row.

        Returns:
            list[int]: One length per packed document (padding documents included).
        """
        cu = seq_ctx.cu_seq_lens_q
        if torch.is_tensor(cu):
            boundaries = cu.detach().to(device="cpu", dtype=torch.int64).tolist()
        else:
            boundaries = [int(value) for value in cu]
        return [int(end - start) for start, end in zip(boundaries[:-1], boundaries[1:])]

    @override
    def forward(self, seq_ctx, loss_ctx, return_router_logits: bool = False):
        first = seq_ctx[0] if isinstance(seq_ctx, list) else seq_ctx
        sp_mesh = getattr(first, "sequence_parallel_mesh", None)
        if not (self.config.context_parallel and sp_mesh is not None and sp_mesh.size() > 1):
            return super().forward(seq_ctx, loss_ctx, return_router_logits)
        return self._forward_sequence_parallel(seq_ctx, loss_ctx, return_router_logits)
