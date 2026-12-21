# Copyright (c) OpenMMLab. All rights reserved.
"""XTuner decoder layer for DeepSeek-V4.1-Flash.

The layer is XTuner's :class:`MoEDecoderLayer`, so the routed MoE (gate,
dispatcher, grouped experts, shared experts) and with it expert parallelism and
the linear W8A8 QAT come from XTuner unchanged. Two sites are replaced: the
attention, built from the reference modules
(``torchtitan_npu.models.deepseek_v4_1``), and the residual, which is the V4.1
hyper-connection (``mhc.HcPre`` / ``mhc.HcPost``, from the same package)
carried as ``hc_mult`` branches.

The layer runs the reference ``DeepSeekV41TransformerBlock.forward`` order. The
V4.1 hyper-connection passes one stream mix along the stack: a sub-layer
collapses with the mix the previous sub-layer produced and emits the mix the
next one uses. The attention threads a shared state along the stack as well
(compressed KV, index keys, selected entries). Both leave the layer in its
private ``"v41_carry"`` output field; the model's decoder stack hands that
field to the next layer through ``carry``, so no state is kept on the layer
between calls.

The reference-built modules are initialized as the reference initializes them
(``init_states``), which each exposes to XTuner's weight initialization as its
``init_weights``. The MoE weights take the initializers of the reference layer
through :meth:`DeepSeekV41DecoderLayer.init_moe_weights`.
"""

import contextlib
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from torch.utils import _pytree as pytree
from torchtitan.protocols.module import Module as ReferenceModule
from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata
from torchtitan_npu.models.deepseek_v4_1.attention import Attention
from torchtitan_npu.models.deepseek_v4_1.engram import Engram
from torchtitan_npu.models.deepseek_v4_1.mhc import HcPost, HcPre

from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEDecoderLayer
from xtuner.v1.utils.dtensor import materialize_full
from xtuner.v1.utils.interleaved_shard import Run, RuntimeLayout

from . import config_builders


if TYPE_CHECKING:
    from xtuner.v1.data_proto import SequenceContext
    from xtuner.v1.module.router.protocol import RouterResults

#: Key of the layer output that carries the V4.1 cross-layer state.
CARRY_KEY = "v41_carry"


class V41Carry:
    """State threaded from one layer to the next.

    ``pre_mix`` is the stream mix the next layer's attention collapses with, and
    the attention tensors are the shared chain a source layer produces and every
    other layer passes on.

    The carry is registered as a pytree node so the activation-checkpoint wrapper
    (which flattens the layer's inputs and outputs) keeps its tensors on the
    autograd graph across layers. It is not a tuple, list, dict or dataclass, so
    the FSDP forward-input cast, which walks only those, stops at the carry and
    hands its tensors to the layer in the dtype the previous layer produced, as
    the reference threads them (the fp32 ``pre_mix`` stays fp32).

    Args:
        pre_mix (torch.Tensor): Stream mix ``[B, S, hc_mult]`` in fp32.
        cmp_k (torch.Tensor | None): Compressed KV chain.
        idx_k (torch.Tensor | None): Index keys chain.
        topk_indices (torch.Tensor | None): Selected compressed entries.
        topk_scores (torch.Tensor | None): Indexer scores of the selected entries.
        candidates (torch.Tensor | None): Candidate blocks chain.
    """

    __slots__ = ("pre_mix", "cmp_k", "idx_k", "topk_indices", "topk_scores", "candidates")

    def __init__(
        self,
        pre_mix: torch.Tensor,
        cmp_k: torch.Tensor | None = None,
        idx_k: torch.Tensor | None = None,
        topk_indices: torch.Tensor | None = None,
        topk_scores: torch.Tensor | None = None,
        candidates: torch.Tensor | None = None,
    ) -> None:
        self.pre_mix = pre_mix
        self.cmp_k = cmp_k
        self.idx_k = idx_k
        self.topk_indices = topk_indices
        self.topk_scores = topk_scores
        self.candidates = candidates

    def __repr__(self) -> str:
        return (
            f"V41Carry(pre_mix={self.pre_mix is not None}, cmp_k={self.cmp_k is not None}, "
            f"idx_k={self.idx_k is not None}, topk_indices={self.topk_indices is not None}, "
            f"topk_scores={self.topk_scores is not None}, candidates={self.candidates is not None})"
        )


def _carry_flatten(carry: V41Carry) -> tuple[tuple, None]:
    return (
        (
            carry.pre_mix,
            carry.cmp_k,
            carry.idx_k,
            carry.topk_indices,
            carry.topk_scores,
            carry.candidates,
        ),
        None,
    )


def _carry_unflatten(children: tuple, context: None) -> V41Carry:
    return V41Carry(*children)


pytree.register_pytree_node(V41Carry, _carry_flatten, _carry_unflatten)


# The carry is set by the model right before it calls a layer and read inside the
# layer, so nothing is kept on the layer between calls. One entry per micro-batch of the
# forward, consumed in the order the base layer runs the micro-batches.
_CARRY_IN: ContextVar[list[V41Carry] | None] = ContextVar("v41_carry_in", default=None)
_CARRY_OUT: ContextVar[list[V41Carry] | None] = ContextVar("v41_carry_out", default=None)
# The sequence-parallel metadata map, set by the model for one forward: the rank-local
# entry of every attention geometry, keyed by the built attention's metadata key. The
# layers read their own entry instead of building metadata over the sharded row, which
# the eager metadata refuses and the CP build derives from the gathered full row.
CP_METADATA: ContextVar[dict | None] = ContextVar("v41_cp_metadata", default=None)


#: The parameters of a hyper-connection, which XTuner keeps replicated in fp32.
_HC_PARAMS = ("hc_fn", "hc_base", "hc_scale")
#: The attention's sink parameter, kept the same way.
_SINK_PARAM = ("attn_sink",)


@contextlib.contextmanager
def materialized(module: nn.Module, names: tuple[str, ...]):
    """Let a module read some of its parameters as plain tensors for one computation.

    XTuner keeps the hyper-connection and sink parameters replicated in fp32,
    outside the sharded parameter groups. They are still ``DTensor`` objects,
    and the reference modules compute with them as plain tensors. Inside this
    context, the parameters named in ``names`` are their local tensors, whole on
    every rank. The parameters themselves are not replaced, so a gradient still
    reaches each of them as a ``DTensor`` gradient, which XTuner reduces across
    the ranks.

    Args:
        module (nn.Module): The module that reads the parameters.
        names (tuple[str, ...]): Names of the parameters to read as plain tensors.
    """
    saved = {name: module._parameters[name] for name in names}
    for name, param in saved.items():
        if isinstance(param, DTensor):
            local = materialize_full(param, name=name)
            # cpu_offload materializes the FSDP-ignored (pinned fp32) parameters on CPU and
            # nothing moves them back; the reference modules compute on the accelerator, so
            # stage each use there. The parameters are a few bytes, and autograd sends the
            # gradient back to the CPU shard through the cast.
            if local.device.type == "cpu":
                local = local.to(torch.device("npu"))
            module._parameters[name] = local
    try:
        yield module
    finally:
        module._parameters.update(saved)


class _V41Residual(NamedTuple):
    """Opaque payload threaded as ``residual`` between the two MoE hooks."""

    streams: torch.Tensor  # [B, S, hc_mult, hidden_size], entering the FFN site
    carry: V41Carry  # the state this layer hands to the next one
    post: torch.Tensor
    comb: torch.Tensor


def identity_carry(hidden_states: torch.Tensor, hc_mult: int) -> V41Carry:
    """The carry at the input of the stack: the identity mix and no attention state.

    Args:
        hidden_states (torch.Tensor): Residual branches ``[B, S, hc_mult, D]``.
        hc_mult (int): Number of hyper-connection branches.

    Returns:
        V41Carry: The initial carry selecting branch 0.
    """
    pre_mix = HcPre.identity_pre_mix(hidden_states, hc_mult)
    return V41Carry(pre_mix, None, None, None, None, None)


def _init_reference_buffers(module: nn.Module) -> None:
    """Build the buffers of every reference module under ``module``, children first.

    This is the buffer half of the reference ``Module.init_states``: the same traversal,
    without the parameter initializers, so the parameters a checkpoint loaded stay as they
    are. The reference modules register their buffers as placeholders and compute them in
    ``_init_self_buffers`` (the RoPE caches, the fused norm's unit scale).
    """
    for child in module.children():
        _init_reference_buffers(child)
    if isinstance(module, ReferenceModule):
        module._init_self_buffers()


class DeepSeekV41DecoderLayer(MoEDecoderLayer):
    """MoE decoder layer of DeepSeek-V4.1-Flash: V4.1 latent attention with hyper-connections at both sites,
    around XTuner's routed MoE.

    Args:
        hc_mult (int): Number of hyper-connection branches.
        v41_attention_config (Attention.Config): Config of this layer's V4.1 attention.
        hc_attn_pre_config (HcPre.Config): Hyper-connection of the attention site.
        hc_ffn_pre_config (HcPre.Config): Hyper-connection of the feed-forward site.
        hc_post_config (HcPost.Config): Residual write-back of both sites.
        engram_config (Engram.Config | None): The layer's Engram, when it has one.

    The three hyper-connection configs and the attention config are built by the
    model, with the configured overrides already applied.
    """

    def __init__(
        self,
        *,
        hc_mult: int,
        v41_attention_config: "Attention.Config",
        hc_attn_pre_config: "HcPre.Config",
        hc_ffn_pre_config: "HcPre.Config",
        hc_post_config: "HcPost.Config",
        engram_config: "Engram.Config | None" = None,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.hc_mult = hc_mult
        self.hc_attn_pre = hc_attn_pre_config.build()
        self.hc_ffn_pre = hc_ffn_pre_config.build()
        self.hc_post = hc_post_config.build()
        self.v41_attention = v41_attention_config.build()
        # The fused stack's inner-attention config carries this geometry's metadata builder
        # (``build_attention_metadata``); the eager stack has none, and the layer then builds
        # the reference's plain metadata.
        self._metadata_builder = getattr(v41_attention_config.inner_attention, "build_attention_metadata", None)
        # The reference layer runs Engram before its attention site; a layer without one
        # holds no module for it.
        self.engram: Engram | None = engram_config.build() if engram_config is not None else None
        # XTuner's weight initialization calls ``init_weights`` on a module that has one and
        # holds it responsible for its whole subtree. The reference ``init_states`` is that
        # for the copied modules: it runs their own initializers and builds their buffers.
        for module in (self.hc_attn_pre, self.hc_ffn_pre, self.v41_attention):
            module.init_weights = module.init_states
        if self.engram is not None:
            # The table and the gate each own their parameters, so each is initialized
            # and registered as its own module.
            self.engram.table.init_weights = self.engram.table.init_states
            self.engram.gate.init_weights = self.engram.gate.init_states
        # The reference keeps the hyper-connection and sink parameters in fp32 (their
        # initializers and the Sinkhorn iterations are not defined for bf16). XTuner keeps a
        # parameter in fp32 through the precision policy's declaration, set here per instance.
        for module in (self.hc_attn_pre, self.hc_ffn_pre):
            module.fp32_param_names = ("hc_fn", "hc_base", "hc_scale")
        self.v41_attention.fp32_param_names = ("attn_sink",)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        seq_ctx=None,
        carry: V41Carry | list[V41Carry] | None = None,
        **kwargs,
    ) -> dict:
        """Run the layer and return its output with the outgoing carry.

        Args:
            hidden_states (torch.Tensor | list[torch.Tensor]): Residual branches
                ``[B, S, hc_mult, D]``, or one tensor per intra-layer micro-batch.
            position_embeddings: Position embeddings, unused by the V4.1 attention.
            seq_ctx (SequenceContext | list[SequenceContext]): The sequence context of this
                micro-batch, or one per micro-batch.
            carry (V41Carry | list[V41Carry] | None): The mix and attention state from the
                previous layer, per micro-batch; the identity mix when the stack hands none.
            **kwargs: Other keyword arguments of :class:`MoEDecoderLayer.forward`.

        Returns:
            dict: The :class:`MoEDecoderLayer` output, plus ``"v41_carry"``: one carry, or
                one per micro-batch.
        """
        if isinstance(hidden_states, list):
            micro_batches = hidden_states
            carries = list(carry) if carry is not None else None
        else:
            micro_batches = [hidden_states]
            carries = [carry] if carry is not None else None
        if carries is None:
            carries = [identity_carry(micro_batch, self.hc_mult) for micro_batch in micro_batches]
        # A new list per forward: the micro-batches consume it as they run, and the
        # checkpoint replay re-runs this forward on the saved ``carry`` argument.
        _CARRY_IN.set(carries)
        _CARRY_OUT.set([])
        return super().forward(
            hidden_states,
            position_embeddings=position_embeddings,
            seq_ctx=seq_ctx,
            **kwargs,
        )

    def _build_output(self, *, hidden_states, router_results, attn_outputs) -> dict:
        """Extend the public output with this layer's outgoing carry.

        Args:
            hidden_states (torch.Tensor): Residual branches after the layer.
            router_results (RouterResults): The router results of this layer.
            attn_outputs (AttnOutputs): The attention outputs, empty for V4.1.

        Returns:
            dict: The public output plus ``"v41_carry"``.
        """
        output = super()._build_output(
            hidden_states=hidden_states, router_results=router_results, attn_outputs=attn_outputs
        )
        # The stack collapses the branches only after the last layer, so the layer
        # hands on the full residual stream together with the carry.
        output[CARRY_KEY] = _CARRY_OUT.get()[0]
        return output

    def _build_micro_batch_output(self, **kwargs) -> dict:
        """Extend the micro-batch output with one outgoing carry per micro-batch.

        Args:
            **kwargs: The keyword arguments of :meth:`MoEDecoderLayer._build_micro_batch_output`.

        Returns:
            dict: The public micro-batch output plus ``"v41_carry"``.
        """
        output = super()._build_micro_batch_output(**kwargs)
        output[CARRY_KEY] = _CARRY_OUT.get()
        return output

    def _pre_moe_forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        seq_ctx: "SequenceContext",
        position_embeddings,
        state,
        past_key_values=None,
        attention_kwargs=None,
    ):
        assert state.name == "TRAINING", "DeepSeek-V4.1-Flash decoder layers only support training"
        # The base layer runs its micro-batches in order, one call each.
        carry: V41Carry = _CARRY_IN.get().pop(0)

        # Engram adds its lookup to the residual stream, before the attention site reads it.
        if self.engram is not None:
            hidden_states = self.engram(hidden_states, seq_ctx.input_ids, seq_ctx.position_ids)

        # Attention site, the reference ``hc_attn_pre(x, pre_mix)`` then attention
        # then ``hc_post``: collapse with the incoming mix and emit the mix the
        # FFN site collapses with. The mix stays fp32 across layers (the carry is
        # opaque to FSDP's forward-input cast), and the fused collapse kernel
        # declares its premix operand float32; widening is a no-op for fp32 and
        # promotes the eager collapse the same way.
        residual = hidden_states
        pre_mix = carry.pre_mix.float()
        with materialized(self.hc_attn_pre, _HC_PARAMS):
            x, attn_pre, post, comb = self.hc_attn_pre(hidden_states, pre_mix)
        # The attention reads the document layout from the reference metadata, built
        # from the document-relative positions the way the reference stack builds it. The
        # fused stack builds its own metadata over the same row: this geometry's frames and
        # the AI_CPU metadata its kernels read. Under sequence parallelism the model builds
        # the rank-local map once per forward, from the gathered row; the layer reads its
        # geometry's entry.
        # The map lives on the sequence context object, not in a ContextVar: activation
        # checkpoint replay re-runs the layer forward during backward after the model's
        # forward scope has returned, and the checkpoint keeps the non-tensor kwargs
        # (including ``seq_ctx``) by reference, so the attribute survives the replay while
        # a ContextVar set around the forward does not.
        metadata_map = getattr(seq_ctx, "_v41_cp_metadata", None)
        if metadata_map is None:
            metadata_map = CP_METADATA.get()
        positions = seq_ctx.position_ids
        if metadata_map is not None:
            attention_metadata = metadata_map[self.v41_attention.attention_metadata_key]
        elif self._metadata_builder is not None:
            attention_metadata = self._metadata_builder(positions)
        else:
            attention_metadata = DeepSeekV4Metadata.from_positions(positions, self.v41_attention.compress_ratio)
        with materialized(self.v41_attention, _SINK_PARAM):
            x, cmp_k, idx_k, topk_indices, topk_scores, candidates = self.v41_attention(
                self.input_layernorm(x),
                positions,
                attention_metadata,
                cmp_k=carry.cmp_k,
                idx_k=carry.idx_k,
                topk_indices=carry.topk_indices,
                topk_scores=carry.topk_scores,
                candidates=carry.candidates,
            )
        hidden_states = self.hc_post(x, residual, post, comb)

        # FFN site, the reference ``hc_ffn_pre(x, attn_pre)``: collapse with the
        # mix the attention site emitted. The mix it emits here is the one the
        # next layer collapses with, so it becomes the outgoing carry.
        residual = hidden_states
        with materialized(self.hc_ffn_pre, _HC_PARAMS):
            x, next_pre_mix, post, comb = self.hc_ffn_pre(hidden_states, attn_pre.float())
        x = self.post_attention_layernorm(x)

        rollout_routed_experts = self._rollout_routed_experts_for_router(x, seq_ctx)
        router_results: RouterResults = self.gate(x, rollout_routed_experts)

        outgoing = V41Carry(next_pre_mix, cmp_k, idx_k, topk_indices, topk_scores, candidates)
        _CARRY_OUT.get().append(outgoing)
        payload = _V41Residual(residual, outgoing, post, comb)
        return payload, x, router_results, {}

    def _post_moe_forward(self, combined_hidden_states, residual, shared_experts_out) -> torch.Tensor:
        assert isinstance(residual, _V41Residual)
        if self.n_shared_experts > 0:
            assert shared_experts_out is not None
            combined_hidden_states = combined_hidden_states + shared_experts_out
        combined_hidden_states = combined_hidden_states * self.hidden_factor
        out = self.hc_post(combined_hidden_states, residual.streams, residual.post, residual.comb)
        return out

    @torch.no_grad()
    def init_buffers(self) -> None:
        """Build the reference modules' buffers without touching their parameters.

        A resumed run takes the parameters and the persistent buffers from its checkpoint,
        and the reference modules' derived buffers (the RoPE caches, the fused norm's unit
        scale) are rebuilt here. A fresh run builds them as part of ``init_states``.
        """
        _init_reference_buffers(self)

    @torch.no_grad()
    def init_moe_weights(self) -> None:
        """Initialize the MoE weights with the initializers of the reference layer.

        XTuner's weight initialization has given the MoE weights its default initializer,
        with the same values on every rank's shard of a weight. The reference
        ``_make_v41_moe_config`` keeps the gate projections at standard deviation 0.02 and
        scales the router weight and the down and up projections down with the layer depth.
        Its initializers are applied here to the weights themselves, as the reference
        applies them to its own: on a sharded weight (a ``DTensor``) every shard then
        draws its own values.
        """
        depth = config_builders._depth_init(self.layer_idx)
        experts = config_builders._depth_experts_init(self.layer_idx)
        depth["weight"](self.gate.weight)
        _init_fused_w1w3(
            self.experts.fused_w1w3.weight,
            experts["w1_EFD"],
            experts["w3_EFD"],
            self.experts.intermediate_size,
        )
        experts["w2_EDF"](self.experts.fused_w2.weight)
        if self.shared_experts is not None:
            config_builders._LINEAR_INIT["weight"](self.shared_experts.gate_proj.weight)
            depth["weight"](self.shared_experts.up_proj.weight)
            depth["weight"](self.shared_experts.down_proj.weight)


def _projection_runs(first_row: int, count: int, inter: int) -> Iterator[tuple[int, int, bool]]:
    """Split consecutive rows of a fused expert weight into runs of one projection.

    XTuner stores the gate and the up projection of one expert next to each other along
    the rows, ``[w1; w3]`` per expert of ``inter`` rows each.

    Args:
        first_row (int): Global row the rows start at.
        count (int): Number of consecutive rows.
        inter (int): Rows of one projection.

    Yields:
        tuple[int, int, bool]: Offset from the first row, length, and whether the run
            belongs to the gate projection.
    """
    offset = 0
    while offset < count:
        within = (first_row + offset) % (2 * inter)
        is_gate = within < inter
        length = min(count - offset, (inter if is_gate else 2 * inter) - within)
        yield offset, length, is_gate
        offset += length


def _init_fused_w1w3(
    weight: torch.Tensor,
    gate_init: Callable[[torch.Tensor], torch.Tensor | None],
    up_init: Callable[[torch.Tensor], torch.Tensor | None],
    inter: int,
) -> None:
    """Initialize the gate rows and the up rows of a fused expert weight each with its own initializer.

    Each initializer is applied to a whole weight, as the reference applies it to its own,
    and the rows then take the values of their projection. A sharded weight (a ``DTensor``)
    is written run by run: its local shard may be any subset of the rows, such as an FSDP
    shard that cuts through an expert.

    Args:
        weight (torch.Tensor): ``fused_w1w3``, ``[num_experts * 2 * inter, hidden_size]``.
        gate_init (Callable): Initializer of the gate rows, applied in place.
        up_init (Callable): Initializer of the up rows, applied in place.
        inter (int): Rows of one projection of one expert.
    """
    gate_values = torch.empty_like(weight)
    gate_init(gate_values)
    up_init(weight)
    weight_local = weight.to_local() if isinstance(weight, DTensor) else weight
    gate_local = gate_values.to_local() if isinstance(gate_values, DTensor) else gate_values
    if isinstance(weight, DTensor):
        runs = RuntimeLayout.from_dtensor(weight).owned_runs()
    else:
        runs = [
            Run(
                global_offset=(0,) * weight_local.ndim,
                sizes=tuple(weight_local.shape),
                local_start=0,
                local_size=weight_local.shape[0],
            )
        ]
    for run in runs:
        for offset, length, is_gate in _projection_runs(run.global_offset[0], run.local_size, inter):
            if not is_gate:
                continue
            start = run.local_start + offset
            weight_local[start : start + length].copy_(gate_local[start : start + length])
