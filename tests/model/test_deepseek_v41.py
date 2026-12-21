"""DeepSeek-V4.1-Flash: XTuner layers against the ported reference blocks, plus model build and training.

The reference side is the torchtitan-npu code (``DeepSeekV41TransformerBlock`` built by the
reference config builders); the XTuner side is ``DeepSeekV41DecoderLayer``, reusing the same
attention and hyper-connection modules and replacing only the routed MoE and residual wiring.
Both sides run on the same input and weights: attention and hyper-connection align to floating
point rounding, and routed experts align to bf16 grouped matmul rounding.

TestDeepSeekV41LayerAgainstReference
    test_stack_matches_reference: a three-layer stack matches the reference to expert rounding.
    test_compressed_layer_attention_matches_reference: attention, compressed KV, index keys, and selection match.
    test_router_matches_reference: routing picks the same experts in the same order with the same weights.
    test_layer_gradients_reach_attention_and_hyper_connections: every attention and hyper-connection parameter gets a gradient.

TestDeepSeekV41Model
    test_forward_backward_with_default_overrides: forward/backward with default fused operators trains every parameter.
    test_fused_write_back_is_skipped_for_other_branch_counts: falls back to the reference write-back for branch counts other than 4.
    test_meta_build_matches_config: meta build has as many layers as the config.
    test_attention_linears_take_the_config_initializer: attention linears use the reference initializer.
    test_moe_weights_take_the_reference_initializer: MoE weights use the reference depth-scaled initializer.

TestReplicatedParameters
    test_gradient_reaches_the_replicated_parameter: fp32 replicated parameters receive DTensor gradients.
    test_replicated_parameter_computes_as_a_plain_tensor: fp32 replicated parameters compute as plain tensors.

TestActivationOffloadNpuWiring
    test_gate_off_registers_no_hooks: the gate off registers no hooks.
    test_gate_on_registers_hooks_on_every_layer: the gate on registers hooks on every layer.
    test_gate_on_shadows_the_saved_tensors_window: the gate on shadows the old saved_tensors window.
    test_gate_on_rejects_return_hidden_states: the gate on rejects return_hidden_states.
"""

import socket

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate

# Install the reference package's import hook; must run before any torchtitan_npu import.
import xtuner.v1.model.moe.deepseek_v41  # noqa: F401  (installs the reference import hook)
from torchtitan_npu.models.deepseek_v4_1.mhc import HcPost, HcPre
from torchtitan_npu.models.deepseek_v4_1.model import DeepSeekV41TransformerBlock
from torchtitan_npu.override.deepseek_v4_1.mhc import AscV41HcPost

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.moe.deepseek_v41 import config_builders
from xtuner.v1.model.moe.deepseek_v41.xtuner_layer import CARRY_KEY, DeepSeekV41DecoderLayer, identity_carry
from xtuner.v1.model.moe.deepseek_v41.xtuner_model import DeepSeekV41Config, _rope_config
from xtuner.v1.module.attention.mha import MHAConfig
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.utils import default_init_weights


HIDDEN = 256
N_HEADS = 4
HEAD_DIM = 64
N_EXPERTS = 8
TOP_K = 2
INTER_DIM = 128
VOCAB = 512
SEQ_LEN = 48
HC_MULT = 2
# A window-only layer, then a compressed layer that owns the compressor and the indexer,
# then a layer that reuses what the second one produced.
COMPRESS_RATIOS = (0, 2, 2)
REFERENCE_OVERRIDES = ["torchtitan_npu.override.common.rope.workaround"]


def _init_single_rank_group() -> None:
    """Start a single-rank process group: find a free port for rendezvous instead of relying on MASTER_ADDR / MASTER_PORT."""
    if torch.distributed.is_initialized():
        return
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    torch.distributed.init_process_group(backend="hccl", world_size=1, rank=0, init_method=f"tcp://127.0.0.1:{port}")


def _attention_config(layer_idx: int):
    """The layer's attention config, as the model builds it: its RoPE, then the overrides."""
    from torchtitan.config.override import OverrideConfig, apply_overrides

    is_source = layer_idx == 1
    rope = _rope_config(10000.0, scaling="none", dim=16, max_seq_len=4096)
    if COMPRESS_RATIOS[layer_idx] > 0:
        rope = _rope_yarn()
    config = config_builders._make_v41_attn_config(
        dim=HIDDEN,
        n_heads=N_HEADS,
        head_dim=HEAD_DIM,
        rope_head_dim=16,
        q_lora_rank=64,
        o_lora_rank=32,
        n_groups=2,
        compress_ratio=COMPRESS_RATIOS[layer_idx],
        window_size=8,
        norm_eps=1e-6,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=4,
        rope=rope,
        owns_compressor=is_source,
        owns_indexer=is_source,
        source_key=is_source,
        external_key=False,
        is_candidate_source=False,
        uses_candidates=False,
        candidate_topk_blocks=4,
        candidate_block_size=config_builders.CANDIDATE_BLOCK_SIZE,
        layer_id=layer_idx,
        index_source_layers=(1,),
    )
    apply_overrides(OverrideConfig(imports=list(REFERENCE_OVERRIDES)), config)
    return config


def _rope_yarn():
    return _rope_config(
        160000.0,
        scaling="yarn",
        dim=16,
        max_seq_len=4096,
        rope_factor=1.0,
        beta_fast=32.0,
        beta_slow=1.0,
        original_seq_len=65536,
    )


def _build_reference_blocks(device: str):
    from torchtitan.models.common import RMSNorm

    blocks = []
    for layer_idx in range(len(COMPRESS_RATIOS)):
        hyper = dict(
            hc_mult=HC_MULT,
            dim=HIDDEN,
            sinkhorn_iters=5,
            hc_eps=1e-6,
            norm_eps=1e-6,
            param_init=config_builders._HC_PARAM_INIT,
        )
        norm = RMSNorm.Config(normalized_shape=HIDDEN, eps=1e-6, param_init=config_builders._NORM_INIT)
        config = DeepSeekV41TransformerBlock.Config(
            attention=_attention_config(layer_idx),
            attention_norm=norm,
            ffn_norm=norm,
            moe=config_builders._make_v41_moe_config(
                layer_id=layer_idx,
                dim=HIDDEN,
                moe_inter_dim=INTER_DIM,
                num_experts=N_EXPERTS,
                num_shared_experts=1,
                top_k=TOP_K,
                route_scale=1.5,
                route_norm=True,
                load_balance_coeff=1e-3,
                moe_comm_backend="standard",
                non_blocking_capacity_factor=None,
                vision_enabled=False,
            ),
            hc_attn_pre=HcPre.Config(**hyper),
            hc_ffn_pre=HcPre.Config(**hyper),
            hc_post=HcPost.Config(),
        )
        block = config.build()
        block.to(device)
        block.init_states()
        blocks.append(block)
    return blocks


def _build_xtuner_layers(device: str):
    layers = []
    for layer_idx in range(len(COMPRESS_RATIOS)):
        hyper = dict(
            hc_mult=HC_MULT,
            dim=HIDDEN,
            sinkhorn_iters=5,
            hc_eps=1e-6,
            norm_eps=1e-6,
            param_init=config_builders._HC_PARAM_INIT,
        )
        layer = DeepSeekV41DecoderLayer(
            hc_mult=HC_MULT,
            v41_attention_config=_attention_config(layer_idx),
            hc_attn_pre_config=HcPre.Config(**hyper),
            hc_ffn_pre_config=HcPre.Config(**hyper),
            hc_post_config=HcPost.Config(),
            hidden_size=HIDDEN,
            intermediate_size=INTER_DIM,
            hidden_act="silu",
            attention_config=MHAConfig(num_attention_heads=N_HEADS, num_key_value_heads=1, head_dim=HEAD_DIM),
            moe_intermediate_size=INTER_DIM,
            n_routed_experts=N_EXPERTS,
            n_shared_experts=1,
            with_shared_expert_gate=False,
            num_experts_per_tok=TOP_K,
            router_config=NoAuxRouterConfig(
                scoring_func="sqrtsoftplus",
                router_scaling_factor=1.5,
                norm_topk_prob=True,
                n_group=1,
                topk_group=1,
            ),
            router_compute_dtype="float32",
            router_projection_block_size=0,
            moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu", clip_limit=10.0),
            hidden_factor=1.0,
            float8_cfg=None,
            layer_idx=layer_idx,
            dispatcher=None,
            ep_mesh=None,
            expert_tp_mesh=None,
            ep_tp_mesh=None,
        )
        layer.to(device)
        # The trainer initializes a layer by traversing it (``BaseModel.init_weights``), and
        # the MoE model then zeroes the router's correction buffer (``MoE.init_weights``).
        # Without that the buffer keeps whatever ``torch.empty`` returned, and its values
        # pick the experts instead of the scores.
        default_init_weights(layer)
        layer.gate.router.e_score_correction_bias.zero_()
        for module in (layer.hc_attn_pre, layer.hc_ffn_pre, layer.v41_attention):
            module.float()
        layers.append(layer)
    return layers


def _copy_weights(xtuner_layer, reference_block):
    """Give the XTuner layer the reference block's weights.

    The attention and hyper-connection parameters share names up to the module name.
    The experts differ in layout: XTuner fuses the per-expert weights.
    """
    xtuner = dict(xtuner_layer.named_parameters())
    reference = dict(reference_block.named_parameters())
    with torch.no_grad():
        for name, tensor in reference.items():
            if name.startswith("attention."):
                xtuner[f"v41_attention.{name[len('attention.') :]}"].copy_(tensor)
            elif name.startswith("hc_"):
                xtuner[name].copy_(tensor)
        pairs = {
            "input_layernorm.weight": "attention_norm.weight",
            "post_attention_layernorm.weight": "ffn_norm.weight",
            "gate.weight": "moe.router.gate.weight",
            "shared_experts.gate_proj.weight": "moe.shared_experts.w1.weight",
            "shared_experts.up_proj.weight": "moe.shared_experts.w3.weight",
            "shared_experts.down_proj.weight": "moe.shared_experts.w2.weight",
        }
        for xtuner_name, reference_name in pairs.items():
            xtuner[xtuner_name].copy_(reference[reference_name])
        experts = reference_block.moe.routed_experts.inner_experts
        w1, w3 = experts.w1_EFD, experts.w3_EFD
        # XTuner fuses the projections of one expert next to each other: [w1; w3] per expert.
        fused = torch.cat([w1, w3], dim=1).reshape(2 * N_EXPERTS * INTER_DIM, HIDDEN)
        xtuner["experts.fused_w1w3.weight"].copy_(fused)
        xtuner["experts.fused_w2.weight"].copy_(experts.w2_EDF.reshape(N_EXPERTS * HIDDEN, INTER_DIM))


def _stack_input(device: str, seed: int = 0):
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(1, SEQ_LEN, HC_MULT, HIDDEN, generator=generator, device=device) * 0.5


def _reference_stack(blocks, tokens, positions, streams):
    from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata

    pre_mix = HcPre.identity_pre_mix(streams, HC_MULT)
    carry = dict(cmp_k=None, idx_k=None, topk_indices=None, topk_scores=None, candidates=None)
    for layer_idx, block in enumerate(blocks):
        metadata = DeepSeekV4Metadata.from_positions(positions, COMPRESS_RATIOS[layer_idx])
        streams, pre_mix, *carry_values = block(
            streams, tokens, metadata, positions, pre_mix=pre_mix, **carry
        )
        carry = dict(zip(("cmp_k", "idx_k", "topk_indices", "topk_scores", "candidates"), carry_values))
    return streams, pre_mix


def _xtuner_stack(layers, tokens, positions, streams, device: str):
    cu_seqlens = torch.tensor([0, SEQ_LEN], dtype=torch.int32, device=device)
    seq_ctx = SequenceContext(
        input_ids=tokens,
        cu_seq_lens_q=cu_seqlens,
        cu_seq_lens_k=cu_seqlens,
        max_length_q=SEQ_LEN,
        max_length_k=SEQ_LEN,
        device=device,
    )
    carry = identity_carry(streams, HC_MULT)
    for layer in layers:
        output = layer(
            streams, position_embeddings=(positions, torch.zeros(1, device=device)), seq_ctx=seq_ctx, carry=carry
        )
        streams, carry = output["hidden_states"], output[CARRY_KEY]
    return streams, carry.pre_mix


def _max_diff(reference: torch.Tensor, other: torch.Tensor) -> float:
    return float((reference.float() - other.float()).abs().max())


@pytest.mark.gpu
class TestDeepSeekV41LayerAgainstReference:
    # The XTuner layer runs the same math as the reference block.

    @pytest.fixture(autouse=True)
    def setup_stack(self):
        # Build both stacks on the same device and share the reference weights.
        from torchtitan_npu.models.deepseek_v4.indexer_loss import IndexerLoss  # noqa: F401
        from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss

        _init_single_rank_group()
        if torch.npu.is_available():
            torch.npu.set_device(0)
        self.device = self.xtuner_device()
        self.tokens = torch.randint(0, VOCAB, (1, SEQ_LEN), device=self.device)
        self.positions = torch.arange(SEQ_LEN, device=self.device).unsqueeze(0)
        self.reference_blocks = _build_reference_blocks(self.device)
        self.xtuner_layers = _build_xtuner_layers(self.device)
        for layer, block in zip(self.xtuner_layers, self.reference_blocks):
            _copy_weights(layer, block)
        # The indexer is trained by a loss the reference injects on the attention output;
        # its denominator is the step's token count.
        AuxLoss.set_step_denominator(torch.tensor(SEQ_LEN, device=self.device))

    # Test device: NPU when available, otherwise CPU.
    def xtuner_device(self):
        return "npu" if torch.npu.is_available() else "cpu"

    def test_stack_matches_reference(self):
        # The three-layer stack matches the reference to expert rounding.
        reference, reference_mix = _reference_stack(
            self.reference_blocks, self.tokens, self.positions, _stack_input(self.device)
        )
        streams, pre_mix = _xtuner_stack(
            self.xtuner_layers, self.tokens, self.positions, _stack_input(self.device), self.device
        )
        # The routed experts are a bf16 grouped matmul on both sides, with different kernels.
        assert _max_diff(reference, streams) < 1e-3
        assert _max_diff(reference_mix, pre_mix) < 1e-5

    def test_compressed_layer_attention_matches_reference(self):
        # Attention, compressed KV, index keys, and selection match to floating point rounding.
        from torchtitan_npu.models.deepseek_v4.metadata import DeepSeekV4Metadata

        block, layer = self.reference_blocks[1], self.xtuner_layers[1]
        streams = _stack_input(self.device)
        metadata = DeepSeekV4Metadata.from_positions(self.positions, COMPRESS_RATIOS[1])
        collapsed, _, _, _ = block.hc_attn_pre(streams, HcPre.identity_pre_mix(streams, HC_MULT))
        reference = block.attention(
            block.attention_norm(collapsed), self.positions, metadata,
            cmp_k=None, idx_k=None, topk_indices=None, topk_scores=None, candidates=None,
        )
        streams_x = _stack_input(self.device)
        carry = identity_carry(streams_x, HC_MULT)
        collapsed_x, _, _, _ = layer.hc_attn_pre(streams_x, carry.pre_mix)
        other = layer.v41_attention(
            layer.input_layernorm(collapsed_x), self.positions, metadata,
            cmp_k=None, idx_k=None, topk_indices=None, topk_scores=None, candidates=None,
        )
        assert _max_diff(reference[0], other[0]) < 1e-5
        assert _max_diff(reference[1], other[1]) < 1e-5
        assert _max_diff(reference[2], other[2]) < 1e-5
        same_selection = (torch.sort(reference[3], -1).values == torch.sort(other[3], -1).values).all(-1)
        assert bool(same_selection.all())
        assert reference[5] is None and other[5] is None

    def test_router_matches_reference(self):
        # Routing picks the same experts, same order, same weights.
        block, layer = self.reference_blocks[0], self.xtuner_layers[0]
        hidden = torch.randn(SEQ_LEN, HIDDEN, device=self.device)
        reference_weights, reference_ids, _ = block.moe.router(hidden)
        router = layer.gate(hidden.unsqueeze(0))
        assert bool((reference_ids == router["topk_ids"]).all())
        assert _max_diff(reference_weights, router["topk_weights"]) < 1e-5

    def test_layer_gradients_reach_attention_and_hyper_connections(self):
        # Every attention and hyper-connection parameter receives a gradient.
        layer = self.xtuner_layers[1]
        cu_seqlens = torch.tensor([0, SEQ_LEN], dtype=torch.int32, device=self.device)
        seq_ctx = SequenceContext(
            input_ids=self.tokens,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=SEQ_LEN,
            max_length_k=SEQ_LEN,
            device=self.device,
        )
        streams = _stack_input(self.device).requires_grad_(True)
        output = layer(
            streams, position_embeddings=(self.positions, torch.zeros(1, device=self.device)),
            seq_ctx=seq_ctx, carry=identity_carry(streams, HC_MULT),
        )
        output["hidden_states"].float().pow(2).sum().backward()
        for name, param in layer.named_parameters():
            if name.startswith(("v41_attention.", "hc_")):
                assert param.grad is not None, name
                assert bool(torch.isfinite(param.grad).all()), name
        assert streams.grad is not None and bool(torch.isfinite(streams.grad).all())


def _model_config(hc_mult: int, **overrides):
    """A small text model config, the compressed layer owning its compressor and indexer."""
    return DeepSeekV41Config(
        vocab_size=VOCAB,
        max_position_embeddings=4096,
        eos_token_id=1,
        num_hidden_layers=len(COMPRESS_RATIOS),
        hidden_size=HIDDEN,
        intermediate_size=INTER_DIM,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=N_HEADS, num_key_value_heads=1, head_dim=HEAD_DIM),
        n_routed_experts=N_EXPERTS,
        n_shared_experts=1,
        num_experts_per_tok=TOP_K,
        moe_intermediate_size=INTER_DIM,
        router=NoAuxRouterConfig(
            scoring_func="sqrtsoftplus", router_scaling_factor=1.5, norm_topk_prob=True, n_group=1, topk_group=1
        ),
        balancing_loss_cfg=None,
        moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu", clip_limit=10.0),
        rope_head_dim=16,
        q_lora_rank=64,
        o_lora_rank=32,
        o_groups=2,
        compress_ratios=list(COMPRESS_RATIOS),
        window_size=8,
        kv_source_layer_ids=[1],
        index_source_layer_ids=[1],
        candidate_source_layer_id=1,
        candidate_topk_blocks=4,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=4,
        original_seq_len=65536,
        rope_factor=1.0,
        max_seq_len=4096,
        hc_mult=hc_mult,
        hc_sinkhorn_iters=20,
        compile_cfg=False,
        **overrides,
    )


def _build_model(config, device: str):
    """Build the model the way the trainer does: on meta, materialized, initialized."""
    with torch.device("meta"):
        model = config.build()
    model._to_empty_meta(device=device)
    model.init_weights()
    # FSDP's mixed precision casts parameters for the forward, except the declared fp32 ones.
    keep_fp32 = model.precision.param_names
    for name, param in model.named_parameters():
        if param.dtype.is_floating_point and name not in keep_fp32:
            param.data = param.data.to(torch.bfloat16)
    for name, buffer in model.named_buffers():
        if buffer.is_floating_point and not model.precision.keeps_buffer(name):
            buffer.data = buffer.data.to(torch.bfloat16)
    return model


@pytest.mark.gpu
class TestDeepSeekV41Model:
    # XTuner model build, training, and running the fused operators listed in the config.

    @pytest.fixture(autouse=True)
    def setup_device(self):
        _init_single_rank_group()
        if torch.npu.is_available():
            torch.npu.set_device(0)
        self.device = "npu" if torch.npu.is_available() else "cpu"

    def _forward_backward(self, model):
        tokens = torch.randint(0, VOCAB, (1, SEQ_LEN), device=self.device)
        cu_seqlens = torch.tensor([0, SEQ_LEN], dtype=torch.int32, device=self.device)
        seq_ctx = SequenceContext(
            input_ids=tokens,
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=SEQ_LEN,
            max_length_k=SEQ_LEN,
            device=self.device,
        )
        model.pre_micro_batch_forward([{"seq_ctx": seq_ctx}])
        output = model(seq_ctx, None)
        output.logits.float().pow(2).sum().backward()
        return output

    def test_forward_backward_with_default_overrides(self):
        # Forward/backward with default fused operators trains every parameter.
        model = _build_model(_model_config(hc_mult=4), self.device)
        hyper = model.layers["1"]
        # The operators the config lists are the ones built. The write-back is the config's
        # fused entry, the reference operator or its token-chunked form.
        assert type(hyper.v41_attention.q_norm).__name__ == "AscRMSNorm"
        assert type(hyper.v41_attention.rope).__name__ == "AscComplexRoPE"
        assert isinstance(hyper.hc_post, AscV41HcPost)
        output = self._forward_backward(model)
        assert bool(torch.isfinite(output.logits).all())
        parameters = dict(model.named_parameters())
        missing = [name for name, param in parameters.items() if param.grad is None]
        assert not missing, missing
        assert all(bool(torch.isfinite(param.grad).all()) for param in parameters.values())

    def test_fused_write_back_is_skipped_for_other_branch_counts(self):
        # The write-back operator is built for 4 branches; other branch counts fall back to the reference implementation.
        model = _build_model(_model_config(hc_mult=2), self.device)
        assert type(model.layers["1"].hc_post).__name__ == "HcPost"
        assert type(model.layers["1"].v41_attention.q_norm).__name__ == "AscRMSNorm"
        output = self._forward_backward(model)
        assert bool(torch.isfinite(output.logits).all())

    def test_meta_build_matches_config(self):
        # Meta build: one layer per config entry.
        with torch.device("meta"):
            model = _model_config(hc_mult=4).build()
        assert len(model.layers) == len(COMPRESS_RATIOS)
        assert sum(param.numel() for param in model.parameters()) > 0

    def test_attention_linears_take_the_config_initializer(self) -> None:
        # Attention linears use the reference initializer: normal with std=0.02 and zero bias.
        # XTuner replaces the reference linears in place, which the reference init_states cannot reach; its init_weights hands the configured
        # initializer to them. nn.Linear's own init has std=1/sqrt(3*in_features), at least 0.036 here.
        with torch.device("meta"):
            model = _model_config(hc_mult=2).build()
        model._to_empty_meta(device=self.device)
        model.init_weights()
        for name, module in model.layers["1"].v41_attention.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            std = float(module.weight.detach().float().std())
            assert 0.015 < std < 0.03, (name, std)
            if module.bias is not None:
                assert float(module.bias.detach().abs().max()) == 0.0, name

    def test_moe_weights_take_the_reference_initializer(self) -> None:
        # MoE weights use the reference depth-scaled initializer: router/down/up scale by 1/sqrt(2*(layer+1)), gate stays 0.02.
        with torch.device("meta"):
            model = _model_config(hc_mult=2).build()
        model._to_empty_meta(device=self.device)
        model.init_weights()
        for layer_idx in (0, 2):
            layer = model.layers[str(layer_idx)]
            scale = 0.02 / (2 * (layer_idx + 1)) ** 0.5
            expected = {
                "gate.weight": scale,
                "experts.fused_w2.weight": scale,
                "shared_experts.up_proj.weight": scale,
                "shared_experts.down_proj.weight": scale,
                "shared_experts.gate_proj.weight": 0.02,
            }
            for name, std in expected.items():
                value = float(dict(layer.named_parameters())[name].detach().float().std())
                assert 0.8 * std < value < 1.25 * std, (layer_idx, name, value, std)
            # The fused weight holds the gate rows and the up rows of every expert.
            fused = dict(layer.named_parameters())["experts.fused_w1w3.weight"].detach().float()
            inter = layer.experts.intermediate_size
            rows = fused.view(N_EXPERTS, 2, inter, -1)
            gate = rows[:, 0].std().item()
            up = rows[:, 1].std().item()
            assert 0.8 * 0.02 < gate < 1.25 * 0.02, (layer_idx, "w1", gate)
            assert 0.8 * scale < up < 1.25 * scale, (layer_idx, "w3", up, scale)


class TestReplicatedParameters:
    """How XTuner FSDP keeps hyper-connection and sink parameters.

    XTuner excludes these parameters from the sharded groups and keeps each of them
    replicated in fp32, which still makes it a ``DTensor``. The reference modules
    compute with them as plain tensors.
    """

    @pytest.fixture(autouse=True)
    def setup_device(self):
        _init_single_rank_group()
        if torch.npu.is_available():
            torch.npu.set_device(0)
        self.device = "npu" if torch.npu.is_available() else "cpu"
        self.mesh = init_device_mesh(self.device, (1,))
        from torchtitan_npu.patches.torchtitan.models.common.aux_loss import AuxLoss

        AuxLoss.set_step_denominator(torch.tensor(SEQ_LEN, device=self.device))

    def _layer(self) -> DeepSeekV41DecoderLayer:
        # The compressed layer and the reference block whose weights it loads.
        reference = _build_reference_blocks(self.device)[1]
        layer = _build_xtuner_layers(self.device)[1]
        _copy_weights(layer, reference)
        return layer

    def _as_replicated(self, layer: DeepSeekV41DecoderLayer, keep: tuple[str, ...]) -> None:
        # Replace the fixed parameters with full DTensor replicas.
        parameters = dict(layer.named_parameters())
        for name in keep:
            module_name, _, parameter = name.rpartition(".")
            module = layer.get_submodule(module_name) if module_name else layer
            local = parameters[name].detach()
            module._parameters[parameter] = nn.Parameter(DTensor.from_local(local, self.mesh, [Replicate()]))
        assert all(isinstance(dict(layer.named_parameters())[name], DTensor) for name in keep), keep[0]

    def _run(self, layer):
        cu = torch.tensor([0, SEQ_LEN], dtype=torch.int32, device=self.device)
        seq_ctx = SequenceContext(
            input_ids=torch.randint(0, VOCAB, (1, SEQ_LEN), device=self.device),
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=SEQ_LEN,
            max_length_k=SEQ_LEN,
            device=self.device,
        )
        streams = _stack_input(self.device).requires_grad_(True)
        output = layer(
            streams,
            position_embeddings=(torch.arange(SEQ_LEN, device=self.device)[None], torch.zeros(1, device=self.device)),
            seq_ctx=seq_ctx,
            carry=identity_carry(streams, HC_MULT),
        )
        output["hidden_states"].float().pow(2).sum().backward()
        return output["hidden_states"].detach(), streams.grad

    @pytest.mark.parametrize("keep", [("hc_attn_pre.hc_fn",), ("v41_attention.attn_sink",)])
    def test_gradient_reaches_the_replicated_parameter(self, keep):
        # fp32 replicated parameters receive DTensor gradients, reduced across ranks by XTuner.
        layer = self._layer()
        self._as_replicated(layer, keep)
        self._run(layer)
        parameter = dict(layer.named_parameters())[keep[0]]
        assert parameter.grad is not None and isinstance(parameter.grad, DTensor)
        assert bool(torch.isfinite(parameter.grad.to_local()).all())

    @pytest.mark.parametrize("keep", [("hc_attn_pre.hc_fn",), ("v41_attention.attn_sink",)])
    def test_replicated_parameter_computes_as_a_plain_tensor(self, keep):
        # Outputs and input gradients match the plain-tensor path (to recompute noise level).
        layer = self._layer()
        hidden_a, grad_a = self._run(layer)
        hidden_b, grad_b = self._run(layer)  # same path again: the noise floor
        noise = max(float((hidden_a - hidden_b).abs().max()), float((grad_a - grad_b).abs().max()))
        for parameter in layer.parameters():
            parameter.grad = None
        self._as_replicated(layer, keep)
        hidden_c, grad_c = self._run(layer)
        diff = max(float((hidden_c - hidden_a).abs().max()), float((grad_c - grad_a).abs().max()))
        assert diff <= max(noise, 1e-5) * 1.01


class TestActivationOffloadNpuWiring:
    # NPU activation offload gate: hooks are registered on every layer or on none.

    def test_gate_off_registers_no_hooks(self, monkeypatch: pytest.MonkeyPatch):
        # With the gate off no layer registers hooks.
        monkeypatch.delenv("XTUNER_ACTIVATION_OFFLOAD_NPU", raising=False)
        with torch.device("meta"):
            model = _model_config(hc_mult=2).build()
        from xtuner.v1.utils.activation_offload_npu import _has_offload_hooks

        assert not any(_has_offload_hooks(layer) for layer in model.layers.values())

    def test_gate_on_registers_hooks_on_every_layer(self, monkeypatch: pytest.MonkeyPatch):
        # With the gate on every layer registers hooks.
        monkeypatch.setenv("XTUNER_ACTIVATION_OFFLOAD_NPU", "1")
        with torch.device("meta"):
            model = _model_config(hc_mult=2).build()
        from xtuner.v1.utils.activation_offload_npu import _has_offload_hooks

        registered = [_has_offload_hooks(layer) for layer in model.layers.values()]
        assert all(registered), registered

    def test_gate_on_shadows_the_saved_tensors_window(self, monkeypatch: pytest.MonkeyPatch):
        # With the gate on the old saved_tensors window no longer captures floating point tensors.
        import contextlib

        from xtuner.v1.utils.activation_offload_npu import make_activation_offload_npu_ctx

        monkeypatch.setenv("XTUNER_ACTIVATION_OFFLOAD_NPU", "1")
        with torch.device("meta"):
            model = _model_config(hc_mult=2).build()
        assert model._saved_tensors_offload_ctx.__name__ == "_ctx"

        seen: dict[str, list] = {}

        def original(block_idx: int, tensors: list) -> contextlib.AbstractContextManager:
            seen["tensors"] = tensors
            return contextlib.nullcontext()

        shadow = make_activation_offload_npu_ctx(original)
        embedding = torch.zeros(2, 3)
        router_ids = torch.zeros(1, dtype=torch.int64)
        with shadow(0, [embedding, router_ids]):
            pass
        assert seen["tensors"] == [router_ids]

    def test_gate_on_rejects_return_hidden_states(self, monkeypatch: pytest.MonkeyPatch):
        # With the gate on return_hidden_states is rejected.
        monkeypatch.setenv("XTUNER_ACTIVATION_OFFLOAD_NPU", "1")
        with pytest.raises(RuntimeError, match="XTUNER_ACTIVATION_OFFLOAD_NPU"):
            with torch.device("meta"):
                _model_config(hc_mult=2, return_hidden_states=True).build()
