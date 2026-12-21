"""DeepSeek-V4.1-Flash config: context limits, HF key mapping, model-path detection and example defaults.

TestDeepSeekV41ConfigMaxSeqLen
    test_from_hf_uses_bounded_default_max_seq_len: from_hf keeps the bounded default instead of the full context.
    test_from_hf_accepts_explicit_max_seq_len: from_hf uses the caller-provided RoPE cache length.
    test_from_hf_and_flash30b_default_engram_off: config classes drop unwired Engram layers by default.
    test_flash30b_accepts_max_seq_len_within_capacity: max_seq_len at or below max_position_embeddings is accepted.
    test_flash30b_rejects_max_seq_len_beyond_capacity: max_seq_len above max_position_embeddings is rejected.
    test_non_positive_max_seq_len_is_rejected: a zero or negative max_seq_len is rejected.

TestDeepSeekV41HfKeyMapping
    test_top_level_and_layer_norm_keys: embed/lm_head/norm and the layer norms map to official names.
    test_shared_expert_router_and_bias_keys: shared experts, gate and router bias map to ffn.* keys.
    test_fused_expert_keys_expand_per_expert_and_projection: fused_w1w3 / fused_w2 expand in row order.
    test_hyper_connection_keys_map_to_layer_hc_names: hc_*_pre parameters drop the _pre suffix.
    test_v41_attention_keys_map_under_attn: v41_attention.* including compressor/indexer maps under attn.
    test_every_state_dict_key_maps_to_an_official_key: meta state_dict keys map without identity fallback.
    test_unmapped_key_is_rejected: an unknown parameter name raises instead of falling back to identity.
    test_tied_lm_head_maps_to_embed: with tie_word_embeddings the lm_head key maps to embed.

TestIsHfModelPath
    test_deepseek_v41_model_dir_is_recognized: a config.json with model_type deepseek_v41 is recognized.
    test_deepseek_v41_real_path_is_recognized: the real model directory is recognized if available.
    test_unrelated_directory_is_not_recognized: a non-HF directory returns (False, error).

TestDeepSeekV41ExampleConfig
    test_example_config_default_max_seq_len_and_engram_off: example sizes max_seq_len to the packing max and drops engram.
    test_example_config_engram_on_keeps_engram_layers: ENGRAM=1 keeps the config's engram layer ids.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

import xtuner.v1.model.moe.deepseek_v41  # noqa: F401  (installs the reference import hook)
from xtuner.v1.model.moe.deepseek_v41.xtuner_model import (
    DeepSeekV41,
    DeepSeekV41Config,
    DeepSeekV41Flash30BConfig,
)
from xtuner.v1.utils.misc import is_hf_model_path


DEEPSEEK_V41_PATH = os.environ.get("DEEPSEEK_V41_PATH")


class _DummyStream:
    """Stand-in for ``torch.cuda.Stream`` on a CPU-only host (MoE.__init__ allocates one)."""

    def __init__(self, *args, **kwargs):
        pass


def _tiny_config(**overrides) -> DeepSeekV41Config:
    from xtuner.v1.module.attention.mha import MHAConfig
    from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig
    from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig

    params = dict(
        vocab_size=64,
        max_position_embeddings=4096,
        eos_token_id=1,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=16,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=2, num_key_value_heads=1, head_dim=8),
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        router=NoAuxRouterConfig(
            scoring_func="sqrtsoftplus", router_scaling_factor=1.5, norm_topk_prob=True, n_group=1, topk_group=1
        ),
        balancing_loss_cfg=None,
        moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu", clip_limit=10.0),
        rope_head_dim=4,
        q_lora_rank=8,
        o_lora_rank=8,
        o_groups=1,
        compress_ratios=[0, 2],
        window_size=4,
        kv_source_layer_ids=[1],
        index_source_layer_ids=[1],
        candidate_source_layer_id=1,
        candidate_topk_blocks=2,
        index_n_heads=1,
        index_head_dim=4,
        index_topk=2,
        original_seq_len=128,
        rope_factor=1.0,
        max_seq_len=4096,
        hc_mult=2,
        hc_sinkhorn_iters=20,
        compile_cfg=False,
        engram_layer_ids=[],
        engram_num_embeddings=[],
    )
    params.update(overrides)
    return DeepSeekV41Config(**params)


class TestDeepSeekV41ConfigMaxSeqLen:
    def test_from_hf_uses_bounded_default_max_seq_len(self):
        if DEEPSEEK_V41_PATH is None:
            pytest.skip("Set DEEPSEEK_V41_PATH to the DeepSeek-V4.1 model directory.")
        config = DeepSeekV41Config.from_hf(DEEPSEEK_V41_PATH)
        assert config.max_position_embeddings == 1048576
        assert config.max_seq_len == DeepSeekV41Config.model_fields["max_seq_len"].default
        assert config.max_seq_len < config.max_position_embeddings

    def test_from_hf_accepts_explicit_max_seq_len(self):
        if DEEPSEEK_V41_PATH is None:
            pytest.skip("Set DEEPSEEK_V41_PATH to the DeepSeek-V4.1 model directory.")
        config = DeepSeekV41Config.from_hf(DEEPSEEK_V41_PATH, max_seq_len=65536)
        assert config.max_seq_len == 65536

    def test_from_hf_and_flash30b_default_engram_off(self):
        assert DeepSeekV41Flash30BConfig().engram_layer_ids == []
        assert DeepSeekV41Flash30BConfig().engram_num_embeddings == []
        if DEEPSEEK_V41_PATH is not None:
            config = DeepSeekV41Config.from_hf(DEEPSEEK_V41_PATH)
            assert config.engram_layer_ids == []
            assert config.engram_num_embeddings == []

    def test_flash30b_accepts_max_seq_len_within_capacity(self):
        config = DeepSeekV41Flash30BConfig(max_seq_len=8192)
        assert config.max_seq_len == 8192
        at_capacity = DeepSeekV41Flash30BConfig(max_seq_len=1048576)
        assert at_capacity.max_seq_len == at_capacity.max_position_embeddings

    def test_flash30b_rejects_max_seq_len_beyond_capacity(self):
        with pytest.raises((ValidationError, ValueError)):
            DeepSeekV41Flash30BConfig(max_seq_len=1048577)

    @pytest.mark.parametrize("max_seq_len", [0, -1])
    def test_non_positive_max_seq_len_is_rejected(self, max_seq_len):
        with pytest.raises((ValidationError, ValueError)):
            _tiny_config(max_seq_len=max_seq_len)


class TestDeepSeekV41HfKeyMapping:
    @pytest.fixture(scope="class")
    def model(self):
        config = _tiny_config()
        saved = torch.cuda.Stream
        torch.cuda.Stream = _DummyStream
        try:
            with torch.device("meta"):
                return config.build()
        finally:
            torch.cuda.Stream = saved

    def test_top_level_and_layer_norm_keys(self, model):
        assert model.to_hf_key_list("embed_tokens.weight") == ["embed.weight"]
        assert model.to_hf_key_list("lm_head.weight") == ["head.weight"]
        assert model.to_hf_key_list("norm.weight") == ["norm.weight"]
        assert model.to_hf_key_list("layers.0.input_layernorm.weight") == ["layers.0.attn_norm.weight"]
        assert model.to_hf_key_list("layers.1.post_attention_layernorm.weight") == ["layers.1.ffn_norm.weight"]

    def test_shared_expert_router_and_bias_keys(self, model):
        assert model.to_hf_key_list("layers.0.shared_experts.gate_proj.weight") == [
            "layers.0.ffn.shared_experts.w1.weight"
        ]
        assert model.to_hf_key_list("layers.0.shared_experts.up_proj.weight") == [
            "layers.0.ffn.shared_experts.w3.weight"
        ]
        assert model.to_hf_key_list("layers.0.shared_experts.down_proj.weight") == [
            "layers.0.ffn.shared_experts.w2.weight"
        ]
        assert model.to_hf_key_list("layers.0.gate.weight") == ["layers.0.ffn.gate.weight"]
        assert model.to_hf_key_list("layers.0.gate.router.e_score_correction_bias") == ["layers.0.ffn.gate.bias"]

    def test_fused_expert_keys_expand_per_expert_and_projection(self, model):
        n_experts = model.config.n_routed_experts
        w1w3 = model.to_hf_key_list("layers.1.experts.fused_w1w3.weight")
        assert w1w3 == [
            f"layers.1.ffn.experts.{expert}.{proj}.weight" for expert in range(n_experts) for proj in ("w1", "w3")
        ]
        w2 = model.to_hf_key_list("layers.1.experts.fused_w2.weight")
        assert w2 == [f"layers.1.ffn.experts.{expert}.w2.weight" for expert in range(n_experts)]

    @pytest.mark.parametrize(
        ("internal", "hf"),
        [
            ("hc_attn_pre.hc_fn", "hc_attn_fn"),
            ("hc_attn_pre.hc_base", "hc_attn_base"),
            ("hc_attn_pre.hc_scale", "hc_attn_scale"),
            ("hc_ffn_pre.hc_fn", "hc_ffn_fn"),
            ("hc_ffn_pre.hc_base", "hc_ffn_base"),
            ("hc_ffn_pre.hc_scale", "hc_ffn_scale"),
        ],
    )
    def test_hyper_connection_keys_map_to_layer_hc_names(self, model, internal, hf):
        assert model.to_hf_key_list(f"layers.0.{internal}") == [f"layers.0.{hf}"]

    def test_v41_attention_keys_map_under_attn(self, model):
        assert model.to_hf_key_list("layers.0.v41_attention.attn_sink") == ["layers.0.attn.attn_sink"]
        assert model.to_hf_key_list("layers.1.v41_attention.compressor.wkv.weight") == [
            "layers.1.attn.compressor.wkv.weight"
        ]
        assert model.to_hf_key_list("layers.1.v41_attention.indexer.k_norm.weight") == [
            "layers.1.attn.indexer.k_norm.weight"
        ]

    def test_every_state_dict_key_maps_to_an_official_key(self, model):
        names = list(model.state_dict())
        assert names
        for name in names:
            keys = model.to_hf_key_list(name)
            assert keys, name
            if name != "norm.weight":
                assert keys != [name], name
            if name.endswith("e_score_correction_bias"):
                assert all(key.endswith(".gate.bias") for key in keys)

    def test_unmapped_key_is_rejected(self, model):
        with pytest.raises(ValueError, match="Unmapped DeepSeek-V4.1 parameter name"):
            model.to_hf_key_list("layers.0.unknown_module.weight")

    def test_tied_lm_head_maps_to_embed(self):
        config = _tiny_config(tie_word_embeddings=True)
        model = object.__new__(DeepSeekV41)
        model.config = config
        assert model.to_hf_key_list("lm_head.weight") == ["embed.weight"]


class TestIsHfModelPath:
    def test_deepseek_v41_model_dir_is_recognized(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
        assert is_hf_model_path(tmp_path) == (True, None)

    def test_deepseek_v41_real_path_is_recognized(self):
        if DEEPSEEK_V41_PATH is None:
            pytest.skip("Set DEEPSEEK_V41_PATH to the DeepSeek-V4.1 model directory.")
        assert is_hf_model_path(DEEPSEEK_V41_PATH) == (True, None)

    def test_unrelated_directory_is_not_recognized(self, tmp_path):
        is_hf, error = is_hf_model_path(tmp_path)
        assert is_hf is False and error is not None


@pytest.fixture(scope="module")
def example_config_outputs(tmp_path_factory):
    """Import the example config in a subprocess, then reload it with ENGRAM=1 and shorter packing."""
    if DEEPSEEK_V41_PATH is None:
        pytest.skip("Set DEEPSEEK_V41_PATH to the DeepSeek-V4.1 model directory.")
    tmp_path = tmp_path_factory.mktemp("deepseek_v41_example")
    data_path = tmp_path / "data.jsonl"
    data_path.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}) + "\n"
    )
    env = dict(os.environ)
    env.update(
        {
            "DEEPSEEK_V41_TOKENIZER_PATH": DEEPSEEK_V41_PATH,
            "ALPACA_PATH": str(data_path),
            "WORK_DIR": str(tmp_path / "work"),
            "SAMPLE_MAX_LENGTH": "4096",
            "PACK_MAX_LENGTH": "8192",
        }
    )
    env.pop("ENGRAM", None)
    script = (
        "import importlib, json, os, examples.v1.config.sft_deepseek_v41 as m\n"
        "print(json.dumps({'max_seq_len': m.model_cfg.max_seq_len, "
        "'engram_layer_ids': list(m.model_cfg.engram_layer_ids), "
        "'engram_num_embeddings': list(m.model_cfg.engram_num_embeddings)}))\n"
        "os.environ['ENGRAM'] = '1'\n"
        "os.environ['SAMPLE_MAX_LENGTH'] = '2048'\n"
        "os.environ['PACK_MAX_LENGTH'] = '4096'\n"
        "m = importlib.reload(m)\n"
        "print(json.dumps({'max_seq_len': m.model_cfg.max_seq_len, "
        "'engram_layer_ids': list(m.model_cfg.engram_layer_ids), "
        "'engram_num_embeddings': list(m.model_cfg.engram_num_embeddings)}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(lines) == 2, result.stdout
    return {"default": json.loads(lines[0]), "engram_on": json.loads(lines[1])}


class TestDeepSeekV41ExampleConfig:
    def test_example_config_default_max_seq_len_and_engram_off(self, example_config_outputs):
        assert example_config_outputs["default"]["max_seq_len"] == 8192
        assert example_config_outputs["default"]["engram_layer_ids"] == []
        assert example_config_outputs["default"]["engram_num_embeddings"] == []

    def test_example_config_engram_on_keeps_engram_layers(self, example_config_outputs):
        assert example_config_outputs["engram_on"]["max_seq_len"] == 4096
        assert example_config_outputs["engram_on"]["engram_layer_ids"]
        assert len(example_config_outputs["engram_on"]["engram_num_embeddings"]) == len(
            example_config_outputs["engram_on"]["engram_layer_ids"]
        )
