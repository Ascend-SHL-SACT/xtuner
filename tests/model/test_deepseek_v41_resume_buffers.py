"""DeepSeek-V4.1 resume: ``init_buffers`` rebuilds reference-derived buffers without re-initializing weights.

The reference modules (``torchtitan_npu.models.deepseek_v4_1``) register buffers such as the
RoPE cache as placeholders that the reference ``Module.init_states`` computes. On resume the
parameters come from the checkpoint, so the model only needs to rebuild those derived buffers.
This file verifies the public behavior of ``DeepSeekV41.init_buffers`` in a pure CPU process.

Pure-CPU note: the running process must not expose an accelerator
(``ASCEND_RT_VISIBLE_DEVICES=""``), otherwise ``get_device()`` latches to ``npu`` and model
construction and operators land on the NPU. On the CPU path two external torch capability
gaps are stubbed by fixtures in this file (without replacing project modules):
``torch.cuda.Stream`` cannot be constructed without CUDA (``MoE.__init__`` creates an offload
stream), and the CPU implementation of ``torch.histc`` does not accept integer input
(NaiveDispatcher uses it to count tokens per expert).

TestDeepSeekV41InitBuffers:
    test_uninitialized_resumed_model_cannot_run
    test_init_buffers_matches_fresh_buffers_and_logits
    test_init_buffers_leaves_parameters_bitwise_unchanged
    test_init_buffers_is_idempotent
    test_gradients_match_fresh_after_init_buffers

TestDefaultInitBuffers:
    test_models_without_override_keep_the_base_noop
    test_base_noop_changes_nothing_on_a_tiny_model
"""

import pytest
import torch

# Install the reference package's import hook; must run before any torchtitan_npu import.
import xtuner.v1.model.moe.deepseek_v41  # noqa: F401
from xtuner.v1.model import Qwen3DenseConfig
from xtuner.v1.model.base import BaseModel
from xtuner.v1.model.compose.base import BaseComposeModel
from xtuner.v1.model.dense.dense import Dense
from xtuner.v1.model.moe.deepseek_v41.xtuner_model import DeepSeekV41
from xtuner.v1.model.moe.moe import MoE
from xtuner.v1.module.attention.mha import MHAConfig
from xtuner.v1.utils.device import get_device

from .test_deepseek_v41 import (
    SEQ_LEN,
    VOCAB,
    _build_model,
    _model_config,
)


# Pure CPU test: when an NPU is visible, ``get_device()`` latches to npu and model construction/ops land on the accelerator.
pytestmark = pytest.mark.skipif(
    get_device() != "cpu",
    reason="Pure CPU regression test: run in a process with no visible accelerator (ASCEND_RT_VISIBLE_DEVICES='').",
)

# Pure-torch interleaved RoPE of the reference implementation: runs on CPU and keeps the 1-element meta-build cache placeholder.
_ROPE_WORKAROUND = ["torchtitan_npu.override.common.rope.workaround"]


class _NoOpStream:
    """Stub for ``torch.cuda.Stream()`` on CPU; the model only uses it on the offload path."""

    def __init__(self, *args, **kwargs) -> None:
        pass


@pytest.fixture(autouse=True)
def _cpu_torch_compat(monkeypatch: pytest.MonkeyPatch):
    """Fill in two external capabilities the model needs on CPU but torch CPU lacks or cannot construct."""
    monkeypatch.setattr(torch.cuda, "Stream", _NoOpStream, raising=False)
    original_histc = torch.histc

    def cpu_histc(input: torch.Tensor, bins: int = 100, min: float = 0, max: float = 0, **kwargs):
        if input.dtype in (torch.int64, torch.int32):
            # The CPU implementation of torch.histc does not support integer input; integer counts are exact in float.
            return original_histc(input.float(), bins=bins, min=min, max=max, **kwargs).to(input.dtype)
        return original_histc(input, bins=bins, min=min, max=max, **kwargs)

    monkeypatch.setattr(torch, "histc", cpu_histc)


def _emulate_mixed_precision(model: torch.nn.Module) -> None:
    """Mirror the dtype simulation of ``_build_model``: FSDP forward casts parameters and non-persistent buffers to bf16."""
    keep_fp32 = model.precision.param_names
    for name, param in model.named_parameters():
        if param.dtype.is_floating_point and name not in keep_fp32:
            param.data = param.data.to(torch.bfloat16)
    for name, buffer in model.named_buffers():
        if buffer.is_floating_point and not model.precision.keeps_buffer(name):
            buffer.data = buffer.data.to(torch.bfloat16)


def _load_resumed_model(config, fresh: DeepSeekV41) -> DeepSeekV41:
    """Build the model via the resume path: meta build -> materialize on CPU -> load fresh parameters and persistent buffers."""
    with torch.device("meta"):
        model = config.build()
    model._to_empty_meta(device="cpu")
    model.load_state_dict(fresh.state_dict(), strict=True)
    return model


def _seq_ctx(tokens: torch.Tensor):
    from xtuner.v1.data_proto import SequenceContext

    cu_seqlens = torch.tensor([0, SEQ_LEN], dtype=torch.int32, device="cpu")
    return SequenceContext(
        input_ids=tokens,
        cu_seq_lens_q=cu_seqlens,
        cu_seq_lens_k=cu_seqlens,
        max_length_q=SEQ_LEN,
        max_length_k=SEQ_LEN,
        device="cpu",
    )


def _forward(model: DeepSeekV41, tokens: torch.Tensor):
    seq_ctx = _seq_ctx(tokens)
    model.pre_micro_batch_forward([{"seq_ctx": seq_ctx}])
    return model(seq_ctx, None)


def _tokens() -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(0)
    return torch.randint(0, VOCAB, (1, SEQ_LEN), generator=generator)


def _buffer_snapshot(model: torch.nn.Module) -> dict[str, tuple[torch.Tensor, tuple[int, ...], torch.dtype]]:
    return {name: (buf.detach().clone(), tuple(buf.shape), buf.dtype) for name, buf in model.named_buffers()}


def _assert_buffers_equal(
    expected: dict[str, tuple[torch.Tensor, tuple[int, ...], torch.dtype]],
    actual: dict[str, tuple[torch.Tensor, tuple[int, ...], torch.dtype]],
) -> None:
    assert list(actual) == list(expected)
    for name in expected:
        expected_buf, expected_shape, expected_dtype = expected[name]
        actual_buf, actual_shape, actual_dtype = actual[name]
        assert actual_shape == expected_shape, name
        assert actual_dtype == expected_dtype, name
        assert torch.equal(actual_buf, expected_buf), name


def _assert_params_equal(
    expected: dict[str, tuple[torch.Tensor, tuple[int, ...], torch.dtype]],
    actual: dict[str, tuple[torch.Tensor, tuple[int, ...], torch.dtype]],
) -> None:
    assert list(actual) == list(expected)
    for name in expected:
        expected_param, expected_shape, expected_dtype = expected[name]
        actual_param, actual_shape, actual_dtype = actual[name]
        assert actual_shape == expected_shape, name
        assert actual_dtype == expected_dtype, name
        assert torch.equal(actual_param, expected_param), name


class TestDeepSeekV41InitBuffers:
    """Rebuilding derived buffers on a resumed model changes only buffers, not parameters; forward/backward match the fresh model."""

    def _pair(self):
        config = _model_config(hc_mult=4, overrides=_ROPE_WORKAROUND)
        fresh = _build_model(config, "cpu")
        resumed = _load_resumed_model(config, fresh)
        return config, fresh, resumed

    def test_uninitialized_resumed_model_cannot_run(self):
        # A model loaded with parameters and persistent buffers but without rebuilt derived buffers fails forward (the RoPE cache is still a 1-element placeholder),
        # After init_buffers the same input forwards and matches the fresh model logits bitwise.
        _, fresh, resumed = self._pair()
        _emulate_mixed_precision(resumed)
        tokens = _tokens()
        with pytest.raises(ValueError, match="not enough values to unpack"):
            _forward(resumed, tokens)

        resumed.init_buffers()
        fresh_logits = _forward(fresh, tokens).logits
        resumed_logits = _forward(resumed, tokens).logits
        assert torch.equal(resumed_logits, fresh_logits)

    def test_init_buffers_matches_fresh_buffers_and_logits(self):
        # After init_buffers on the resumed model, all buffers (name/shape/dtype/values) and forward logits match the fresh model bitwise.
        _, fresh, resumed = self._pair()
        resumed.init_buffers()
        _emulate_mixed_precision(resumed)

        _assert_buffers_equal(_buffer_snapshot(fresh), _buffer_snapshot(resumed))

        tokens = _tokens()
        fresh_logits = _forward(fresh, tokens).logits
        resumed_logits = _forward(resumed, tokens).logits
        assert torch.equal(resumed_logits, fresh_logits)

    def test_init_buffers_leaves_parameters_bitwise_unchanged(self):
        # init_buffers changes no parameter: names, shapes, dtypes, and bitwise values all stay unchanged.
        _, _, resumed = self._pair()
        before = {
            name: (param.detach().clone(), tuple(param.shape), param.dtype)
            for name, param in resumed.named_parameters()
        }
        resumed.init_buffers()
        after = {
            name: (param.detach().clone(), tuple(param.shape), param.dtype)
            for name, param in resumed.named_parameters()
        }
        assert before
        _assert_params_equal(before, after)

    def test_init_buffers_is_idempotent(self):
        # Calling init_buffers twice: the second call changes no parameter or buffer; forward logits match the fresh model bitwise.
        config, fresh, resumed = self._pair()
        resumed.init_buffers()
        params_once = {
            name: (param.detach().clone(), tuple(param.shape), param.dtype)
            for name, param in resumed.named_parameters()
        }
        buffers_once = _buffer_snapshot(resumed)

        resumed.init_buffers()
        params_twice = {
            name: (param.detach().clone(), tuple(param.shape), param.dtype)
            for name, param in resumed.named_parameters()
        }
        buffers_twice = _buffer_snapshot(resumed)
        _assert_params_equal(params_once, params_twice)
        _assert_buffers_equal(buffers_once, buffers_twice)

        _emulate_mixed_precision(resumed)
        tokens = _tokens()
        fresh_logits = _forward(fresh, tokens).logits
        resumed_logits = _forward(resumed, tokens).logits
        assert torch.equal(resumed_logits, fresh_logits)

    def test_gradients_match_fresh_after_init_buffers(self):
        # Backward gradients of the resumed model after init_buffers are finite and match the fresh model's gradients bitwise.
        _, fresh, resumed = self._pair()
        resumed.init_buffers()
        _emulate_mixed_precision(resumed)

        tokens = _tokens()
        fresh_out = _forward(fresh, tokens)
        fresh_out.logits.float().pow(2).sum().backward()
        resumed_out = _forward(resumed, tokens)
        resumed_out.logits.float().pow(2).sum().backward()

        fresh_params = dict(fresh.named_parameters())
        resumed_params = dict(resumed.named_parameters())
        assert list(resumed_params) == list(fresh_params)
        for name, param in resumed_params.items():
            assert param.grad is not None, name
            assert bool(torch.isfinite(param.grad).all()), name
            fresh_grad = fresh_params[name].grad
            assert fresh_grad is not None, name
            assert torch.equal(param.grad, fresh_grad), name


class TestDefaultInitBuffers:
    """BaseModel.init_buffers is a no-op by default: model classes that do not override it inherit nothing; calling it changes no tensor."""

    def test_models_without_override_keep_the_base_noop(self):
        # Model classes that do not override init_buffers inherit BaseModel's no-op; DeepSeekV41 and Compose override it.
        assert MoE.init_buffers is BaseModel.init_buffers
        assert Dense.init_buffers is BaseModel.init_buffers
        assert DeepSeekV41.init_buffers is not BaseModel.init_buffers
        assert BaseComposeModel.init_buffers is not BaseModel.init_buffers

    def test_base_noop_changes_nothing_on_a_tiny_model(self):
        # Calling init_buffers on the tiny model with the inherited no-op raises nothing and leaves parameter and buffer shapes/dtypes/objects unchanged.
        config = Qwen3DenseConfig(
            vocab_size=64,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            num_hidden_layers=1,
            hidden_size=32,
            intermediate_size=64,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            hidden_act="silu",
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=16),
            tie_word_embeddings=False,
        )
        with torch.device("meta"):
            model = config.build()
        params_before = {
            name: (param.shape, param.dtype, param.device, id(param)) for name, param in model.named_parameters()
        }
        buffers_before = {name: (buf.shape, buf.dtype, buf.device, id(buf)) for name, buf in model.named_buffers()}

        model.init_buffers()

        params_after = {
            name: (param.shape, param.dtype, param.device, id(param)) for name, param in model.named_parameters()
        }
        buffers_after = {name: (buf.shape, buf.dtype, buf.device, id(buf)) for name, buf in model.named_buffers()}
        assert params_after == params_before
        assert buffers_after == buffers_before
