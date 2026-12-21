"""DeepSeek-V4.1 intra-layer micro-batch (``intra_layer_micro_batch > 1``) regression tests.

Intra-layer micro-batching lets one decoder layer process several equal-length micro-batches
in one call (list inputs); V4.1's cross-layer ``carry`` then becomes a per-micro-batch list.
This file verifies the public behavior on 2 NPUs with real FSDP + EP2 + all2all dispatcher
(built the same way training builds ``TrainEngine``):

TestDeepSeekV41IntraLayerMicroBatch
    test_list_forward_logits_and_loss_match_single_forwards: list forward logits match single forwards bitwise per micro-batch, and loss equals their sum.
    test_layer_output_carry_is_per_micro_batch_list_or_single: a list call outputs a ``v41_carry`` list as long as the micro-batches; a single tensor call outputs one carry; the first layer accepts ``carry=None`` on a list call.
    test_list_backward_gradients_match_separate_backwards: list backward gradients are finite; bf16 parameter gradients are within 1e-2 relative error of two separate backwards; fp32 replicated parameters match bitwise.
    test_list_forward_is_deterministic: two list forwards produce identical logits and loss.

How to run (2 ranks; torchrun provides rendezvous, no MASTER_ADDR/MASTER_PORT needed):
    ASCEND_RT_VISIBLE_DEVICES=4,5 ASCEND_VISIBLE_DEVICES=4,5 \
        torchrun --nproc_per_node=2 --master_port=24393 -m pytest \
        tests/model/test_deepseek_v41_intra_layer_micro_batch.py -q \
        -p no:cacheprovider --durations=10
"""

import os

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

# Install the reference package's import hook; must run before any torchtitan_npu import.
import xtuner.v1.model.moe.deepseek_v41  # noqa: F401
from xtuner.v1.config import AdamWConfig, FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.loss.ce_loss import CELossConfig, CELossKwargs, LMHeadLossContext
from xtuner.v1.model.moe.deepseek_v41.xtuner_layer import CARRY_KEY, V41Carry

from .test_deepseek_v41 import SEQ_LEN, VOCAB, _model_config


HC_MULT = 4
DEVICE = "npu"


def _require_two_rank_npu() -> None:
    """Skip unless a 2-rank NPU process group satisfies the intra-layer micro-batch async all2all condition."""
    if not torch.npu.is_available():
        pytest.skip("requires NPU")
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        pytest.skip("requires torchrun --nproc_per_node=2")


def _make_batch(seed: int):
    """Build seq_ctx and LM loss ctx for two equal-length micro-batches (fixed seed, identical on every rank)."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    tokens = torch.randint(0, VOCAB, (2, 1, SEQ_LEN), generator=generator, device=DEVICE)
    cu_seqlens = torch.tensor([0, SEQ_LEN], dtype=torch.int32, device=DEVICE)
    ctxs = []
    loss_ctxs = []
    for i in range(2):
        ctx = SequenceContext(
            input_ids=tokens[i],
            cu_seq_lens_q=cu_seqlens,
            cu_seq_lens_k=cu_seqlens,
            max_length_q=SEQ_LEN,
            max_length_k=SEQ_LEN,
            device=DEVICE,
        )
        labels = tokens[i].roll(-1, dims=1).clamp(0, VOCAB - 1)
        weight = torch.ones_like(labels, dtype=torch.float32)
        loss_ctx = {"lm": LMHeadLossContext(CELossConfig(), CELossKwargs(shifted_labels=labels, loss_weight=weight))}
        ctxs.append(ctx)
        loss_ctxs.append(loss_ctx)
    return tokens, ctxs, loss_ctxs


def _pre(model, ctxs) -> None:
    """Set the step valid-token count (indexer loss denominator); list and single paths use the same denominator."""
    model.pre_micro_batch_forward([{"seq_ctx": ctx} for ctx in ctxs])


def _zero_grads(model) -> None:
    for parameter in model.parameters():
        parameter.grad = None


def _local_grads(model) -> dict[str, torch.Tensor]:
    """Collect each parameter's local gradient (DTensor local shard), converted to fp32 for comparison."""
    grads: dict[str, torch.Tensor] = {}
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        if grad is None:
            continue
        local = grad.to_local() if isinstance(grad, DTensor) else grad
        grads[name] = local.detach().float().clone()
    return grads


def _is_pinned_fp32(model, name: str) -> bool:
    """Whether the parameter is one XTuner keeps as an fp32 world-replicated copy (hc_* / attn_sink)."""
    return model._clean_param_name(name) in model.precision.param_names


@pytest.fixture(scope="module")
def engine():
    """Build a 2-rank FSDP + EP2 (all2all dispatcher) model with TrainEngine, as training does."""
    _require_two_rank_npu()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    if not dist.is_initialized():
        # torchrun already sets RANK/WORLD_SIZE/MASTER_ADDR/MASTER_PORT; the default env:// works.
        dist.init_process_group(backend="hccl")
    torch.manual_seed(0)
    torch.npu.manual_seed(0)
    engine = TrainEngine(
        model_cfg=_model_config(hc_mult=HC_MULT, dispatcher="all2all", ep_size=2),
        optim_cfg=AdamWConfig(),
        fsdp_cfg=FSDPConfig(cpu_offload=False, ep_size=2, torch_compile=False),
    )
    engine.init_model_weights()
    try:
        yield engine
    finally:
        del engine
        torch.npu.empty_cache()


@pytest.mark.gpu
class TestDeepSeekV41IntraLayerMicroBatch:
    """Public behavior of V4.1 forward, carry passing, backward, and determinism under intra-layer micro-batch."""

    def test_list_forward_logits_and_loss_match_single_forwards(self, engine):
        """List forward logits match single forwards bitwise per micro-batch; loss equals their sum (within fp32 rounding)."""
        model = engine.model
        _, ctxs, loss_ctxs = _make_batch(seed=11)

        _pre(model, ctxs)
        singles = []
        with torch.no_grad():
            for ctx, loss_ctx in zip(ctxs, loss_ctxs):
                out = model(ctx, loss_ctx)
                singles.append((out.logits.detach().float().clone(), out.loss.detach().float().clone()))

        _pre(model, ctxs)
        with torch.no_grad():
            listed = model(ctxs, loss_ctxs)
        list_logits = listed.logits.detach().float().clone()
        list_loss = float(listed.loss.detach())

        assert tuple(list_logits.shape) == (2 * SEQ_LEN, VOCAB), tuple(list_logits.shape)
        for i, (single_logits, _) in enumerate(singles):
            rows = list_logits[i * SEQ_LEN : (i + 1) * SEQ_LEN]
            assert torch.equal(rows, single_logits), (
                f"micro-batch {i} logits differ: max diff {float((rows - single_logits).abs().max())}"
            )

        single_sum = sum(float(single_loss) for _, single_loss in singles)
        assert abs(list_loss - single_sum) <= 1e-6 * max(1.0, abs(single_sum)), (list_loss, single_sum)

    def test_layer_output_carry_is_per_micro_batch_list_or_single(self, engine):
        """A list call outputs a ``v41_carry`` list as long as the micro-batches; a single tensor call outputs one carry; the first layer accepts ``carry=None``."""
        model = engine.model
        _, ctxs, loss_ctxs = _make_batch(seed=23)

        def capture(run):
            records: dict[str, list[tuple[object, dict]]] = {}

            def make_hook(idx):
                def hook(module, args, kwargs, output):
                    records.setdefault(idx, []).append((kwargs.get("carry"), output))

                return hook

            handles = [
                layer.register_forward_hook(make_hook(idx), with_kwargs=True)
                for idx, layer in model.layers.items()
            ]
            try:
                run()
            finally:
                for handle in handles:
                    handle.remove()
            return records

        # List forward: first layer carry=None, output carry is a list as long as the micro-batches.
        _pre(model, ctxs)
        with torch.no_grad():
            list_records = capture(lambda: model(ctxs, loss_ctxs))

        first_carry_in, first_output = list_records["0"][0]
        assert first_carry_in is None
        assert isinstance(first_output["hidden_states"], list) and len(first_output["hidden_states"]) == 2
        list_carries = first_output[CARRY_KEY]
        assert isinstance(list_carries, list) and len(list_carries) == 2
        for carry in list_carries:
            assert isinstance(carry, V41Carry) and not isinstance(carry, (list, tuple))
            assert carry.pre_mix.dtype == torch.float32
            assert tuple(carry.pre_mix.shape) == (1, SEQ_LEN, HC_MULT)
        for idx in ("1", "2"):
            carry_in, output = list_records[idx][0]
            assert isinstance(carry_in, list) and len(carry_in) == 2
            assert all(isinstance(carry, V41Carry) for carry in carry_in)
            assert isinstance(output[CARRY_KEY], list) and len(output[CARRY_KEY]) == 2

        # Single tensor forward: first layer carry=None, output carry is one V41Carry (not a list).
        _pre(model, ctxs[:1])
        with torch.no_grad():
            single_records = capture(lambda: model(ctxs[0], loss_ctxs[0]))

        first_carry_in, first_output = single_records["0"][0]
        assert first_carry_in is None
        assert isinstance(first_output["hidden_states"], torch.Tensor)
        single_carry = first_output[CARRY_KEY]
        assert isinstance(single_carry, V41Carry) and not isinstance(single_carry, (list, tuple))
        assert single_carry.pre_mix.dtype == torch.float32
        for idx in ("1", "2"):
            carry_in, output = single_records[idx][0]
            assert isinstance(carry_in, V41Carry) and not isinstance(carry_in, (list, tuple))
            assert isinstance(output[CARRY_KEY], V41Carry) and not isinstance(output[CARRY_KEY], list)

    def test_list_backward_gradients_match_separate_backwards(self, engine):
        """List backward gradients are finite; bf16 gradients are within 1e-2 relative error of two separate backwards; fp32 replicated parameters match bitwise."""
        model = engine.model
        _, ctxs, loss_ctxs = _make_batch(seed=37)

        # Reference path: two separate forward + backward calls with accumulated gradients.
        _zero_grads(model)
        _pre(model, ctxs)
        for ctx, loss_ctx in zip(ctxs, loss_ctxs):
            out = model(ctx, loss_ctx)
            out.loss.backward()
        ref_grads = _local_grads(model)

        # Intra-layer micro-batch path: one list forward + one backward.
        _zero_grads(model)
        _pre(model, ctxs)
        listed = model(ctxs, loss_ctxs)
        listed.loss.backward()
        list_grads = _local_grads(model)

        all_names = {name for name, _ in model.named_parameters()}
        assert set(ref_grads) == set(list_grads) == all_names, (
            sorted(all_names - set(ref_grads)),
            sorted(all_names - set(list_grads)),
        )
        for name, grad in list_grads.items():
            assert bool(torch.isfinite(grad).all()), f"non-finite gradient: {name}"

        pinned = [name for name in all_names if _is_pinned_fp32(model, name)]
        assert any("hc_attn_pre" in name for name in pinned)
        assert any("hc_ffn_pre" in name for name in pinned)
        assert any(name.endswith("v41_attention.attn_sink") for name in pinned)

        worst: list[tuple[float, str]] = []
        for name in sorted(all_names):
            ref, got = ref_grads[name], list_grads[name]
            if _is_pinned_fp32(model, name):
                assert torch.equal(got, ref), f"fp32 replicated grad differs: {name}"
                continue
            ref_max = float(ref.abs().max())
            diff = float((got - ref).abs().max())
            if ref_max == 0.0:
                assert diff == 0.0, (name, diff)
            else:
                rel = diff / ref_max
                worst.append((rel, name))
        worst.sort(reverse=True)
        assert not worst or worst[0][0] <= 1e-2, worst[:5]

    def test_list_forward_is_deterministic(self, engine):
        """Two list forwards produce identical logits and loss."""
        model = engine.model
        _, ctxs, loss_ctxs = _make_batch(seed=53)

        _pre(model, ctxs)
        with torch.no_grad():
            first = model(ctxs, loss_ctxs)
        first_logits = first.logits.detach().float().clone()
        first_loss = float(first.loss.detach())

        _pre(model, ctxs)
        with torch.no_grad():
            second = model(ctxs, loss_ctxs)
        second_logits = second.logits.detach().float().clone()
        second_loss = float(second.loss.detach())

        assert torch.equal(first_logits, second_logits)
        assert first_loss == second_loss, (first_loss, second_loss)
