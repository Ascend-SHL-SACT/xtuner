"""FusedSwapAdamW.step: the closure is evaluated exactly once, after the coupled-decay fallback decision.

TestFusedSwapAdamWClosure
    test_coupled_decay_group_evaluates_closure_once: a coupled weight-decay group falls back to SwapAdamW.step and calls the closure once.
    test_fused_path_evaluates_closure_once_before_kernel: on the fused path the closure is called once and before the kernel.
"""

import sys
import types

import pytest
import torch

from xtuner.v1.optim import fused_adamw as fused_adamw_module
from xtuner.v1.optim import swap_adamw
from xtuner.v1.optim.fused_adamw import FusedSwapAdamW


class _FakeDeviceModule:
    """Fake device module on CPU satisfying step's synchronize/current_device calls."""

    def synchronize(self):
        pass

    def current_device(self):
        return 0


@pytest.fixture
def cpu_swap_env(monkeypatch):
    # CPU has no usable pin_memory, real NPU device module, or kernel; replace them with CPU stand-ins.
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *a, **k: self)
    monkeypatch.setattr(swap_adamw, "DEVICE_MODULE", _FakeDeviceModule())
    monkeypatch.setattr(swap_adamw, "DEVICE", "cpu")
    monkeypatch.setattr(fused_adamw_module, "DEVICE_MODULE", _FakeDeviceModule())
    monkeypatch.setattr(fused_adamw_module, "DEVICE", "cpu")
    return None


def _make_optimizer():
    param = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
    param.grad = torch.full((4,), 0.5, dtype=torch.float32)
    # foreach=False makes the fallback path take torch_adam's single-tensor branch on CPU without probing kernel support.
    optim = FusedSwapAdamW([param], lr=1e-3, weight_decay=0.1, foreach=False)
    return optim, param


class TestFusedSwapAdamWClosure:
    # A coupled weight-decay group takes the fallback path; the closure is called exactly once in step(closure).
    def test_coupled_decay_group_evaluates_closure_once(self, cpu_swap_env):
        optim, param = _make_optimizer()
        optim.param_groups[0]["decoupled_weight_decay"] = False
        calls = []

        def closure():
            calls.append("call")
            return torch.tensor(1.5)

        loss = optim.step(closure)
        assert calls == ["call"]
        assert loss is not None and loss.item() == pytest.approx(1.5)
        # The fallback path did update the parameter (coupled L2 decay on the gradient side).
        assert not torch.equal(param.detach(), torch.ones(4))

    # On the fused path the closure is called exactly once and before the npu_apply_adam_w kernel call.
    def test_fused_path_evaluates_closure_once_before_kernel(self, cpu_swap_env, monkeypatch):
        events = []

        def fake_npu_apply_adam_w(
            beta1_power, beta2_power, lr, weight_decay, beta1, beta2, eps, grad, max_exp_avg_sq,
            amsgrad, maximize, *, out,
        ):
            events.append("kernel")
            p_out, exp_avg_out, exp_avg_sq_out = out
            # Simulate the kernel update: write back observable new values.
            p_out.sub_(lr * grad)
            exp_avg_out.copy_(grad)
            exp_avg_sq_out.copy_(grad.square())

        fake_torch_npu = types.ModuleType("torch_npu")
        fake_torch_npu.npu_apply_adam_w = fake_npu_apply_adam_w
        monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)

        optim, param = _make_optimizer()

        def closure():
            events.append("closure")
            return torch.tensor(0.5)

        loss = optim.step(closure)
        assert events == ["closure", "kernel"]
        assert loss is not None and loss.item() == pytest.approx(0.5)
        assert torch.allclose(param.detach(), torch.ones(4) - 1e-3 * torch.full((4,), 0.5))
        # State is written back to the host buffer (in the test, pin is stubbed to the same CPU tensor).
        assert torch.allclose(optim.state[param]["exp_avg"], torch.full((4,), 0.5))
