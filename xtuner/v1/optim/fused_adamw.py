from collections.abc import Callable

import torch
from torch.distributed.tensor import DTensor

from xtuner.v1.utils.device import get_device, get_torch_device_module

from .adamw import AdamW
from .swap_adamw import SwapAdamW


DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()


class FusedAdamW(AdamW):
    """AdamW on the NPU fused ``npu_apply_adam_w`` kernel.

    One kernel call per parameter updates the parameter and both moment states in place. The parameters and states
    stay ``DTensor`` objects: the kernel runs on each local shard, and the state schema matches
    ``torch.optim.AdamW`` so distributed checkpointing is unchanged.
    """

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        """Perform a single optimization step.

        Args:
            closure (Callable[[], torch.Tensor] | None): A closure that reevaluates the model and returns the loss.

        Returns:
            torch.Tensor | None: The loss returned by the closure, or ``None`` without a closure.
        """
        import torch_npu  # noqa: PLC0415  lazy: keep torch_npu out of the non-NPU import graph

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        apply_adam_w = torch_npu.npu_apply_adam_w
        for group in self.param_groups:
            if group["amsgrad"] or group["maximize"]:
                raise ValueError("FusedAdamW does not support amsgrad or maximize.")
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.tensor(0.0, dtype=torch.float32)
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                state["step"] += 1
                # The kernel takes beta ** (t - 1) and applies the bias correction of step t itself, so the exponent
                # is the step count before the increment above (``torch.optim.AdamW`` uses beta ** t).
                beta_power = state["step"].item() - 1.0
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                p_local, grad_local, exp_avg_local, exp_avg_sq_local = (
                    t.to_local() if isinstance(t, DTensor) else t for t in (p, grad, exp_avg, exp_avg_sq)
                )
                apply_adam_w(
                    beta1**beta_power,
                    beta2**beta_power,
                    lr,
                    weight_decay,
                    beta1,
                    beta2,
                    eps,
                    grad_local,
                    None,
                    False,
                    False,
                    out=(p_local, exp_avg_local, exp_avg_sq_local),
                )
        return loss


class FusedSwapAdamW(SwapAdamW):
    """SwapAdamW whose per-parameter update runs the fused ``npu_apply_adam_w`` kernel.

    The moment states stay canonically in pinned host memory (the ``SwapAdamW`` layout,
    including its zero-copy DCP wrap/unwrap); at each update they round-trip to the device
    and the fused kernel updates the parameter and both moments in one call, replacing
    ``torch_adam``'s per-parameter op chain. The kernel requires torch_npu, and applies
    decoupled weight decay only, so a coupled-decay group falls back to the torch path.
    """

    @torch.no_grad()
    def step(self, closure: Callable[[], torch.Tensor] | None = None) -> torch.Tensor | None:
        """Perform a single optimization step over the swapped host states.

        Args:
            closure (Callable[[], torch.Tensor] | None): A closure that reevaluates the model and returns the loss.

        Returns:
            torch.Tensor | None: The loss returned by the closure, or ``None`` without a closure.
        """
        import torch_npu  # noqa: PLC0415  lazy: keep torch_npu out of the non-NPU import graph

        if any(group["amsgrad"] or group["maximize"] for group in self.param_groups):
            raise ValueError("FusedSwapAdamW does not support amsgrad or maximize.")
        # The fused kernel decays the parameters directly (AdamW). A coupled (L2) group
        # needs torch_adam's grad-side decay, so the whole step falls back before any
        # parameter is touched -- a mid-loop fallback would double-update earlier groups,
        # and the fallback evaluates the closure itself.
        if any(not group.get("decoupled_weight_decay", True) for group in self.param_groups):
            return SwapAdamW.step(self, closure)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        apply_adam_w = torch_npu.npu_apply_adam_w
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                param_state = self.state[param]
                step_tensor = param_state["step"]
                assert isinstance(step_tensor, torch.Tensor)
                step_tensor += 1
                # The kernel takes beta ** (t - 1) and applies the bias correction of step t
                # itself (FusedAdamW's convention, not torch_adam's beta ** t).
                beta_power = step_tensor.item() - 1.0
                p_local = self._to_local_tensor(param)
                grad_local = self._to_local_tensor(grad)
                cpu_exp_avg = param_state["exp_avg"]
                cpu_exp_avg_sq = param_state["exp_avg_sq"]
                assert isinstance(cpu_exp_avg, torch.Tensor)
                assert isinstance(cpu_exp_avg_sq, torch.Tensor)
                exp_avg = self._to_local_tensor(cpu_exp_avg).to(device=DEVICE, non_blocking=True)
                exp_avg_sq = self._to_local_tensor(cpu_exp_avg_sq).to(device=DEVICE, non_blocking=True)
                apply_adam_w(
                    beta1**beta_power,
                    beta2**beta_power,
                    lr,
                    weight_decay,
                    beta1,
                    beta2,
                    eps,
                    grad_local,
                    None,
                    False,
                    False,
                    out=(p_local, exp_avg, exp_avg_sq),
                )
                # Write the updated moments back into the same pinned host buffers.
                self._to_local_tensor(cpu_exp_avg).copy_(exp_avg, non_blocking=True)
                self._to_local_tensor(cpu_exp_avg_sq).copy_(exp_avg_sq, non_blocking=True)

        DEVICE_MODULE.synchronize()
        return loss
