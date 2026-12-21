"""Numerical comparison of FusedAdamW / FusedSwapAdamW (npu_apply_adam_w) with torch.optim.AdamW, and checkpoint compatibility.

TestFusedAdamW
    test_dtensor_step_matches_torch_adamw: multi-step updates of sharded/replicated/plain DTensor parameters match torch AdamW.
    test_swap_fused_step_matches_torch_adamw: the swapped-state fused step matches torch AdamW and keeps momenta in pinned host memory.
    test_loads_torch_adamw_state_dict: a torch.optim.AdamW state dict can resume under FusedAdamW.
"""

import copy

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.optim import FusedAdamW, FusedSwapAdamW


def _make_params(mesh: torch.distributed.device_mesh.DeviceMesh) -> list[torch.nn.Parameter]:
    shard = distribute_tensor(torch.randn(128, 64, device="cuda", dtype=torch.float32), mesh, (Shard(0),))
    replicate = distribute_tensor(torch.randn(64, device="cuda", dtype=torch.float32), mesh, (Replicate(),))
    plain = torch.randn(32, device="cuda", dtype=torch.float32)
    return [torch.nn.Parameter(shard), torch.nn.Parameter(replicate), torch.nn.Parameter(plain)]


def _make_grads(mesh: torch.distributed.device_mesh.DeviceMesh) -> list[torch.Tensor]:
    shard = distribute_tensor(torch.randn(128, 64, device="cuda", dtype=torch.float32), mesh, (Shard(0),))
    replicate = distribute_tensor(torch.randn(64, device="cuda", dtype=torch.float32), mesh, (Replicate(),))
    plain = torch.randn(32, device="cuda", dtype=torch.float32)
    return [shard, replicate, plain]


@pytest.mark.gpu
class TestFusedAdamW(DeterministicDDPTestCase):
    @property
    def world_size(self) -> int:
        return 2

    def test_dtensor_step_matches_torch_adamw(self) -> None:
        # Multi-step updates of sharded, replicated, and plain DTensor parameters match torch.optim.AdamW.
        self.create_pg("cuda")
        mesh = init_device_mesh("cuda", (self.world_size,))
        torch.manual_seed(3)
        kwargs = {"lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.01}
        params = _make_params(mesh)
        fused = FusedAdamW(params, **kwargs)
        ref_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
        ref = torch.optim.AdamW(ref_params, foreach=False, **kwargs)

        for _ in range(3):
            grads = _make_grads(mesh)
            for p, rp, g in zip(params, ref_params, grads):
                p.grad = g
                rp.grad = g
            fused.step()
            ref.step()

        for p, rp in zip(params, ref_params):
            local = p.to_local() if isinstance(p, DTensor) else p
            ref_local = rp.to_local() if isinstance(rp, DTensor) else rp
            torch.testing.assert_close(local, ref_local, atol=1e-6, rtol=1e-5)
            ref_state = ref.state[rp]
            state = fused.state[p]
            for key in ("exp_avg", "exp_avg_sq"):
                state_local = state[key].to_local() if isinstance(state[key], DTensor) else state[key]
                ref_state_local = ref_state[key].to_local() if isinstance(ref_state[key], DTensor) else ref_state[key]
                torch.testing.assert_close(state_local, ref_state_local, atol=1e-6, rtol=1e-5)
                if isinstance(p, DTensor):
                    assert state[key].placements == p.placements
            assert state["step"].device.type == "cpu"
            assert state["step"].dtype == torch.float32
            assert state["step"].item() == 3.0

    def test_swap_fused_step_matches_torch_adamw(self) -> None:
        # The swapped-state fused step matches torch.optim.AdamW and keeps momenta in pinned host memory.
        self.create_pg("cuda")
        mesh = init_device_mesh("cuda", (self.world_size,))
        torch.manual_seed(7)
        kwargs = {"lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.01}
        params = _make_params(mesh)
        fused = FusedSwapAdamW(params, **kwargs)
        ref_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
        ref = torch.optim.AdamW(ref_params, foreach=False, **kwargs)

        for _ in range(3):
            grads = _make_grads(mesh)
            for p, rp, g in zip(params, ref_params, grads):
                p.grad = g
                rp.grad = g
            fused.step()
            ref.step()

        for p, rp in zip(params, ref_params):
            local = p.to_local() if isinstance(p, DTensor) else p
            ref_local = rp.to_local() if isinstance(rp, DTensor) else rp
            torch.testing.assert_close(local, ref_local, atol=1e-6, rtol=1e-5)
            ref_state = ref.state[rp]
            state = fused.state[p]
            for key in ("exp_avg", "exp_avg_sq"):
                buffer = fused._param_to_cpu_states_map[p][key]
                assert isinstance(buffer, torch.Tensor) and buffer.device.type == "cpu"
                assert buffer.is_pinned()
                # The buffer is this rank's local shard; gather the ranks' pinned buffers
                # through the parameter's spec and compare against the reference's full state.
                # A plain parameter's buffer already is the full state.
                if isinstance(p, DTensor):
                    full = (
                        DTensor(
                            buffer.to(mesh.device_type),
                            DTensorSpec(
                                mesh=p.device_mesh,
                                placements=tuple(p.placements),
                                tensor_meta=TensorMeta(shape=p.shape, stride=p.stride(), dtype=buffer.dtype),
                            ),
                            requires_grad=False,
                        )
                        .full_tensor()
                        .cpu()
                    )
                else:
                    full = buffer
                ref_moment = ref_state[key]
                ref_full = ref_moment.full_tensor() if isinstance(ref_moment, DTensor) else ref_moment
                torch.testing.assert_close(full, ref_full.detach().cpu(), atol=1e-6, rtol=1e-5)
            assert state["step"].device.type == "cpu"
            assert float(state["step"].item()) == 3.0

    def test_loads_torch_adamw_state_dict(self) -> None:
        # A torch.optim.AdamW state dict can keep training under FusedAdamW.
        self.create_pg("cuda")
        mesh = init_device_mesh("cuda", (self.world_size,))
        torch.manual_seed(5)
        kwargs = {"lr": 1e-3, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.01}
        params = _make_params(mesh)
        ref = torch.optim.AdamW(params, foreach=False, **kwargs)
        for p, g in zip(params, _make_grads(mesh)):
            p.grad = g
        ref.step()

        fused_params = [torch.nn.Parameter(p.detach().clone()) for p in params]
        fused = FusedAdamW(fused_params, **kwargs)
        # load_state_dict keeps tensor references on a matching device, so detach the checkpoint from the live ref
        # state before the reference takes its next step.
        fused.load_state_dict(copy.deepcopy(ref.state_dict()))

        grads = _make_grads(mesh)
        for p, fp, g in zip(params, fused_params, grads):
            p.grad = g
            fp.grad = g
        ref.step()
        fused.step()

        for p, fp in zip(params, fused_params):
            local = p.to_local() if isinstance(p, DTensor) else p
            fused_local = fp.to_local() if isinstance(fp, DTensor) else fp
            torch.testing.assert_close(fused_local, local, atol=1e-6, rtol=1e-5)
