"""G1 overflow-safe L2 grad norm vs fp64 ground truth (storm + healthy gradients).

The plain fp32 sum-of-squares overflows to inf once gradient elements exceed
~1e19 (their squares pass the fp32 cap ~3.4e38): a finite-but-huge gradient
(saturated safe-gate packs drive expert gradients to 1e24-1e29 per element)
yields an inf norm and a skipped optimizer step. The production overflow-safe
L2 (:func:`xtuner.v1.ops.moe.npu.fused_a2a_gmm.overflow_safe_cal_grad_norm`)
rescales by absmax before squaring (BLAS *LASSQ style) so finite inputs yield
the exact finite norm. This suite pins, against an fp64 ground truth:

  - storm gradients: the overflow-safe norm is finite and within the fp32
    accumulation band of fp64 truth, while the naive fp32 norm is inf;
  - healthy gradients: the overflow-safe path agrees with the naive fp32
    sum-of-squares (zero perturbation on the safe path) and with fp64;
  - genuine inf/nan inputs still propagate non-finite (step-skip semantics);
  - empty shards contribute an exact zero.

Runs on CPU/gloo single rank: the op is pure torch (no vendor kernel), and the
fp64 truth arm is the math definition transcribed directly.
"""

import os

import pytest
import torch
import torch.distributed as dist
from datetime import timedelta
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard

from xtuner.v1.ops.moe.npu.fused_a2a_gmm import (
    overflow_guard_armed,
    overflow_guard_deep_armed,
    overflow_guard_set_armed,
    overflow_safe_cal_grad_norm,
)


@pytest.fixture(scope="module")
def mesh():
    """Single-rank gloo group + CPU device mesh (the op is pure torch)."""
    saved_armed = (overflow_guard_armed(), overflow_guard_deep_armed())
    created = False
    if not dist.is_initialized():
        port = os.environ.get("G1_TEST_GLOO_PORT", "29591")  # overridable on port collisions
        dist.init_process_group(
            "gloo", rank=0, world_size=1,
            init_method=f"tcp://127.0.0.1:{port}",
            timeout=timedelta(seconds=60),
        )
        created = True
    m = DeviceMesh("cpu", [0])
    yield m
    overflow_guard_set_armed(saved_armed[0])  # restore the pre-suite guard state
    if created and dist.is_initialized():
        dist.destroy_process_group()


def _dt(t: torch.Tensor, mesh: DeviceMesh, placement) -> DTensor:
    return DTensor.from_local(t, mesh, [placement], run_check=False)


def _naive_fp32_norm(tensors):
    total = torch.zeros((), dtype=torch.float32)
    for t in tensors:
        total = total + (t.float() ** 2).sum()
    return total.sqrt()


def _fp64_truth(tensors):
    total = torch.zeros((), dtype=torch.float64)
    for t in tensors:
        total = total + (t.double() ** 2).sum()
    return total.sqrt()


def test_storm_matches_fp64_and_is_finite(mesh):
    """Storm gradients (finite, elements to 1e24-1e29): the naive fp32 norm is inf,
    the overflow-safe norm is finite and within the fp32 band of fp64 truth."""
    torch.manual_seed(3)
    big = torch.randn(4096) * 1e24
    mid = torch.randn(4096)
    huge = torch.randn(1024) * 1e29
    tensors = [big, mid, huge]

    naive = _naive_fp32_norm(tensors)
    assert not torch.isfinite(naive), "precondition: naive fp32 sum-of-squares must overflow on storm grads"

    truth = _fp64_truth(tensors)
    total, _grouped = overflow_safe_cal_grad_norm([_dt(t, mesh, Replicate()) for t in tensors])
    assert torch.isfinite(total), "overflow-safe norm must stay finite on storm grads"
    rel = abs(total.double() - truth) / truth
    assert rel < 1e-4, (total.item(), truth.item(), rel.item())
    # the storm norm arms the guards (magnitude far above the 1e4 band)
    assert total.item() > 1e14


def test_healthy_matches_naive_and_fp64(mesh):
    """O(1) gradients: the overflow-safe path agrees with the naive fp32
    sum-of-squares and with fp64 truth (no perturbation on the safe path)."""
    torch.manual_seed(5)
    a = torch.randn(4096)
    b = torch.randn(2048) * 1e-3
    tensors = [a, b]
    truth = _fp64_truth(tensors)
    naive = _naive_fp32_norm(tensors)
    total, _grouped = overflow_safe_cal_grad_norm([_dt(t, mesh, Replicate()) for t in tensors])
    rel_naive = abs(total.double() - naive.double()) / truth
    assert rel_naive < 1e-5, (total.item(), naive.item())
    rel_truth = abs(total.double() - truth) / truth
    assert rel_truth < 1e-5, rel_truth.item()
    # healthy magnitude leaves the guards disarmed
    assert torch.isfinite(total) and total.item() < 1e4


def test_sharded_group_matches_replicate_and_fp64(mesh):
    """Shard(0) gradients take the all-reduce combine path (single rank: MAX over
    one rank) and must agree with the fp64 truth."""
    torch.manual_seed(7)
    big = torch.randn(2048) * 1e26
    plain = torch.randn(1024)
    truth = _fp64_truth([big, plain])
    total, _grouped = overflow_safe_cal_grad_norm(
        [_dt(big, mesh, Shard(0)), _dt(plain, mesh, Replicate())]
    )
    assert torch.isfinite(total)
    rel = abs(total.double() - truth) / truth
    assert rel < 1e-4, rel.item()


def test_nonfinite_still_propagates(mesh):
    """A genuine inf element keeps the norm non-finite (step-skip semantics)."""
    bad = torch.randn(1024)
    bad[0] = float("inf")
    nan_t = torch.randn(1024)
    nan_t[0] = float("nan")
    total_nan, _grouped = overflow_safe_cal_grad_norm([_dt(nan_t, mesh, Replicate())])
    assert not torch.isfinite(total_nan)
    total, _grouped = overflow_safe_cal_grad_norm([_dt(bad, mesh, Replicate())])
    assert not torch.isfinite(total)


def test_empty_shard_contributes_exact_zero(mesh):
    """An empty local shard is a legal shape and contributes an exact zero: the norm
    equals the real tensor's norm alone."""
    torch.manual_seed(9)
    real = torch.randn(1024) * 1e25
    empty = torch.zeros(0)
    truth = _fp64_truth([real])
    total, _grouped = overflow_safe_cal_grad_norm(
        [_dt(empty, mesh, Replicate()), _dt(real, mesh, Replicate())]
    )
    assert torch.isfinite(total)
    rel = abs(total.double() - truth) / truth
    assert rel < 1e-4, rel.item()
