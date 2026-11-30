"""N2 reference-face tests for the MoE grouped GEMM.

Reference face: ``cpu_group_gemm`` (protocol.py) -- per-expert ``F.linear`` over the
``split_sizes`` segments (HF's per-expert loop), computed in fp32 here as the
high-precision reference arm.

Judgment tier: forward/backward vs the fp32 reference -- bf16-GEMM band (different
hardware and accumulation order -- norm-ratio + median-rel thresholds, NOT bitwise).
"""

import pytest
import torch

from xtuner.v1.ops.moe import cpu_group_gemm


DEV = pytest.mark.skipif(not torch.npu.is_available(), reason="requires NPU")


def _case(per_expert, E, K, N, seed, dtype=torch.bfloat16):
    if isinstance(per_expert, int):
        per_expert = [per_expert // E] * E
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(sum(per_expert), K, generator=g).to(dtype)
    weights = (torch.randn(E, N, K, generator=g) * 0.05).to(dtype)
    split = torch.tensor(per_expert, dtype=torch.int64)
    return x, weights, split


class TestForwardParity:
    @pytest.mark.parametrize(
        "per_expert,E,K,N,seed",
        [(1024, 4, 256, 512, 0), (96, 8, 128, 256, 1), ([100, 0, 92, 0], 4, 128, 256, 2)],
    )
    @DEV
    def test_forward_matches_fp32_reference(self, per_expert, E, K, N, seed):
        """bf16-GEMM band vs the fp32 per-expert reference (empty segments contribute
        zero rows and must not shift the grouping)."""
        x, weights, split = _case(per_expert, E, K, N, seed)
        ref = cpu_group_gemm(x.float(), weights.float(), split)
        npu_out = _npu_group_gemm(x.npu(), weights.npu(), split.npu())
        d = (npu_out.float().cpu() - ref).abs()
        rel = d / ref.abs().clamp_min(1e-2)
        assert rel.median() < 0.02, rel.median().item()
        norm_rel = (npu_out.float().cpu() - ref).norm() / ref.norm()
        assert norm_rel < 0.02, norm_rel.item()

    @DEV
    def test_empty_group_zero_rows(self):
        x, weights, split = _case([64, 0, 64], 3, 128, 256, 3)
        ref = cpu_group_gemm(x.float(), weights.float(), split)
        npu_out = _npu_group_gemm(x.npu(), weights.npu(), split.npu())
        assert npu_out.shape == ref.shape  # the empty segment contributes zero rows, no shift


def _npu_group_gemm(x, weights, split):
    from xtuner.v1.ops.moe.npu import npu_group_gemm

    return npu_group_gemm(x, weights, split)


class TestBackwardParity:
    @DEV
    def test_backward_matches_fp32_reference(self):
        x, weights, split = _case([96, 64, 96], 3, 256, 512, 4)
        ref_x = x.float().clone().requires_grad_(True)
        ref_w = weights.float().clone().requires_grad_(True)
        ref = cpu_group_gemm(ref_x, ref_w, split)
        ref.sum().sum().backward()
        # The NPU op takes device tensors only: a host-resident operand makes the
        # vendor kernel read its host data pointer as a GM address -> fftsplus aicore
        # exception ("MTE accesses an invalid GM address"); the forward tests
        # already pass .npu().
        npu_x = x.clone().npu().requires_grad_(True)
        npu_w = weights.clone().npu().requires_grad_(True)
        out = _npu_group_gemm(npu_x, npu_w, split)
        out.sum().sum().backward()
        for name, npu_g, ref_g in (("dx", npu_x.grad, ref_x.grad), ("dw", npu_w.grad, ref_w.grad)):
            d = (npu_g.float().cpu() - ref_g.float()).abs()
            rel = d / ref_g.float().abs().clamp_min(1e-2)
            assert rel.median() < 0.02, (name, rel.median().item())
            norm_rel = (npu_g.float().cpu() - ref_g.float()).norm() / ref_g.float().norm()
            assert norm_rel < 0.02, (name, norm_rel.item())
