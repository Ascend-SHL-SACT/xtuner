"""N2 reference-face + overflow-guard tests for the MoE grouped GEMM.

Reference face: ``cpu_group_gemm`` (protocol.py) -- per-expert ``F.linear`` over the
``split_sizes`` segments (HF's per-expert loop), computed in fp32 here as the
high-precision reference arm.

Judgment tiers:
  - forward/backward vs the fp32 reference: bf16-GEMM band (different hardware and
    accumulation order -- norm-ratio + median-rel thresholds, NOT bitwise)
  - overflow guard (``_OverflowSafeGroupedGemm``): storm operands (finite bf16 whose
    fp32 partial sums overflow) must come out finite and match the fp64 reference on
    dominant coordinates; the healthy path must engage no scaling (s == 0) and stay
    bit-identical to the raw mindspeed op.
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


class TestOverflowGuard:
    """The wrapper's power-of-two rescale keeps the storm backward finite and accurate,
    and stays bit-identical to the raw op on healthy operands."""

    E, IN, OUT = 4, 256, 512
    TOKENS = [1024, 512, 0, 256]  # incl. an empty expert group

    def _storm_operands(self):
        torch.manual_seed(0)
        n = sum(self.TOKENS)
        x = torch.randn(n, self.IN, device="npu:0", dtype=torch.float32) * 2**-4
        go = torch.randn(n, self.OUT, device="npu:0", dtype=torch.float32)
        off = 0
        for size in self.TOKENS:
            if size % 2:
                raise RuntimeError("test expects even per-expert token counts")
            if size:
                half = off + size // 2
                x[off:half] = x[off:half].abs() * 2.0**54
                go[off:half] = go[off:half].abs() * 2.0**70
                x[half : off + size] = -x[off:half]
                go[half : off + size] = go[off:half] * 0.9
            off += size
        return x.bfloat16(), go.bfloat16()

    def _raw_op_backward(self, x, weights_t, group_cum, go):
        from mindspeed.ops.gmm import GMMFunction

        op = GMMFunction.builder.load()
        dx, dw, _ = op.npu_gmm_backward([go], [x], [weights_t], group_cum, 0)
        return dx[0], dw[0]

    def _fp64_ref(self, x, go, weights_t):
        E, IN, OUT = self.E, self.IN, self.OUT
        xc, goc, wc = x.float().cpu(), go.float().cpu(), weights_t.float().cpu()
        dw_ref = torch.zeros(E, IN, OUT, dtype=torch.float64)
        dx_ref = torch.zeros(x.shape, dtype=torch.float64)
        off = 0
        for e, size in enumerate(self.TOKENS):
            if size:
                xe = xc[off : off + size].double()
                ge = goc[off : off + size].double()
                dw_ref[e] = xe.t() @ ge
                dx_ref[off : off + size] = ge @ wc[e].double().t()
            off += size
        return dx_ref, dw_ref

    @DEV
    def test_storm_backward_finite_and_accurate(self):
        from xtuner.v1.ops.moe.npu.fused_a2a_gmm import overflow_guard_set_armed
        from xtuner.v1.ops.moe.npu.group_gemm import _bwd_power2_scale, _OverflowSafeGroupedGemm

        overflow_guard_set_armed(True)
        try:
            x, go = self._storm_operands()
            weights = (torch.randn(self.E, self.OUT, self.IN, device="npu:0", dtype=torch.float32) * 0.05).bfloat16()
            group_cum = torch.tensor([sum(self.TOKENS[: i + 1]) for i in range(self.E)], dtype=torch.int64, device="npu:0")

            s = _bwd_power2_scale(go, x)
            assert s > 0, "expected the fix to engage a power-of-two scale here"

            w_leaf = weights.transpose(1, 2).contiguous().detach().requires_grad_(True)
            x_leaf = x.clone().requires_grad_(True)
            out = _OverflowSafeGroupedGemm.apply(x_leaf, w_leaf, group_cum)
            out.backward(go)
            assert torch.isfinite(w_leaf.grad.float()).all()
            assert torch.isfinite(x_leaf.grad.float()).all()

            weights_t = weights.transpose(1, 2).contiguous()
            dx_ref, dw_ref = self._fp64_ref(x, go, weights_t)
            big = dw_ref.abs() > dw_ref.abs().amax() * 1e-6
            err = ((w_leaf.grad.float().double().cpu() - dw_ref).abs()[big] / dw_ref.abs()[big]).max().item()
            assert err < 5e-2, f"dw accuracy regression vs fp64: {err}"
            big_dx = dx_ref.abs() > dx_ref.abs().amax() * 1e-6
            err_dx = ((x_leaf.grad.float().double().cpu() - dx_ref).abs()[big_dx] / dx_ref.abs()[big_dx]).max().item()
            assert err_dx < 5e-2, f"dx accuracy regression vs fp64: {err_dx}"
        finally:
            overflow_guard_set_armed(False)

    @DEV
    def test_healthy_path_bit_identical_to_raw_op(self):
        from xtuner.v1.ops.moe.npu.group_gemm import _bwd_power2_scale, _OverflowSafeGroupedGemm

        torch.manual_seed(0)
        x = (torch.randn(sum(self.TOKENS), self.IN, device="npu:0") * 0.5).bfloat16()
        go = (torch.randn(sum(self.TOKENS), self.OUT, device="npu:0") * 0.5).bfloat16()
        weights = (torch.randn(self.E, self.OUT, self.IN, device="npu:0", dtype=torch.float32) * 0.05).bfloat16()
        group_cum = torch.tensor([sum(self.TOKENS[: i + 1]) for i in range(self.E)], dtype=torch.int64, device="npu:0")
        s = _bwd_power2_scale(go, x)
        assert s == 0, "healthy operands must need no scaling"

        dx_r, dw_r = self._raw_op_backward(x, weights.transpose(1, 2).contiguous(), group_cum, go)
        w_leaf = weights.transpose(1, 2).contiguous().detach().requires_grad_(True)
        x_leaf = x.clone().requires_grad_(True)
        out = _OverflowSafeGroupedGemm.apply(x_leaf, w_leaf, group_cum)
        out.backward(go)
        assert torch.equal(x_leaf.grad, dx_r), "healthy dx must be bit-identical"
        assert torch.equal(w_leaf.grad, dw_r), "healthy dw must be bit-identical"
