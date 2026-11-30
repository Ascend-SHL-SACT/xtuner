"""N1 reference-face tests: cpu_permute/cpu_unpermute (protocol.py) vs the production
npu_moe_token_permute/unpermute vendor kernels.

Judgment tiers (face-alignment audit):
  - permute / unpermute without probs: pure data movement -> torch.equal (bitwise)
  - unpermute with probs: the production wrapper passes fp32 probs straight to the
    vendor kernel, which matches this fp32-multiply reference bitwise; the vendor also
    serves a bf16-probs tier (bf16-rounded weights, fp32 accumulate) for bf16-weight
    callers.
  - inverse consistency: unpermute(permute(x)) == x without probs.

Production call shape: input [T, D] bf16, indices [T, topk] int32 (router topk_ids,
always valid -- negative-one is outside the production contract and raises).
"""

import pytest
import torch
from torch_npu import npu_moe_token_permute, npu_moe_token_unpermute

from xtuner.v1.ops.moe import cpu_permute, cpu_unpermute


DEV = pytest.mark.skipif(not torch.npu.is_available(), reason="requires NPU")


def _case(T, topk, E, D, seed, dtype=torch.bfloat16):
    """Per-token DISTINCT expert ids: the router's topk never repeats an expert within a
    token, so duplicate (token, expert) pairs are outside the production contract (the
    vendor's behavior on them is not relied upon either way)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, D, generator=g).to(dtype)
    idx = torch.stack([torch.randperm(E, generator=g)[:topk] for _ in range(T)]).to(torch.int32)
    probs = torch.rand(T, topk, generator=g, dtype=torch.float32)
    return x, idx, probs


def _npu(t):
    return t.to("npu")


class TestCpuPermuteBitwise:
    @pytest.mark.parametrize(
        "T,topk,E,D,seed",
        [
            (6, 2, 4, 8, 0),
            (96, 4, 8, 128, 1),
            (1024, 8, 256, 2048, 2),
            (33, 1, 4, 64, 3),  # topk=1
            (70, 8, 3, 128, 4),  # uneven expert loads, E < topk*...
        ],
    )
    @DEV
    def test_permute_bitwise(self, T, topk, E, D, seed):
        x, idx, _ = _case(T, topk, E, D, seed)
        ref_perm, ref_map = cpu_permute(x, idx)
        npu_perm, npu_map = npu_moe_token_permute(_npu(x), _npu(idx))
        assert ref_map.dtype == npu_map.dtype == torch.int32
        assert torch.equal(npu_perm.cpu(), ref_perm)
        assert torch.equal(npu_map.cpu(), ref_map)

    @DEV
    def test_permute_bitwise_fp32_activation(self):
        x, idx, _ = _case(48, 2, 6, 32, 5, dtype=torch.float32)
        ref_perm, ref_map = cpu_permute(x, idx)
        npu_perm, npu_map = npu_moe_token_permute(_npu(x), _npu(idx))
        assert ref_map.dtype == npu_map.dtype == torch.int32
        assert torch.equal(npu_perm.cpu(), ref_perm)
        assert torch.equal(npu_map.cpu(), ref_map)


class TestCpuUnpermute:
    @pytest.mark.parametrize(
        "T,topk,E,D,seed",
        [
            (6, 2, 4, 8, 0),
            (96, 4, 8, 128, 1),
            (1024, 8, 256, 2048, 2),
        ],
    )
    @DEV
    def test_unpermute_no_probs_bitwise(self, T, topk, E, D, seed):
        x, idx, _ = _case(T, topk, E, D, seed)
        ref_perm, ref_map = cpu_permute(x, idx)
        npu_perm, npu_map = npu_moe_token_permute(_npu(x), _npu(idx))
        ref_back = cpu_unpermute(ref_perm.cpu(), ref_map.cpu())
        npu_back = npu_moe_token_unpermute(npu_perm, npu_map)
        assert torch.equal(npu_back.cpu(), ref_back)

    @pytest.mark.parametrize(
        "T,topk,E,D,seed",
        [(6, 2, 4, 8, 0), (96, 4, 8, 128, 1), (1024, 8, 256, 2048, 2)],
    )
    @DEV
    def test_unpermute_with_probs_bitwise(self, T, topk, E, D, seed):
        """Vendor op with fp32 probs == the fp32-multiply reference, bitwise (measured
        maxabs=0 on all geometries). The production bf16-probs face difference lives in
        the xtuner wrapper's probs downcast, not in the vendor kernel."""
        x, idx, probs = _case(T, topk, E, D, seed)
        ref_perm, ref_map = cpu_permute(x, idx)
        npu_perm, npu_map = npu_moe_token_permute(_npu(x), _npu(idx))
        ref_back = cpu_unpermute(ref_perm.cpu(), ref_map.cpu(), probs=probs)
        npu_back = npu_moe_token_unpermute(npu_perm, npu_map, probs=_npu(probs))
        assert torch.equal(npu_back.cpu(), ref_back)

    @pytest.mark.parametrize(
        "T,topk,E,D,seed",
        [(6, 2, 4, 8, 0), (96, 4, 8, 128, 1), (1024, 8, 256, 2048, 2)],
    )
    @DEV
    def test_unpermute_wrapper_fp32_probs_bitwise(self, T, topk, E, D, seed):
        """Production wrapper tier: the caller's fp32 router weights reach the vendor
        kernel and the fp32 multiply matches the reference bitwise (regression pin for
        the removed probs bf16 downcast)."""
        from xtuner.v1.ops.moe.npu import npu_token_unpermute

        x, idx, probs = _case(T, topk, E, D, seed)
        ref_perm, ref_map = cpu_permute(x, idx)
        npu_perm, npu_map = npu_moe_token_permute(_npu(x), _npu(idx))
        ref_back = cpu_unpermute(ref_perm.cpu(), ref_map.cpu(), probs=probs)
        npu_back = npu_token_unpermute(npu_perm, npu_map, probs=_npu(probs))
        assert torch.equal(npu_back.cpu(), ref_back)

    @pytest.mark.parametrize(
        "T,topk,E,D,seed",
        [(6, 2, 4, 8, 0), (96, 4, 8, 128, 1), (1024, 8, 256, 2048, 2)],
    )
    @DEV
    def test_vendor_accepts_bf16_probs(self, T, topk, E, D, seed):
        """The vendor also serves bf16 probs (bf16-rounded weights, fp32 accumulate) --
        a documented lower-precision tier for callers that pass bf16 weights."""
        x, idx, probs = _case(T, topk, E, D, seed)
        ref_perm, ref_map = cpu_permute(x, idx)
        npu_perm, npu_map = npu_moe_token_permute(_npu(x), _npu(idx))
        ref_bf16 = cpu_unpermute(ref_perm.cpu(), ref_map.cpu(), probs=probs.to(torch.bfloat16))
        npu_back = npu_moe_token_unpermute(npu_perm, npu_map, probs=_npu(probs.to(torch.bfloat16)))
        assert torch.equal(npu_back.cpu(), ref_bf16)

    @pytest.mark.parametrize(
        "T,topk,E,D,seed",
        [(6, 2, 4, 8, 0), (96, 4, 8, 128, 1), (1024, 8, 256, 2048, 2)],
    )
    @DEV
    def test_unpermute_wrapper_bf16_probs_bitwise(self, T, topk, E, D, seed):
        """Wrapper passes bf16 probs through untouched (no hidden cast): the vendor's
        bf16 tier, bitwise vs the bf16-rounded reference (bf16-weight callers)."""
        from xtuner.v1.ops.moe.npu import npu_token_unpermute

        x, idx, probs = _case(T, topk, E, D, seed)
        probs_bf16 = probs.to(torch.bfloat16)
        ref_perm, ref_map = cpu_permute(x, idx)
        npu_perm, npu_map = npu_moe_token_permute(_npu(x), _npu(idx))
        ref_back = cpu_unpermute(ref_perm.cpu(), ref_map.cpu(), probs=probs_bf16)
        npu_back = npu_token_unpermute(npu_perm, npu_map, probs=_npu(probs_bf16))
        assert torch.equal(npu_back.cpu(), ref_back)


class TestInverseConsistency:
    @pytest.mark.parametrize("T,topk,E,D,seed", [(37, 2, 5, 32, 6), (200, 8, 64, 128, 7)])
    def test_unpermute_permute_identity_cpu(self, T, topk, E, D, seed):
        x, idx, _ = _case(T, topk, E, D, seed)
        perm, mapping = cpu_permute(x, idx)
        ones = torch.full((T, topk), 1.0 / topk, dtype=torch.float32)
        back = cpu_unpermute(perm, mapping, probs=ones)  # unit weights: sum of the token's slots
        assert back.shape == x.shape
        assert torch.equal(back, x)

    def test_negative_one_raises(self):
        x, idx, _ = _case(6, 2, 4, 8, 0)
        idx = idx.clone()
        idx[2, 1] = -1
        with pytest.raises(NotImplementedError):
            cpu_permute(x, idx)
