"""ViT family face-alignment tests (V1 RMSNorm / V2 rotary / V3 attention / V4 SiLU).

Production faces (launcher XTUNER_VIT_FUSED_NORM/ROTARY/SKIP_RECOMPUTE=1):
  V1  ``weight * npu_rms_norm(x, ones)`` (gamma=ones preserves the eager two-rounding
      structure: fp32 normalize+cast inside the kernel, bf16 affine after)
  V2  ``npu_rotary_mul`` on fp32-upcast inputs (recorded bitwise vs eager)
  V3  ``flash_attn_varlen_func`` -> ``npu_fusion_attention`` (TND, non-causal per-image
      attention), vs the b face ``eager_attention`` (bf16 matmuls, fp32 softmax upcast,
      dense block-diagonal full mask)
  V4  ``npu_silu`` == ``F.silu`` (same aclnn kernel)

Assertions:
  V2/V4 bitwise; V1 within 1 bf16 ulp per element (the fp32 rstd reduction-order
  band); V3 -- both faces within the bf16 output-storage band of an fp64 ground
  truth with zero signed bias (the #176-style discriminator), i.e. the well-known
  flash-vs-eager band is independent bf16 rounding, not an error signal.
"""

import pytest
import torch
import torch_npu  # noqa: F401
from torch.nn import functional as F

from xtuner.v1.ops.attn_imp import eager_attention
from xtuner.v1.ops.flash_attn.npu import npu_flash_varlen_attn as flash_attn_varlen_func
from xtuner.v1.ops.rms_norm import npu_rms_norm

HEAD_DIM, SCALE = 128, 128**-0.5
V3_GEOMETRIES = [
    ([129, 257, 63], 8),   # odd sizes, H8
    ([511, 1023, 4096], 32),  # longer docs, H32
]


def _vit_qkv(device, docs, heads, seed=11):
    torch.manual_seed(seed)
    s = sum(docs)
    cu = torch.tensor([0] + torch.tensor(docs).cumsum(0).tolist(), dtype=torch.int32, device=device)
    q = torch.randn(1, heads, s, HEAD_DIM, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, heads, s, HEAD_DIM, device=device, dtype=torch.bfloat16)
    v = torch.randn(1, heads, s, HEAD_DIM, device=device, dtype=torch.bfloat16)
    return q, k, v, cu


def _fp64_truth(q, k, v, cu_cpu):
    """fp64 per-document full attention (the ViT bidirectional contract)."""
    q64, k64, v64 = q[0].cpu().double(), k[0].cpu().double(), v[0].cpu().double()  # [H, S, D]
    heads = q64.shape[0]
    outs = []
    for beg, end in zip(cu_cpu[:-1], cu_cpu[1:]):
        head_outs = []
        for h in range(heads):
            scores = (q64[h, beg:end] @ k64[h, beg:end].transpose(0, 1)) * SCALE
            probs = torch.softmax(scores, dim=-1)
            head_outs.append(probs @ v64[h, beg:end])
        outs.append(torch.stack(head_outs, dim=1))  # [T_seg, H, D]
    return torch.cat(outs, 0)


def _well_cond(arm, ref):
    """Well-conditioned relative-error stats vs an fp64 reference."""
    d = (arm.double() - ref).abs()
    thr = ref.abs().amax() * 1e-2
    well = ref.abs() > thr
    rel = d[well] / ref.abs()[well].clamp_min(1e-30)
    if rel.numel() > 2_000_000:  # NPU torch.quantile caps at 16M elements
        sel = torch.randint(0, rel.numel(), (2_000_000,), device=rel.device)
        rel = rel[sel]
    bias = ((arm.double() - ref)[well] / ref.abs()[well].clamp_min(1e-30)).mean()
    bitwise = (arm.double() == ref).double().mean().item()
    return {"median": rel.median().item(), "p99": torch.quantile(rel.float(), 0.99).item(),
            "bias": bias.item(), "norm": (d.norm() / ref.norm()).item(), "bitwise": bitwise}


class TestV4SiluBitwise:
    def test_npu_silu_equals_fsilu(self):
        x = torch.randn(8192, 4096, device="npu", dtype=torch.bfloat16) * 3
        assert torch.equal(torch_npu_silu(x), F.silu(x))


def torch_npu_silu(x):
    import torch_npu

    return torch_npu.npu_silu(x)


class TestV2RotaryBitwise:
    def test_fused_rotary_equals_eager(self):
        from xtuner.v1.model.compose.glm53.modeling_vision import (
            _vit_rotary_fused_npu,
            apply_rotary_pos_emb_vision,
            rotate_half,
        )

        torch.manual_seed(12)
        seq, hd = 1024, 64
        q = torch.randn(seq, 1, hd, device="npu", dtype=torch.bfloat16)
        k = torch.randn(seq, 1, hd, device="npu", dtype=torch.bfloat16)
        cos = torch.randn(seq, hd, device="npu", dtype=torch.bfloat16)
        sin = torch.randn(seq, hd, device="npu", dtype=torch.bfloat16)
        q_f, k_f = _vit_rotary_fused_npu(q, k, cos, sin)
        # eager branch math (apply_rotary_pos_emb_vision's else path), inline to keep
        # the env flag out of the assertion
        qf, kf = q.float(), k.float()
        c, s = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
        q_e = ((qf * c) + (rotate_half(qf) * s)).to(q.dtype)
        k_e = ((kf * c) + (rotate_half(kf) * s)).to(k.dtype)
        assert torch.equal(q_f, q_e) and torch.equal(k_f, k_e)


class TestV1RmsNormBand:
    def test_fused_rms_norm_within_one_bf16_ulp(self):
        """The fused kernel's fp32 rstd differs from torch's reduction by ~1 fp32 ulp;
        the bf16 outputs may differ by up to 1 bf16 ulp on rounding boundaries."""
        torch.manual_seed(13)
        for rows in (4096, 8192):
            x = torch.randn(rows, 4096, device="npu", dtype=torch.bfloat16)
            ones = torch.ones(4096, device="npu", dtype=torch.bfloat16)
            # the kernel contract is the NORMALIZED output: the affine weight* is the
            # identical torch op in both paths and would rescale the ulp ratio by
            # |weight|/|norm|, so the comparison isolates the normalized values
            fused_norm = npu_rms_norm(x, ones, 1e-6)
            xf = x.float()
            eager_norm = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
            d = (fused_norm.float() - eager_norm.float()).abs()
            ulp = eager_norm.float().abs() * 2**-7  # one bf16 ulp of the normalized value
            assert (d <= ulp * 1.01).all(), (
                f"{rows} rows: {(d > ulp * 1.01).sum().item()} elements beyond 1 bf16 ulp; "
                f"max_ratio={(d / ulp.clamp_min(1e-30)).max().item():.3f}"
            )


class TestV3AttentionBand:
    @pytest.mark.skipif(not torch.npu.is_available(), reason="requires NPU")
    @pytest.mark.parametrize("docs,heads", V3_GEOMETRIES)
    def test_faces_within_bf16_band_of_fp64(self, docs, heads):
        """c1 (npu_fusion_attention) and b (eager_attention) are each within the bf16
        output-storage band of the fp64 definition, with zero signed bias -- the
        flash-vs-eager band is independent bf16 rounding, not an error signal."""
        q, k, v, cu = _vit_qkv("npu", docs, heads)
        cu_cpu = cu.cpu().tolist()
        softmax_scale = SCALE

        b_out = eager_attention(
            q, k, v, cu, softmax_scale, causal=False,
            cu_seqlens_k=cu, max_seqlen_q=max(docs), max_seqlen_k=max(docs),
        )["raw_output"].squeeze(0)  # [S, H, D] bf16

        q_t = q.transpose(1, 2).squeeze(0)
        k_t = k.transpose(1, 2).squeeze(0)
        v_t = v.transpose(1, 2).squeeze(0)
        c1_out = flash_attn_varlen_func(
            q_t, k_t, v_t,
            cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=max(docs), max_seqlen_k=max(docs),
            softmax_scale=softmax_scale, causal=False,
        )  # [S, H, D] bf16 (non-causal TND)

        ref = _fp64_truth(q, k, v, cu_cpu)
        stats = {}
        for name, arm in (("b (eager bf16-matmul)", b_out), ("c1 (npu_fusion_attention)", c1_out)):
            stats[name] = _well_cond(arm.cpu(), ref)  # stats on CPU: NPU lacks true fp64
        # both faces sit in the bf16 band; the vendor kernel is the MORE accurate arm
        # (fp32 internals vs the eager face's bf16 QK^T/PV matmuls)
        b_m, c_m = stats["b (eager bf16-matmul)"], stats["c1 (npu_fusion_attention)"]
        assert b_m["norm"] < 1e-2 and c_m["norm"] < 5e-3, (b_m, c_m)
        assert abs(b_m["bias"]) < 1e-4 and abs(c_m["bias"]) < 1e-4, (b_m["bias"], c_m["bias"])
        assert c_m["norm"] <= b_m["norm"] * 1.1, "vendor must stay no-worse than the eager face"
        print(f"V3 band: b norm={b_m['norm']:.2e} median={b_m['median']:.2e} bias={b_m['bias']:+.1e}; "
              f"c1 norm={c_m['norm']:.2e} median={c_m['median']:.2e} bias={c_m['bias']:+.1e}")
        # arms-vs-truth pins imply |c1-b| <= |c1-R| + |b-R| (~7.5e-3 norm); assert the
        # triangle bound so a future kernel regression still trips this test
        d = (b_out.float() - c1_out.float()).abs()
        pair_norm = d.norm().item() / b_out.float().norm().item()
        assert pair_norm < 1e-2, pair_norm
