"""mHC HC 泛化回归：collapse 与 sinkhorn 在 hc_mult≠4（pow2）下的融合面 vs eager 参考。

combine 的 HC∈{2,8} 回归在 tests/ops/test_hc_combine_fp32_math.py；本文件覆盖 M2/M3：
- collapse：fwd 与 eager 内联求和逐位一致（static_range k 序保序，任意 HC）；bwd d_res
  逐位（pre·g 逐元素 bf16 舍入），d_pre 为 D-chunk 归约带内一致（tl.sum ≠ torch 序）。
- sinkhorn：HC=4 生产 lane 核不动（verbatim MindSpeed 面）；HC∈{2,8} 走 HC 泛化瓦片面
  ——pre/post 与 eager 逐位（逐元素 sigmoid/线性），comb 带内一致（瓦片归约序 ≠ torch
  归约序，fp32 噪声带，非逐位）；d_mixes 带内一致（bwd 重放自身面，O(eps) 公式项范式，
  与 HC=4 面同类）；hc_scale/hc_base 梯度走 atomic 累计（运行间 ±ULP），不比对。
"""

import pytest
import torch

from xtuner.v1.module.decoder_layer.mhc import hc_split_sinkhorn
from xtuner.v1.ops.mhc_fused import hc_collapse, hc_split_sinkhorn_fused
from xtuner.v1.utils.device import get_device


DEV = "npu" if get_device() == "npu" else "cpu"
_requires_npu = pytest.mark.skipif(DEV != "npu", reason="requires an NPU (fused triton kernels)")


class TestCollapseGenericHC:
    @_requires_npu
    @pytest.mark.gpu
    @pytest.mark.parametrize("hc", [2, 4, 8])
    def test_collapse_matches_eager(self, hc):
        """fwd 逐位 vs eager 内联求和（HC=4 为既有生产契约，2/8 为泛化新契约）；
        bwd d_res 逐位、d_pre 带内。T=131 走尾 tile，D=512 走多 chunk。"""
        B, T, D = 1, 131, 512
        torch.manual_seed(hc)
        pre = torch.rand(B, T, hc, device=DEV, dtype=torch.float32) + 0.1
        streams = torch.randn(B, T, hc, D, device=DEV, dtype=torch.bfloat16)
        grad = torch.randn(B, T, D, device=DEV, dtype=torch.bfloat16)

        p = pre.clone().requires_grad_(True)
        x = streams.clone().requires_grad_(True)
        y = hc_collapse(p, x)
        assert y.shape == (B, T, D) and y.dtype == torch.bfloat16
        y.backward(grad)

        p_r = pre.clone().requires_grad_(True)
        x_r = streams.clone().requires_grad_(True)
        y_r = torch.sum(p_r.unsqueeze(-1) * x_r, dim=-2).to(streams.dtype)
        y_r.backward(grad)

        torch.testing.assert_close(y, y_r, atol=0, rtol=0)
        torch.testing.assert_close(x.grad, x_r.grad, atol=0, rtol=0)
        torch.testing.assert_close(p.grad, p_r.grad, atol=1e-4, rtol=1e-4)


class TestSinkhornGenericHC:
    @_requires_npu
    @pytest.mark.gpu
    @pytest.mark.parametrize("hc", [2, 8])
    def test_sinkhorn_matches_eager(self, hc):
        """HC 泛化瓦片面 vs eager hc_split_sinkhorn：pre/post 逐位，comb/d_mixes 带内
        （瓦片归约序 ≠ torch 归约序）。BS=514 非 group=32 倍数，走 bwd row_pad 分支。"""
        B, S = 2, 514
        feat = (2 + hc) * hc
        torch.manual_seed(hc)
        mixes = torch.randn(B, S, feat, device=DEV, dtype=torch.float32)
        scale = torch.rand(3, device=DEV, dtype=torch.float32) + 0.5
        base = torch.randn(feat, device=DEV, dtype=torch.float32) * 0.1

        pre_f, post_f, comb_f = hc_split_sinkhorn_fused(mixes, scale, base, hc, 20, 1e-6)
        pre_e, post_e, comb_e = hc_split_sinkhorn(mixes, scale, base, hc, 20, 1e-6)
        assert pre_f.shape == pre_e.shape and comb_f.shape == comb_e.shape
        torch.testing.assert_close(pre_f, pre_e, atol=0, rtol=0)
        torch.testing.assert_close(post_f, post_e, atol=0, rtol=0)
        torch.testing.assert_close(comb_f, comb_e, atol=1e-5, rtol=1e-5)

        mixes_f = mixes.clone().requires_grad_(True)
        pre_f2, post_f2, comb_f2 = hc_split_sinkhorn_fused(mixes_f, scale, base, hc, 20, 1e-6)
        (pre_f2.square().mean() + post_f2.square().mean() + comb_f2.square().mean()).backward()
        assert mixes_f.grad is not None

        mixes_e = mixes.clone().requires_grad_(True)
        pre_e2, post_e2, comb_e2 = hc_split_sinkhorn(mixes_e, scale, base, hc, 20, 1e-6)
        (pre_e2.square().mean() + post_e2.square().mean() + comb_e2.square().mean()).backward()
        assert mixes_e.grad is not None
        torch.testing.assert_close(mixes_f.grad, mixes_e.grad, atol=1e-4, rtol=1e-3)
