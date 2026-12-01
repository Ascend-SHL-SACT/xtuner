"""mHC op 契约的形状覆盖回归：每类 op 内自愈/守卫各配正例，确保对应 shape 正常。

当前契约：布局（非连续/非 fold）由 op 入口 contiguous 自愈，token=0 走空 grid 出
正确空结果，非 2D 在 shape 解包处响亮失败，w 任意 float dtype 由 hi-lo 拆分重构
（bwd d_w 按 leaf dtype 回传），collapse 的 HC 完全放开（bwd 经 HC_PAD+mask 支持
非 pow2），combine 的 post/comb 非 fold、out/res 非连续由入口归一。本文件逐类
正向验证 + 一个响亮失败边界。

TestNormLinearGenericShapes
    test_noncontig_x_and_w_served      非连续 x/w 融合面 vs fp32 参考带内一致
    test_zero_tokens_served            T=0 → 空输出（形状/无异常）
    test_bf16_fp16_w_served            bf16/fp16 w 由 hi-lo 拆分服务，带内一致
    test_3d_x_fails_loudly             非 2D 输入响亮报错（保留的响亮边界）
TestCollapseGenericShapes
    test_hc_1_3_16_served              hc∈{1,3,16}（含非 pow2）fwd 逐位、d_res 逐位、d_pre 带内
    test_fp16_served                   fp16 streams/pre → fp16 输出带内一致
    test_noncontig_and_nonfold_served  非连续 streams + 非 fold pre 融合面正确
TestRetainedGuardsProof
    test_w_width_mismatch_is_silently_wrong   w 宽失配（绕谓词直调）：静默错值，守卫不可取消
    test_n_not_1024_multiple_is_silently_wrong n 非 1024 倍数（rstd 尾块 OOB）：静默错值
    test_mix_over_128_rejected               MIX>128 UB 守卫：谓词拒绝（上界内正例并列）
    test_nonpow2_hc_sinkhorn_raises          M2 结构守卫：非 pow2 hc 响亮 raise
TestCombineGenericShapes
    test_hc_1_3_served                 hc∈{1,3} fwd/d_out/d_res 逐位 + fp64 梯度阈值
    test_fp16_served                   fp16 res/out + fp32 post/comb 逐位（与核同序参考）
    test_noncontig_and_nonfold_served  非连续 out/res + 非 fold post/comb 正确
"""

import os

import pytest
import torch

import xtuner.v1.module.decoder_layer.mhc as mhc_mod
import xtuner.v1.ops.mhc_fused as mhc
from xtuner.v1.ops.mhc_fused import hc_collapse, mhc_norm_linear
from xtuner.v1.utils.device import get_device


DEV = "npu" if get_device() == "npu" else "cpu"
_requires_npu = pytest.mark.skipif(DEV != "npu", reason="requires an NPU (fused triton kernels)")


def _combine_sequential_reference(post, comb, out, res, grad=None):
    """与 triton 核同序的手工参考：fp32 逐流 k 序累加 + 单次输出 dtype 舍入。

    返回 (new, d_out, d_res)；grad 给定时 d_post/d_comb 用 fp64 数学参考另行断言。
    """
    dtype = res.dtype
    new = post.float().unsqueeze(-1) * out.float().unsqueeze(-2)
    d_out = torch.zeros(*out.shape, dtype=torch.float32, device=out.device)
    for n in range(post.shape[-1]):
        # d_out 按 n 升序各加一次（勿放进 k 循环——每项会被加 hc 次）
        d_out = d_out + post[..., n].float().unsqueeze(-1) * grad[..., n, :].float()
    d_res = torch.empty(*res.shape, dtype=torch.float32, device=res.device)
    hc = res.shape[-2]
    for k in range(hc):
        new = new + comb[..., k, :].float().unsqueeze(-1) * res[..., k, :].float().unsqueeze(-2)
        dr = torch.zeros(*out.shape, dtype=torch.float32, device=out.device)
        for n in range(hc):
            dr = dr + comb[..., k, n].float().unsqueeze(-1) * grad[..., n, :].float()
        d_res[..., k, :] = dr
    return new.to(dtype), d_out.to(dtype), d_res.to(dtype)


class TestNormLinearGenericShapes:
    def _eager_reference(self, x2d, w, eps=1e-5):
        xf = x2d.float()
        rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
        return (xf * rstd) @ w.float().T

    @_requires_npu
    @pytest.mark.gpu
    def test_noncontig_x_and_w_served(self):
        """非连续 x（宽切片）与非连续 w（宽切片）走融合面，vs fp32 参考带内一致。"""
        T, n, mix = 66, 1024, 24
        torch.manual_seed(0)
        x_big = torch.randn(T, 2 * n, device=DEV, dtype=torch.bfloat16) * 2
        x2d = x_big[:, :n]  # 非连续
        assert not x2d.is_contiguous()
        w_big = torch.randn(mix, 2 * n, device=DEV, dtype=torch.float32) * 0.02
        w = w_big[:, :n]  # 非连续
        assert not w.is_contiguous()
        y = mhc_norm_linear(x2d, w, 1e-5)
        assert y.dtype == torch.float32 and y.shape == (T, mix)
        ref = self._eager_reference(x2d, w)
        assert (y.cpu() - ref.cpu()).abs().max().item() < 5e-5

    @_requires_npu
    @pytest.mark.gpu
    def test_zero_tokens_served(self):
        """T=0：空 grid 落正确空结果（形状/无异常）。"""
        x2d = torch.randn(0, 1024, device=DEV, dtype=torch.bfloat16)
        w = torch.randn(24, 1024, device=DEV, dtype=torch.float32)
        y = mhc_norm_linear(x2d, w, 1e-5)
        assert y.shape == (0, 24) and y.dtype == torch.float32

    @_requires_npu
    @pytest.mark.gpu
    @pytest.mark.parametrize("wdtype", [torch.bfloat16, torch.float16])
    def test_bf16_fp16_w_served(self, wdtype):
        """非 fp32 w（bf16/fp16）：hi-lo 拆分重构，vs fp32 参考带内一致。"""
        T, n, mix = 33, 1024, 24
        torch.manual_seed(1)
        x2d = torch.randn(T, n, device=DEV, dtype=torch.bfloat16) * 2
        w = (torch.randn(mix, n, device=DEV, dtype=torch.float32) * 0.02).to(wdtype)
        y = mhc_norm_linear(x2d, w, 1e-5)
        assert y.dtype == torch.float32 and y.shape == (T, mix)
        ref = self._eager_reference(x2d, w)
        assert (y.cpu() - ref.cpu()).abs().max().item() < 5e-5
        # 反向：d_w 按 leaf dtype 回传（autograd 契约）
        w_leaf = w.clone().requires_grad_(True)
        x_leaf = x2d.detach().clone().requires_grad_(True)
        mhc_norm_linear(x_leaf, w_leaf, 1e-5).sum().backward()
        assert w_leaf.grad is not None and w_leaf.grad.dtype == wdtype
        assert x_leaf.grad is not None and torch.isfinite(x_leaf.grad).all()

    @_requires_npu
    @pytest.mark.gpu
    def test_3d_x_fails_loudly(self):
        """保留的响亮边界：非 2D 输入在 shape 解包处报错（不静默、不静默换路）。"""
        x3d = torch.randn(2, 4, 1024, device=DEV, dtype=torch.bfloat16)
        w = torch.randn(24, 1024, device=DEV, dtype=torch.float32)
        with pytest.raises((ValueError, RuntimeError)):
            mhc_norm_linear(x3d, w, 1e-5)


class TestCollapseGenericShapes:
    @_requires_npu
    @pytest.mark.gpu
    @pytest.mark.parametrize("hc", [1, 3, 16])
    def test_hc_1_3_16_served(self, hc):
        """hc∈{1,3,16}（含非 pow2 与原下限外的 1）：fwd 逐位、d_res 逐位、d_pre 带内。"""
        B, T, D = 1, 131, 512
        torch.manual_seed(hc)
        pre = torch.rand(B, T, hc, device=DEV, dtype=torch.float32) + 0.1
        streams = torch.randn(B, T, hc, D, device=DEV, dtype=torch.bfloat16)
        grad = torch.randn(B, T, D, device=DEV, dtype=torch.bfloat16)

        p = pre.clone().requires_grad_(True)
        x = streams.clone().requires_grad_(True)
        y = hc_collapse(p, x)
        y.backward(grad)

        p_r = pre.clone().requires_grad_(True)
        x_r = streams.clone().requires_grad_(True)
        y_r = torch.sum(p_r.unsqueeze(-1) * x_r, dim=-2).to(streams.dtype)
        y_r.backward(grad)

        torch.testing.assert_close(y, y_r, atol=0, rtol=0)
        torch.testing.assert_close(x.grad, x_r.grad, atol=0, rtol=0)
        torch.testing.assert_close(p.grad, p_r.grad, atol=1e-4, rtol=1e-4)

    @_requires_npu
    @pytest.mark.gpu
    def test_fp16_served(self):
        """fp16 streams/pre：fp16 输出 vs eager 带内一致。"""
        B, T, hc, D = 1, 64, 4, 512
        torch.manual_seed(4)
        pre = (torch.rand(B, T, hc, device=DEV, dtype=torch.float32) + 0.1).to(torch.float16)
        streams = torch.randn(B, T, hc, D, device=DEV, dtype=torch.float16)
        y = hc_collapse(pre, streams)
        # 参考锚定 fp32 乘积（fp16×fp16 的 torch 乘积会先落 fp16；核是 fp32 乘加）
        ref = torch.sum(pre.float().unsqueeze(-1) * streams.float(), dim=-2).to(streams.dtype)
        assert y.dtype == torch.float16
        # fp32 归约序噪声在 fp16 舍入边界翻 1 ulp（≈2^-10 相对）；近零抵消元落
        # fp16 亚正常区，atol 给一个亚正常 ulp
        torch.testing.assert_close(y, ref, atol=1e-6, rtol=1e-2)

    @_requires_npu
    @pytest.mark.gpu
    def test_noncontig_and_nonfold_served(self):
        """非连续 streams（宽切片）+ 非 fold pre（转置视图）走融合面，vs eager 带内一致。"""
        B, T, hc, D = 1, 66, 4, 512
        torch.manual_seed(5)
        streams_big = torch.randn(B, T, hc, 2 * D, device=DEV, dtype=torch.bfloat16)
        streams = streams_big[..., :D]  # 非连续
        assert not streams.is_contiguous()
        pre_base = torch.rand(T, B, hc, device=DEV, dtype=torch.float32) + 0.1
        pre = pre_base.permute(1, 0, 2)  # 非 fold（stride(0)=hc != T*stride(1)）
        assert pre.stride(0) != T * pre.stride(1)
        y = hc_collapse(pre, streams)
        ref = torch.sum(pre.unsqueeze(-1) * streams, dim=-2).to(streams.dtype)
        torch.testing.assert_close(y, ref, atol=0, rtol=0)


class TestCollapseWorkRouting:
    """M3 分派的功率门：泛化面低于 ~2k streams（T*hc）路由 eager（固定网格地板下
    eager 更快，训练口径实测 0.59-0.69× vs 交叉后 1.47-4.42×）；hc4 任意尺寸保持
    融合（base 行为）。"""

    @staticmethod
    def _sentinel(*args, **kwargs):
        raise AssertionError("fused collapse called")

    @_requires_npu
    def test_small_generic_work_routes_eager(self, monkeypatch):
        monkeypatch.setattr(mhc_mod, "_hc_collapse", self._sentinel)
        hc, hid = 3, 32
        torch.manual_seed(0)
        x = torch.randn(1, 8, hc, hid, dtype=torch.bfloat16, device=DEV)
        y = mhc_mod.hc_pre(
            x,
            torch.randn((2 + hc) * hc, hc * hid, device=DEV),
            torch.randn(3, device=DEV),
            torch.randn((2 + hc) * hc, device=DEV),
            hc,
            20,
            1e-6,
        )[0]
        assert y.shape == (1, 8, hid)

    @_requires_npu
    def test_big_generic_work_keeps_fused(self, monkeypatch):
        monkeypatch.setattr(mhc_mod, "_hc_collapse", self._sentinel)
        hc, hid = 3, 32
        torch.manual_seed(0)
        x = torch.randn(1, 8192, hc, hid, dtype=torch.bfloat16, device=DEV)
        with pytest.raises(AssertionError, match="fused collapse"):
            mhc_mod.hc_pre(
                x,
                torch.randn((2 + hc) * hc, hc * hid, device=DEV),
                torch.randn(3, device=DEV),
                torch.randn((2 + hc) * hc, device=DEV),
                hc,
                20,
                1e-6,
            )

    @_requires_npu
    def test_hc4_any_size_keeps_fused(self, monkeypatch):
        monkeypatch.setattr(mhc_mod, "_hc_collapse", self._sentinel)
        hc, hid = 4, 32
        torch.manual_seed(0)
        x = torch.randn(1, 8, hc, hid, dtype=torch.bfloat16, device=DEV)
        with pytest.raises(AssertionError, match="fused collapse"):
            mhc_mod.hc_pre(
                x,
                torch.randn(24, hc * hid, dtype=torch.float32, device=DEV),
                torch.randn(3, device=DEV),
                torch.randn(24, device=DEV),
                hc,
                20,
                1e-6,
            )


class TestCombineGenericShapes:
    @_requires_npu
    @pytest.mark.gpu
    @pytest.mark.parametrize("hc", [1, 3])
    def test_hc_1_3_served(self, hc):
        """hc∈{1,3}（任意 HC 泛化）：fwd/d_out/d_res 与核同序参考逐位，d_post/d_comb 过 fp64 阈值。"""
        B, T, D = 1, 77, 1024
        torch.manual_seed(hc)
        post = torch.randn(B, T, hc, device=DEV, dtype=torch.float32)
        comb = torch.randn(B, T, hc, hc, device=DEV, dtype=torch.float32)
        out = torch.randn(B, T, D, device=DEV, dtype=torch.bfloat16)
        res = torch.randn(B, T, hc, D, device=DEV, dtype=torch.bfloat16)
        grad = torch.randn(B, T, hc, D, device=DEV, dtype=torch.bfloat16)

        p = post.clone().requires_grad_(True)
        c = comb.clone().requires_grad_(True)
        o = out.clone().requires_grad_(True)
        r = res.clone().requires_grad_(True)
        mhc._resolve_max_progs(res.device)
        new = mhc._HcCombineFunction.apply(p, c, o, r)
        new.backward(grad)

        new_ref, d_out_ref, d_res_ref = _combine_sequential_reference(post, comb, out, res, grad)
        torch.testing.assert_close(new, new_ref, atol=0, rtol=0)
        torch.testing.assert_close(o.grad, d_out_ref, atol=0, rtol=0)
        torch.testing.assert_close(r.grad, d_res_ref, atol=0, rtol=0)

        p64, c64, o64, r64, g64 = (t.detach().to("cpu").to(torch.float64) for t in (post, comb, out, res, grad))
        d_post_ref = torch.einsum("tnd,td->tn", g64[0], o64[0]).unsqueeze(0)
        d_comb_ref = torch.einsum("tkd,tnd->tkn", r64[0], g64[0]).unsqueeze(0)
        for actual, ref, name in ((p.grad, d_post_ref, "d_post"), (c.grad, d_comb_ref, "d_comb")):
            a = actual.detach().to("cpu").float()
            rel = ((a - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-30)).item()
            assert rel < 1e-6, f"hc={hc} {name} rel {rel:.3e} >= 1e-6"

    @_requires_npu
    @pytest.mark.gpu
    def test_fp16_served(self):
        """fp16 res/out + fp32 post/comb：store 走 element_ty，与核同序参考逐位一致。"""
        B, T, hc, D = 1, 64, 4, 512
        torch.manual_seed(6)
        post = torch.randn(B, T, hc, device=DEV, dtype=torch.float32)
        comb = torch.randn(B, T, hc, hc, device=DEV, dtype=torch.float32)
        out = torch.randn(B, T, D, device=DEV, dtype=torch.float16)
        res = torch.randn(B, T, hc, D, device=DEV, dtype=torch.float16)
        grad = torch.randn(B, T, hc, D, device=DEV, dtype=torch.float16)

        p = post.clone().requires_grad_(True)
        c = comb.clone().requires_grad_(True)
        o = out.clone().requires_grad_(True)
        r = res.clone().requires_grad_(True)
        new = mhc._HcCombineFunction.apply(p, c, o, r)
        new.backward(grad)

        new_ref, d_out_ref, d_res_ref = _combine_sequential_reference(post, comb, out, res, grad)
        assert new.dtype == torch.float16 and o.grad.dtype == torch.float16
        torch.testing.assert_close(new, new_ref, atol=0, rtol=0)
        torch.testing.assert_close(o.grad, d_out_ref, atol=0, rtol=0)
        torch.testing.assert_close(r.grad, d_res_ref, atol=0, rtol=0)

    @_requires_npu
    @pytest.mark.gpu
    def test_noncontig_and_nonfold_served(self):
        """非连续 out/res（宽切片）+ 非 fold post/comb（转置视图）走融合面，vs 核同序参考逐位。"""
        B, T, hc, D = 1, 66, 4, 512
        torch.manual_seed(7)
        out_big = torch.randn(B, T, 2 * D, device=DEV, dtype=torch.bfloat16)
        out = out_big[..., :D]  # 非连续
        res_big = torch.randn(B, T, hc, 2 * D, device=DEV, dtype=torch.bfloat16)
        res = res_big[..., :D]  # 非连续
        post_base = torch.randn(T, B, hc, device=DEV, dtype=torch.float32)
        post = post_base.permute(1, 0, 2)  # 非 fold
        comb_base = torch.randn(T, B, hc, hc, device=DEV, dtype=torch.float32)
        comb = comb_base.permute(1, 0, 2, 3)  # 非 fold
        grad = torch.randn(B, T, hc, D, device=DEV, dtype=torch.bfloat16)

        p = post.clone().requires_grad_(True)
        c = comb.clone().requires_grad_(True)
        o = out.clone().requires_grad_(True)
        r = res.clone().requires_grad_(True)
        new = mhc._HcCombineFunction.apply(p, c, o, r)
        new.backward(grad)

        new_ref, d_out_ref, d_res_ref = _combine_sequential_reference(post, comb, out, res, grad)
        torch.testing.assert_close(new, new_ref, atol=0, rtol=0)
        torch.testing.assert_close(o.grad, d_out_ref, atol=0, rtol=0)
        torch.testing.assert_close(r.grad, d_res_ref, atol=0, rtol=0)


_GUARD_PROOF = os.getenv("XTUNER_MHC_GUARD_PROOF", "0") == "1"
_requires_guard_proof = pytest.mark.skipif(
    not _GUARD_PROOF, reason="deliberate device-side OOB demo; opt in with XTUNER_MHC_GUARD_PROOF=1"
)


class TestRetainedGuardsProof:
    """保留守卫的危害证明（opt-in）：绕过谓词直调 op，演示被拦输入会**静默算错**——
    若取消守卫即静默出错而非崩溃，故不可取消。用例故意触发设备侧越界读，落点是
    分配器状态依赖的（slab 预铺只提高落在已映射内存的概率），故默认跳过；
    XTUNER_MHC_GUARD_PROOF=1 显式开启，且不应与其它用例同进程并发跑。"""

    @staticmethod
    def _lay_slab():
        # 64MB float32 slab：让相邻张量分配远离页边界，越界读落在已映射内存
        return torch.empty(16 * 1024 * 1024, device=DEV, dtype=torch.float32)

    @_requires_npu
    @_requires_guard_proof
    @pytest.mark.gpu
    def test_w_width_mismatch_is_silently_wrong(self):
        """w.shape[1] != n（调用方传错权重切片）：核按 j*N+k 裸读越过 w 尾部，
        产出与"前 n 列合理解读"不同的错值且不报错——静默危害成立。"""
        slab = self._lay_slab()
        T, n, mix = 64, 2048, 24
        torch.manual_seed(11)
        x2d = torch.randn(T, n, device=DEV, dtype=torch.bfloat16) * 2
        w = torch.randn(mix, n // 2, device=DEV, dtype=torch.float32) * 0.02  # 宽度少一半
        y = mhc._MhcNormLinearFn.apply(x2d, w, 1e-5)  # 绕过谓词直调
        assert y.shape == (T, mix)
        xf = x2d.float()
        rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5)
        ref = (xf * rstd) @ torch.nn.functional.pad(w.float(), (0, n - w.shape[1])).T
        assert not torch.allclose(y.cpu(), ref.cpu(), atol=1e-2), "越界读应产生错值（守卫危害成立）"
        del slab

    @_requires_npu
    @_requires_guard_proof
    @pytest.mark.gpu
    def test_n_not_1024_multiple_is_silently_wrong(self):
        """n=1536（非 1024 倍数）：rstd 核 static_range 尾块越界读 → 行均方错 →
        mixes 静默偏离 fp32 参考——n%1024 守卫不可取消。"""
        slab = self._lay_slab()
        T, n, mix = 64, 1536, 24
        torch.manual_seed(12)
        x2d = torch.randn(T, n, device=DEV, dtype=torch.bfloat16) * 2
        w = torch.randn(mix, n, device=DEV, dtype=torch.float32) * 0.02
        y = mhc._MhcNormLinearFn.apply(x2d, w, 1e-5)
        xf = x2d.float()
        rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5)
        ref = (xf * rstd) @ w.float().T
        assert not torch.allclose(y.cpu(), ref.cpu(), atol=1e-2), "rstd 尾块越界应产生错值（守卫危害成立）"
        del slab

    def test_mix_over_128_rejected(self):
        """MIX>128（UB 守卫）：谓词拒绝；边界 MIX=128 内正例并列。
        （MIX 远超 128 时 BiShengIR 编译期 UB overflow 崩溃——不在此活体演示，
        避免用例内分钟级编译与设备风险。）"""
        x2d = torch.randn(4, 1024, dtype=torch.bfloat16)
        assert not mhc.mhc_norm_linear_servable(x2d, torch.randn(129, 1024, dtype=torch.float32))
        assert mhc.mhc_norm_linear_servable(x2d, torch.randn(128, 1024, dtype=torch.float32))

    @_requires_npu
    @pytest.mark.gpu
    def test_nonpow2_hc_sinkhorn_raises(self):
        """M2 结构守卫：非 pow2 hc_mult 无核表达，响亮 raise 并指路 env=0。"""
        mixes = torch.randn(1, 8, (2 + 3) * 3, device=DEV, dtype=torch.float32)
        scale = torch.rand(3, device=DEV, dtype=torch.float32) + 0.5
        base = torch.randn((2 + 3) * 3, device=DEV, dtype=torch.float32) * 0.1
        with pytest.raises(ValueError, match="power of two"):
            mhc.hc_split_sinkhorn_fused(mixes, scale, base, 3, 20, 1e-6)
