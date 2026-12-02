"""GLM-5.3 mHC 融合 norm+linear（mhc_norm_linear triton）契约、对拍与 grid 封顶回归测试。

``mhc_norm_linear`` 用恒等式 ``mixes = (x @ (w_hi + w_lo + w_lo2).T) * rstd``（无权重 RMSNorm 的
per-row 标量 rstd 提出投影外；fp32 master 权重在 autograd Function 里拆成三段 bf16，每 k-tile
三次 MMA 共享一次 x 读；重构逐位精确）
替换 eager 的 fp32 物化链；N 不是 1024 倍数（rstd 核
BLOCK_D=1024 硬约束，K/D tile 128/512 随之满足）或 x dtype/连续性不满足时
:func:`mhc_norm_linear_servable` 返回 False 交回调用方回 eager 链。梯度由 autograd Function
``_MhcNormLinearFn`` 手写反传给出：
d_x = (dm@w)*inv - x*(<g,x>)*inv^3/N，d_w = (dm*inv).T @ x（fp32）。

门职责分层：op 只提供纯 fused 入口 + 契约谓词（不判设备）；env 开关与设备路由（进程级
``get_device``，进程内判一次）在模块层 ``mhc.py`` 的 ``hc_pre`` 分派条件里。

TestMhcNormLinearServable
    test_width_gate_requires_multiple_of_1024: N=512/768（虽整除 256/128）-> False。
    test_retained_shape_contract_gates: x 非 bf16 / w 宽失配 / MIX 超 128 / n 非 1024 倍数
        -> False（非连续、T=0、w dtype 已放开为 op 内自愈，正向见 test_glm53_hc_generic_shapes）。
    test_valid_contract_passes_predicate: 契约对（x bf16 + w fp32 master）-> True。
    test_cpu_inputs_pass_contract_predicate: 谓词不判设备，CPU 契约张量 -> True
        （设备路由在模块层进程级完成，见 TestMhcNormLinearRouting）。
TestMhcNormLinearRouting
    test_env_flag_off_routes_hc_pre_eager: MHC_NORM_LINEAR_FUSED=False 时 hc_pre 走
        eager 链（与手动 eager 管线紧对拍），翻回 True 后回到融合面（带内一致）。
TestMhcNormLinearNumeric
    test_forward_matches_fp32_math_reference: 前向 vs (x*rstd) @ w.T 的 fp32 数学参考，
        maxabs < 5e-5（实测 ~5e-6 @ mixes std ~0.6）。
    test_backward_matches_autograd_reference: 手写反传 d_x/d_w vs eager fp32 链 autograd，
        误差由输出 bf16 量化地板主导。
    test_backward_honors_needs_input_grad: 只开 x 或只开 w 梯度时另一路返回 None 且结果一致。
TestMhcNormLinearPersistentGrid
    test_forward_matches_fp32_reference_persistent_grid: 发射 grid 封顶 _MAX_PROGS 后
        tokens 超发射程序数（4096）与生产宽度 n=8192 的前向对拍——漏处理的行/T-tile 输出来自
        torch.empty 未初始化内存，对拍必炸，对拍本身即覆盖完整性检测。
    test_backward_matches_autograd_reference_persistent_grid: 同形状手写反传对拍；核内
        跨步循环的多轮迭代路径由 n=8192 形状覆盖。

注：原 ``TestMhcNormLinearIntegration``（Glm53HyperConnection 整模块对拍）随 #95 合并
删除该类而作废——decoder 层（mhc.py）现直接接线 mhc_fused，无独立模块边界可对拍。
"""

import pytest
import torch

import xtuner.v1.module.decoder_layer.mhc as mhc_mod
from xtuner.v1.ops.fp32_linear import fp32_linear
from xtuner.v1.ops.mhc_fused import mhc_norm_linear, mhc_norm_linear_servable
from xtuner.v1.utils.device import get_device


DEVICE = get_device()
_requires_accelerator = pytest.mark.skipif(DEVICE != "npu", reason="requires an NPU (fused triton kernels)")


def _mhc_args(tokens: int, n: int, mix: int, dtype: torch.dtype = torch.bfloat16) -> tuple[torch.Tensor, torch.Tensor]:
    """生产量级入参：x ~ N(0, 4)、w ~ N(0, 4e-4)（mixes std ~0.6）；w 为 fp32 master。"""
    torch.manual_seed(0)
    x2d = torch.randn(tokens, n, device=DEVICE, dtype=dtype) * 2
    w = torch.randn(mix, n, device=DEVICE, dtype=torch.float32) * 0.02
    return x2d, w


def _mhc_reference(x2d: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """fp32 数学参考：mixes = (x2d * rstd_row) @ w.T，rstd = 1/sqrt(mean(x^2) + eps)。"""
    xf = x2d.float()
    rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * rstd) @ w.float().T


def _assert_grad_close(g_f: torch.Tensor, g_r: torch.Tensor, name: str) -> None:
    """bf16 梯度对拍：范数相对差 < 0.02 且 max/std < 0.1（d_x 由输出 bf16 量化地板主导）。"""
    g_f32, g_r32 = g_f.float(), g_r.float()
    abs_diff = (g_f32 - g_r32).abs()
    norm_rel = (abs_diff.norm() / g_r32.norm().clamp_min(1e-8)).item()
    max_over_std = (abs_diff.max() / g_r32.std().clamp_min(1e-3)).item()
    assert norm_rel < 0.02 and max_over_std < 0.1, (name, norm_rel, max_over_std)


def _hc_pre_eager_reference(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    iters: int,
    eps: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """hc_pre 的 eager 参考面（rms_norm fp32 + fp32_linear + split-sinkhorn + 求和）。"""
    shape = x.size()
    x_flat = x.flatten(2)
    flat_normed = torch.nn.functional.rms_norm(x_flat.float(), (x_flat.size(-1),), weight=None, eps=norm_eps)
    mixes = fp32_linear(flat_normed, hc_fn, block_size=0)
    pre, post, comb = mhc_mod.hc_split_sinkhorn(mixes, hc_scale, hc_base, 4, iters, eps)
    y = torch.sum(pre.unsqueeze(-1) * x_flat.view(shape), dim=-2)
    return y.to(x.dtype), post, comb


class TestMhcNormLinearServable:
    """契约谓词（不判设备，设备路由在模块层进程级完成）。"""

    def test_width_gate_requires_multiple_of_1024(self) -> None:
        """N 非 1024 倍数（512/768，即使整除 256/128）-> False（rstd 核 BLOCK_D=1024 硬约束）。"""
        for n in (512, 768):
            x2d = torch.randn(4, n, dtype=torch.bfloat16)
            w = torch.randn(24, n, dtype=torch.float32)
            assert not mhc_norm_linear_servable(x2d, w), n

    def test_retained_shape_contract_gates(self) -> None:
        """保留守卫（op 无法自愈的三类 + x dtype 能力限制）-> False：x 非 bf16
        （tl.dot dtype 配对）、w 宽失配（静默 OOB）、MIX 超 128（UB 硬崩）、
        n 非 1024 倍数（OOB 尾读）。已取消项（非连续、T=0、w 非 fp32）已转为
        op 内自愈，正向覆盖见 tests/model/test_glm53_hc_generic_shapes.py。"""
        x2d = torch.randn(4, 1024, dtype=torch.bfloat16)
        assert not mhc_norm_linear_servable(x2d.half(), torch.randn(24, 1024, dtype=torch.float32))
        assert not mhc_norm_linear_servable(x2d, torch.randn(24, 2048, dtype=torch.float32))
        assert not mhc_norm_linear_servable(
            torch.randn(4, 512, dtype=torch.bfloat16), torch.randn(24, 512, dtype=torch.float32)
        )
        assert not mhc_norm_linear_servable(x2d, torch.randn(129, 1024, dtype=torch.float32))
        assert mhc_norm_linear_servable(x2d, torch.randn(128, 1024, dtype=torch.float32))

    def test_valid_contract_passes_predicate(self) -> None:
        """契约对（x bf16 + w fp32 master）-> True。"""
        x2d, w = _mhc_args(33, 1024, 24)
        assert mhc_norm_linear_servable(x2d, w)

    def test_cpu_inputs_pass_contract_predicate(self) -> None:
        """谓词不判设备：CPU 契约张量 -> True（设备路由在模块层进程级完成）。"""
        x2d = torch.randn(4, 1024, dtype=torch.bfloat16, device="cpu")
        w = torch.randn(24, 1024, dtype=torch.float32, device="cpu")
        assert mhc_norm_linear_servable(x2d, w)


class TestMhcNormLinearRouting:
    """模块层路由：env 开关在 hc_pre 分派条件里消费（进程级设备路由随进程，不可单测切换）。"""

    @_requires_accelerator
    @pytest.mark.gpu
    def test_env_flag_off_routes_hc_pre_eager(self, monkeypatch) -> None:
        """MHC_NORM_LINEAR_FUSED=False -> hc_pre 走 eager 链（紧对拍手动 eager 管线）。"""
        torch.manual_seed(0)
        shape = (1, 8, 4, 256)
        x = torch.randn(*shape, device=DEVICE, dtype=torch.bfloat16) * 2
        hc_fn = torch.randn(24, 1024, device=DEVICE, dtype=torch.float32) * 0.02
        hc_scale = torch.randn(3, device=DEVICE, dtype=torch.float32)
        hc_base = torch.randn(24, device=DEVICE, dtype=torch.float32) * 0.02

        monkeypatch.setattr(mhc_mod, "_MHC_NORM_LINEAR_FUSED", False)
        y_off, post_off, comb_off = mhc_mod.hc_pre(x, hc_fn, hc_scale, hc_base, 4, 20, 1e-6)
        y_ref, post_ref, comb_ref = _hc_pre_eager_reference(x, hc_fn, hc_scale, hc_base, 20, 1e-6, 1e-6)
        assert y_off.dtype == torch.bfloat16 and y_off.shape == shape[:2] + (shape[3],)
        assert (y_off.float() - y_ref.float()).abs().max().item() < 1e-6
        assert (post_off.float() - post_ref.float()).abs().max().item() < 1e-7
        assert (comb_off.float() - comb_ref.float()).abs().max().item() < 1e-7

        # 翻回 True：回到融合面（mixes 的 fp32 求和序差异 -> 带内一致，非逐位）。
        monkeypatch.setattr(mhc_mod, "_MHC_NORM_LINEAR_FUSED", True)
        y_on, _, _ = mhc_mod.hc_pre(x, hc_fn, hc_scale, hc_base, 4, 20, 1e-6)
        assert (y_on.float() - y_off.float()).abs().max().item() < 1e-3


class TestMhcNormLinearNumeric:
    """fused 前向 / 手写反传 vs fp32 数学参考的对拍（NPU）。"""

    @_requires_accelerator
    @pytest.mark.gpu
    @pytest.mark.parametrize(("tokens", "n", "mix"), [(33, 1024, 24), (64, 2048, 24), (1, 1024, 4), (130, 1024, 24)])
    def test_forward_matches_fp32_math_reference(self, tokens: int, n: int, mix: int) -> None:
        """前向 == (x*rstd) @ w.T 的 fp32 参考（T 非块倍数 / MIX 非 2 幂 / N 跨 rstd 块）。"""
        x2d, w = _mhc_args(tokens, n, mix)
        y = mhc_norm_linear(x2d, w, 1e-5)
        assert y.dtype == torch.float32 and y.shape == (tokens, mix)
        ref = _mhc_reference(x2d.cpu(), w.cpu(), 1e-5)
        abs_diff = (y.cpu() - ref).abs()
        assert abs_diff.max().item() < 5e-5, abs_diff.max().item()
        norm_rel = (abs_diff.norm() / ref.norm()).item()
        assert norm_rel < 2e-5, norm_rel

    @_requires_accelerator
    @pytest.mark.gpu
    @pytest.mark.parametrize(("tokens", "n", "mix"), [(33, 1024, 24), (1, 1024, 4), (130, 1024, 24)])
    def test_backward_matches_autograd_reference(self, tokens: int, n: int, mix: int) -> None:
        """手写反传 vs eager fp32 链 autograd：d_x 误差由输出 bf16 量化地板主导。"""
        x2d, w = _mhc_args(tokens, n, mix)
        x_leaf = x2d.detach().clone().requires_grad_(True)
        w_leaf = w.detach().clone().requires_grad_(True)
        y = mhc_norm_linear(x_leaf, w_leaf, 1e-5)
        dm = torch.randn_like(y)
        y.backward(dm)
        assert x_leaf.grad is not None and w_leaf.grad is not None
        x_r = x2d.detach().clone().requires_grad_(True)
        w_r = w.detach().clone().requires_grad_(True)
        _mhc_reference(x_r, w_r, 1e-5).backward(dm)
        assert x_r.grad is not None and w_r.grad is not None
        _assert_grad_close(x_leaf.grad, x_r.grad, "d_x")
        _assert_grad_close(w_leaf.grad, w_r.grad, "d_w")

    @_requires_accelerator
    @pytest.mark.gpu
    def test_backward_honors_needs_input_grad(self) -> None:
        """只开 x（w 不要求梯度）或只开 w 时另一路梯度为 None，开启路与参考一致。"""
        x2d, w = _mhc_args(33, 1024, 24)
        dm = torch.randn(33, 24, device=DEVICE, dtype=torch.float32)

        x_only = x2d.detach().clone().requires_grad_(True)
        y = mhc_norm_linear(x_only, w.detach().clone(), 1e-5)
        y.backward(dm)
        x_r = x2d.detach().clone().requires_grad_(True)
        w_r = w.detach().clone().requires_grad_(True)
        _mhc_reference(x_r, w_r, 1e-5).backward(dm)
        assert x_only.grad is not None and x_r.grad is not None
        _assert_grad_close(x_only.grad, x_r.grad, "d_x")

        w_only = w.detach().clone().requires_grad_(True)
        y2 = mhc_norm_linear(x2d.detach().clone(), w_only, 1e-5)
        y2.backward(dm)
        w_r2 = w.detach().clone().requires_grad_(True)
        _mhc_reference(x2d.detach().clone(), w_r2, 1e-5).backward(dm)
        assert w_only.grad is not None and w_r2.grad is not None
        _assert_grad_close(w_only.grad, w_r2.grad, "d_w")


class TestMhcNormLinearPersistentGrid:
    """持久化 grid 契约回归：发射 grid 封顶 _MAX_PROGS + 核内跨步循环恢复全覆盖。

    TRITON_ALL_BLOCKS_PARALLEL=1 时 Ascend triton launcher 把 blockNum 钳到物理核数；
    发射 grid 封顶后每程序 ``for blk in range(pid, total, nprogs)`` 跨步循环恢复
    全覆盖（每行 / 每 T-tile / 每 D-tile 归约都在单程序内按原顺序完成，数学不变）。
    输出张量均为 torch.empty：若某行 / T-tile / D-tile 被漏处理，其输出停留在
    未初始化内存上，对 fp32 参考的对拍必然爆掉——对拍本身即覆盖完整性检测，无需
    专门钩子。
    """

    @_requires_accelerator
    @pytest.mark.gpu
    @pytest.mark.parametrize(
        ("tokens", "n", "mix", "max_tol", "norm_tol"),
        [
            (1536, 2048, 24, 5e-5, 2e-5),  # T-tile=24 恰好整除：每程序恰好 1 轮的边界
            (1537, 2048, 24, 5e-5, 2e-5),  # T-tile=25：尾 tile 部分行
            (4096, 2048, 24, 5e-5, 2e-5),  # T-tile=64 > 发射 cap 48：pid 0-15 两轮的多轮边界
            (2048, 8192, 24, 2e-4, 5e-5),  # 生产宽度 n=8192：fwd grid=32 单轮（dfn 由 bwd 覆盖）
            (4096, 8192, 24, 2e-4, 5e-5),  # 生产宽度 x T-tile=64 超发射程序数：fwd/dx/rstd 多轮
        ],
    )
    def test_forward_matches_fp32_reference_persistent_grid(
        self, tokens: int, n: int, mix: int, max_tol: float, norm_tol: float
    ) -> None:
        """tokens 超帽 / 边界 / 生产宽度下前向 vs fp32 数学参考（漏行 = 未初始化内存必炸）。

        实测 maxabs：n<=2048 ~7e-6、n=8192 ~3e-5（fp32 求和顺序差随 sum|terms|~N*w_std 增长），
        阈值留 >6x 余量。
        """
        x2d, w = _mhc_args(tokens, n, mix)
        y = mhc_norm_linear(x2d, w, 1e-5)
        assert y.dtype == torch.float32 and y.shape == (tokens, mix)
        ref = _mhc_reference(x2d.cpu(), w.cpu(), 1e-5)
        abs_diff = (y.cpu() - ref).abs()
        assert abs_diff.max().item() < max_tol, abs_diff.max().item()
        norm_rel = (abs_diff.norm() / ref.norm()).item()
        assert norm_rel < norm_tol, norm_rel

    @_requires_accelerator
    @pytest.mark.gpu
    @pytest.mark.parametrize(
        ("tokens", "n", "mix"),
        [(1536, 2048, 24), (1537, 2048, 24), (4096, 2048, 24), (2048, 8192, 24), (4096, 8192, 24)],
    )
    def test_backward_matches_autograd_reference_persistent_grid(self, tokens: int, n: int, mix: int) -> None:
        """同形状手写反传 vs eager fp32 链 autograd；核内跨步多轮路径由生产宽度形状覆盖。

        实测误差由输出 bf16 量化地板主导（d_x 输出与 x 同 dtype 契约）。
        """
        x2d, w = _mhc_args(tokens, n, mix)
        x_leaf = x2d.detach().clone().requires_grad_(True)
        w_leaf = w.detach().clone().requires_grad_(True)
        y = mhc_norm_linear(x_leaf, w_leaf, 1e-5)
        dm = torch.randn_like(y)
        y.backward(dm)
        assert x_leaf.grad is not None and w_leaf.grad is not None
        x_r = x2d.detach().clone().requires_grad_(True)
        w_r = w.detach().clone().requires_grad_(True)
        _mhc_reference(x_r, w_r, 1e-5).backward(dm)
        assert x_r.grad is not None and w_r.grad is not None
        _assert_grad_close(x_leaf.grad, x_r.grad, "d_x")
        _assert_grad_close(w_leaf.grad, w_r.grad, "d_w")
