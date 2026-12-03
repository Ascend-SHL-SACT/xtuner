"""Face-gate tests: XTUNER_MOE_GATED_ACT_FORCE_EAGER dispatch + the fused-vs-face
clamped-SwiGLU numeric relation on the gate-passing geometry.

The env is resolved once at import into ``act_fn._GATED_ACT_FORCE_EAGER`` (never on the
hot path); tests flip the module constant to drive both arms in one process.

The fused kernels run the fp32 regime (every intermediate stays fp32, one store cast);
the canonical reference is the pure-torch fp32 face (``_TorchClampedSiluFn``), not the
retired bf16-materialized eager chain. Judgment tiers (bf16 geometry in this file;
the fp16/fp32 tiers live in tests/model/test_glm53_gated_act_fuse.py):
  - forward fused vs face: torch.equal (bitwise)
  - backward du vs face: torch.equal (bitwise); dg: fma-fusion residual -- unequal
    fraction < 1e-4 and every unequal element within 1 bf16 ulp
"""

import pytest
import torch
from torch.nn import functional as F

import xtuner.v1.ops.act_fn as act_fn
from xtuner.v1.ops.act_fn import _GatedClampedSiluFn, get_gated_act_fn
from xtuner.v1.ops.act_fn import _TorchClampedSiluFn as face_fn


DEV = pytest.mark.skipif(not torch.npu.is_available(), reason="requires NPU")

LIMIT = 7.0


def _case(rows=1024, c=512, seed=0):
    """Gate-passing geometry (bf16, contiguous, C % 512 == 0) with clamp tails engaged."""
    g = torch.Generator().manual_seed(seed)
    gate = (torch.randn(rows, c, generator=g) * 4).to(torch.bfloat16).npu()
    up = (torch.randn(rows, c, generator=g) * 4).to(torch.bfloat16).npu()
    assert (gate.float().abs() > LIMIT).any() and (up.float().abs() > LIMIT).any()
    return gate, up


def _eager(gate, up, limit=LIMIT):
    return F.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


class TestDispatchGate:
    @DEV
    def test_default_dispatch_runs_fused_kernel(self, monkeypatch: pytest.MonkeyPatch):
        """Unset env (module constant False): the fused triton kernel serves the pair."""
        monkeypatch.setattr(act_fn, "_GATED_ACT_FORCE_EAGER", False)
        gate, up = _case()
        real_apply = _GatedClampedSiluFn.apply
        calls = []

        def counting(*args, **kwargs):
            calls.append(1)
            return real_apply(*args, **kwargs)

        monkeypatch.setattr(_GatedClampedSiluFn, "apply", counting)
        out = get_gated_act_fn("silu", LIMIT)(gate, up)
        assert len(calls) == 1, "default dispatch must take the fused kernel"
        assert torch.equal(out, real_apply(gate, up, LIMIT))

    @DEV
    def test_force_eager_env_skips_fused(self, monkeypatch: pytest.MonkeyPatch):
        """Env=1 (module constant True): the whole dispatch serves the eager anchor face;
        the fused kernel is never invoked and the output is the eager chain bitwise."""
        monkeypatch.setattr(act_fn, "_GATED_ACT_FORCE_EAGER", True)
        gate, up = _case()
        real_apply = _GatedClampedSiluFn.apply
        calls = []

        def counting(*args, **kwargs):
            calls.append(1)
            return real_apply(*args, **kwargs)

        monkeypatch.setattr(_GatedClampedSiluFn, "apply", counting)
        out = get_gated_act_fn("silu", LIMIT)(gate, up)
        assert len(calls) == 0, "forced-eager dispatch must never invoke the fused kernel"
        assert torch.equal(out, _eager(gate, up))


class TestFaceParity:
    @pytest.mark.parametrize("rows,c,seed", [(1024, 512, 0), (96, 1024, 1), (33, 512, 2)])
    @DEV
    def test_forward_bitwise(self, rows, c, seed):
        """Fused triton kernel vs canonical fp32 face: torch.equal (bitwise)."""
        gate, up = _case(rows, c, seed)
        fused = _GatedClampedSiluFn.apply(gate, up, LIMIT)
        assert torch.equal(fused, face_fn.apply(gate, up, LIMIT))

    @pytest.mark.parametrize("rows,c,seed", [(1024, 512, 3), (96, 1024, 4)])
    @DEV
    def test_backward_ulp_band(self, rows, c, seed):
        """Backward grads vs the canonical face: du bitwise; dg fma-fusion residual
        (unequal fraction < 1e-4, every unequal element within 1 bf16 ulp)."""
        gate, up = _case(rows, c, seed)
        cotan = torch.randn(rows, c, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16).npu()

        g_f, u_f = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
        _GatedClampedSiluFn.apply(g_f, u_f, LIMIT).backward(cotan)
        g_e, u_e = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
        face_fn.apply(g_e, u_e, LIMIT).backward(cotan)

        for name, a, b, bound in (("d_gate", g_f.grad, g_e.grad, 1e-4), ("d_up", u_f.grad, u_e.grad, 0.0)):
            af, bf = a.float(), b.float()
            unequal = a != b
            frac = unequal.float().mean().item()
            assert frac <= bound, (name, frac)
            if unequal.any():
                # 1 bf16 ulp of the reference value, computed via nextafter in fp32
                step = (torch.nextafter(bf.abs(), torch.full_like(bf, float("inf"))) - bf.abs()).clamp_min(1e-30)
                within = ((af - bf).abs() <= step)[unequal]
                assert within.all(), (name, f"element beyond 1 bf16 ulp: {int((~within).sum())}")


class TestRegimeSwitch:
    """XTUNER_NPU_FUSED_CLAMPED_ACT (=0 face / =1 fused) 的分派与两臂等价性，及 FORCE_EAGER 优先级。"""

    @DEV
    def test_regime_zero_routes_to_face(self, monkeypatch: pytest.MonkeyPatch):
        """=0（模块常量 False）：两个入口都走 canonical torch face，融合核零调用。"""
        monkeypatch.setattr(act_fn, "_FUSED_CLAMPED_ACT", False)
        gate, up = _case()
        calls = []
        real_pair = _GatedClampedSiluFn.apply

        def counting_pair(*args, **kwargs):
            calls.append(1)
            return real_pair(*args, **kwargs)

        monkeypatch.setattr(_GatedClampedSiluFn, "apply", counting_pair)
        out = get_gated_act_fn("silu", LIMIT)(gate, up)
        assert calls == [], "=0 must not invoke the fused kernel (separate layout)"
        assert torch.equal(out, face_fn.apply(gate, up, LIMIT))

        fused_x = torch.cat([gate, up], dim=-1)
        real_fused = act_fn._ClampedSwigluFusedFn.apply

        def counting_fused(*args, **kwargs):
            calls.append(1)
            return real_fused(*args, **kwargs)

        monkeypatch.setattr(act_fn._ClampedSwigluFusedFn, "apply", counting_fused)
        out2 = act_fn.npu_clamped_swiglu_bitexact(fused_x, -1, LIMIT)
        assert len(calls) == 0, "=0 must not invoke the fused kernel (fused layout)"
        assert torch.equal(out2, act_fn._TorchClampedSwigluFaceFn.apply(fused_x, -1, LIMIT))

    @DEV
    def test_regime_arms_match(self, monkeypatch: pytest.MonkeyPatch):
        """=1（默认）vs =0：fwd/du 两臂逐位一致，dg 落在声明的 1-bf16-ulp 残差带内。"""
        w = torch.ones(1024, 512, dtype=torch.bfloat16).npu()
        grads = {}
        for flag in (True, False):
            monkeypatch.setattr(act_fn, "_FUSED_CLAMPED_ACT", flag)
            gate, up = _case(1024, 512, 3)
            gf, uf = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
            get_gated_act_fn("silu", LIMIT)(gf, uf).backward(w)
            grads[flag] = (gf.grad.clone(), uf.grad.clone())
        (dg1, du1), (dg0, du0) = grads[True], grads[False]
        assert torch.equal(du1, du0)
        unequal = dg1 != dg0
        assert unequal.float().mean().item() <= 1e-4, "dg residual band exceeded"

    @DEV
    def test_force_eager_overrides_regime(self, monkeypatch: pytest.MonkeyPatch):
        """FORCE_EAGER=1 优先于 regime 旋钮：退役 eager 链服务，融合核零调用。"""
        monkeypatch.setattr(act_fn, "_GATED_ACT_FORCE_EAGER", True)
        monkeypatch.setattr(act_fn, "_FUSED_CLAMPED_ACT", True)
        gate, up = _case()
        calls = []
        real_pair = _GatedClampedSiluFn.apply

        def counting_pair(*args, **kwargs):
            calls.append(1)
            return real_pair(*args, **kwargs)

        monkeypatch.setattr(_GatedClampedSiluFn, "apply", counting_pair)
        out = get_gated_act_fn("silu", LIMIT)(gate, up)
        assert calls == [], "forced-eager must bypass the fused kernel regardless of regime"
        assert torch.equal(out, _eager(gate, up))
