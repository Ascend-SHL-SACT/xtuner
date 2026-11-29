"""N4/N5 face-gate tests: XTUNER_MOE_GATED_ACT_FORCE_EAGER dispatch + the fused-vs-eager
clamped-SwiGLU numeric relation on the gate-passing geometry.

The env is resolved once at import into ``act_fn._GATED_ACT_FORCE_EAGER`` (never on the
hot path); tests flip the module constant to drive both arms in one process.

Judgment tiers (the established N4/N5 conclusions, re-pinned here):
  - forward fused vs eager: torch.equal (bitwise)
  - backward: unequal fraction < 1e-6 and every unequal element within 1 bf16 ulp
"""

import pytest
import torch
from torch.nn import functional as F

import xtuner.v1.ops.act_fn as act_fn
from xtuner.v1.ops.act_fn import _GatedClampedSiluFn, get_gated_act_fn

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
        """Fused triton kernel vs eager 4-op chain: torch.equal (the N4/N5 forward conclusion)."""
        gate, up = _case(rows, c, seed)
        fused = _GatedClampedSiluFn.apply(gate, up, LIMIT)
        assert torch.equal(fused, _eager(gate, up))

    @pytest.mark.parametrize("rows,c,seed", [(1024, 512, 3), (96, 1024, 4)])
    @DEV
    def test_backward_ulp_band(self, rows, c, seed):
        """Backward grads: unequal fraction < 1e-6, every unequal element within 1 bf16 ulp."""
        gate, up = _case(rows, c, seed)
        cotan = torch.randn(rows, c, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16).npu()

        g_f, u_f = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
        _GatedClampedSiluFn.apply(g_f, u_f, LIMIT).backward(cotan)
        g_e, u_e = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
        _eager(g_e, u_e).backward(cotan)

        for name, a, b in (("d_gate", g_f.grad, g_e.grad), ("d_up", u_f.grad, u_e.grad)):
            af, bf = a.float(), b.float()
            unequal = a != b
            frac = unequal.float().mean().item()
            assert frac < 1e-6, (name, frac)
            if unequal.any():
                # 1 bf16 ulp of the reference value, computed via nextafter in fp32
                step = (torch.nextafter(bf.abs(), torch.full_like(bf, float("inf"))) - bf.abs()).clamp_min(1e-30)
                within = ((af - bf).abs() <= step)[unequal]
                assert within.all(), (name, f"element beyond 1 bf16 ulp: {int((~within).sum())}")
