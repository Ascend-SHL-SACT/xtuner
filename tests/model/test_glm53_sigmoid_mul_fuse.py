"""GLM-5.3 KDA ``o_norm`` gated-norm fused kernel regression tests.

The default ``rms_norm_gated`` NPU face runs the fp32 regime with the whole
chain fused into one triton kernel per direction (:func:`fused_rms_norm_gated`).
Any norm-axis width is served (masked tiles; column-tile loops beyond the
512-lane tile cap), bf16/fp16/fp32 inputs are all fused, and non-contiguous
inputs are normalized by copy. The fused face is bitwise-equal on NPU to the
canonical pure-torch face for pow2 widths up to 512 lanes and near-bitwise for
every other width: every kernel op is elementwise or a last-dim mean/sum
(lowered to the same backend intrinsics as aclnn), and the kernels pin the
canonical backward's grouping with runtime-mask select barriers so the
backend's expression reassociation cannot regroup anything. ``dgamma`` is
accumulation-order class (global row reduction, order-opaque on both sides).

TestRmsNormGatedBitwise(@pytest.mark.gpu) -- the fully fused fp32-regime gated
    rms-norm (:func:`fused_rms_norm_gated`, backing the default
    ``rms_norm_gated`` face): ``out``/``dx``/``dg`` bitwise and ``dgamma``
    accumulation-order-equal vs the canonical pure-torch reference with full
    autograd. Covers the production o_norm shape, allocator poisoning, other
    norm-axis widths, fp32 and fp16 inputs, non-contiguous normalization, the
    mixed-dtype routing, and the run-to-run determinism contract.
"""

import pytest
import torch

from xtuner.v1.ops.act_fn import _rms_norm_gated_ok, fused_rms_norm_gated
from xtuner.v1.utils.device import get_device


DEVICE = get_device()


def _assert_bitwise(got: torch.Tensor, ref: torch.Tensor, msg: str) -> None:
    """Assert the fused lane matches the pure-torch reference bit for bit.

    Every kernel op is elementwise or a last-dim reduction, and the triton wheel
    lowers both to the same backend intrinsics as aclnn; the kernels pin the
    eager chain's grouping with runtime-mask select barriers so the backend's
    expression reassociation cannot regroup anything.

    Args:
        got (torch.Tensor): Fused output or gradient.
        ref (torch.Tensor): Pure-torch reference.
        msg (str): Assertion message prefix.
    """
    mism = int((got != ref).sum().item())
    assert mism == 0, f"{msg}: {mism}/{got.numel()} elements differ from the pure-torch reference"


def _gated_reference_vs_fused(
    x: torch.Tensor,
    g: torch.Tensor,
    w: torch.Tensor,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Run the canonical pure-torch (=0) face and the fully fused face, full autograd.

    Compares :func:`xtuner.v1.ops.kda.npu_backend.torch_rms_norm_gated` (the
    canonical reference the env-0 face serves) against
    :func:`fused_rms_norm_gated` for the forward output and all three gradients
    (``dx``, ``dg``, ``dgamma``). Both lanes use ``torch.ones_like(out)`` as the
    seed gradient.

    Args:
        x (torch.Tensor): Input ``[..., C]`` (bf16, contiguous).
        g (torch.Tensor): Gate, same shape as ``x`` (bf16, contiguous).
        w (torch.Tensor): Norm scale ``[C]`` (fp32).

    Returns:
        tuple: ``(out_eager, out_fused, dx_eager, dx_fused, dg_eager, dg_fused, dgamma_eager, dgamma_fused)``.
    """
    eps = 1e-5
    from xtuner.v1.ops.kda.npu_backend import torch_rms_norm_gated

    x_e = x.detach().clone().requires_grad_(True)
    g_e = g.detach().clone().requires_grad_(True)
    w_e = w.detach().clone().requires_grad_(True)
    out_e = torch_rms_norm_gated(x_e, g_e, w_e, eps)
    out_e.backward(torch.ones_like(out_e))

    x_f = x.detach().clone().requires_grad_(True)
    g_f = g.detach().clone().requires_grad_(True)
    w_f = w.detach().clone().requires_grad_(True)
    out_f = fused_rms_norm_gated(x_f, g_f, w_f, eps)
    out_f.backward(torch.ones_like(out_f))

    assert x_e.grad is not None and g_e.grad is not None and w_e.grad is not None
    assert x_f.grad is not None and g_f.grad is not None and w_f.grad is not None
    return out_e, out_f, x_e.grad, x_f.grad, g_e.grad, g_f.grad, w_e.grad, w_f.grad


def _assert_dgamma_near_bitwise(got: torch.Tensor, ref: torch.Tensor, msg: str) -> None:
    """Assert the atomic-accumulated dgamma matches at fp32 accumulation-order scale.

    ``dgamma`` is a random-walk sum over all rows; its face residual is the
    accumulation order (fp32 atomics vs the aclnn backward's own order), so the
    assertion is scale-relative rather than absolute.

    Args:
        got (torch.Tensor): Fused dgamma ``[C]`` (fp32).
        ref (torch.Tensor): Eager dgamma ``[C]`` (fp32).
        msg (str): Assertion message prefix.
    """
    denom = float(ref.to(torch.float32).abs().max().item()) + 1.0
    rel = float((got.to(torch.float32) - ref.to(torch.float32)).abs().max().item()) / denom
    assert rel <= 1e-4, f"{msg}: dgamma relative diff {rel:.3e} exceeds 1e-4"


@pytest.mark.gpu
class TestRmsNormGatedBitwise:
    def test_o_norm_shape_full_face_near_bitwise(self) -> None:
        shape = [1, 131072, 8, 128]
        x = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        g = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        w = (1.0 + 0.1 * torch.randn(shape[-1], device=DEVICE)).to(torch.float32)
        out_e, out_f, dx_e, dx_f, dg_e, dg_f, dgamma_e, dgamma_f = _gated_reference_vs_fused(x, g, w)
        _assert_bitwise(out_f, out_e, "full-face forward")
        _assert_bitwise(dx_f, dx_e, "full-face dx")
        _assert_bitwise(dg_f, dg_e, "full-face dg")
        _assert_dgamma_near_bitwise(dgamma_f, dgamma_e, "full-face dgamma")

    def test_small_shape_full_face_no_unwritten_rows(self) -> None:
        shape = [1, 8192, 8, 128]
        x = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        g = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        w = (1.0 + 0.1 * torch.randn(shape[-1], device=DEVICE)).to(torch.float32)
        out_e, out_f, dx_e, dx_f, dg_e, dg_f, dgamma_e, dgamma_f = _gated_reference_vs_fused(x, g, w)
        _assert_bitwise(out_f, out_e, "small full-face forward")
        _assert_bitwise(dx_f, dx_e, "small full-face dx")
        _assert_bitwise(dg_f, dg_e, "small full-face dg")
        _assert_dgamma_near_bitwise(dgamma_f, dgamma_e, "small full-face dgamma")

        # allocator poisoning: any row the kernel forgets to write stays NaN
        poison = torch.full((x.numel(),), float("nan"), dtype=torch.bfloat16, device=DEVICE)
        del poison
        got = fused_rms_norm_gated(x, g, w, 1e-5)
        assert not torch.isnan(got.float()).any(), "unwritten rows left in dst"

    def test_fp16_full_face_bitwise(self) -> None:
        shape = [1, 8192, 8, 128]
        x = torch.randn(shape, dtype=torch.float16, device=DEVICE)
        g = torch.randn(shape, dtype=torch.float16, device=DEVICE)
        w = (1.0 + 0.1 * torch.randn(shape[-1], device=DEVICE)).to(torch.float32)
        out_e, out_f, dx_e, dx_f, dg_e, dg_f, dgamma_e, dgamma_f = _gated_reference_vs_fused(x, g, w)
        assert out_f.dtype == torch.float16
        _assert_bitwise(out_f, out_e, "fp16 full-face forward")
        _assert_bitwise(dx_f, dx_e, "fp16 full-face dx")
        _assert_bitwise(dg_f, dg_e, "fp16 full-face dg")
        _assert_dgamma_near_bitwise(dgamma_f, dgamma_e, "fp16 full-face dgamma")

    def test_deterministic_except_dgamma_accumulation_order(self) -> None:
        # the kernel is run-to-run deterministic in out/dx/dg; dgamma's global row
        # reduction goes through fp32 atomics and is only accumulation-order stable
        shape = [1, 8192, 8, 128]
        x = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        g = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        w = (1.0 + 0.1 * torch.randn(shape[-1], device=DEVICE)).to(torch.float32)
        grads = []
        for _ in range(2):
            x_l = x.clone().requires_grad_(True)
            g_l = g.clone().requires_grad_(True)
            w_l = w.clone().requires_grad_(True)
            out = fused_rms_norm_gated(x_l, g_l, w_l, 1e-5)
            out.backward(torch.ones_like(out))
            grads.append((out.detach().clone(), x_l.grad.clone(), g_l.grad.clone(), w_l.grad.clone()))
        (out0, dx0, dg0, dgamma0), (out1, dx1, dg1, dgamma1) = grads
        assert torch.equal(out1, out0), "forward is run-to-run nondeterministic"
        assert torch.equal(dx1, dx0), "dx is run-to-run nondeterministic"
        assert torch.equal(dg1, dg0), "dg is run-to-run nondeterministic"
        denom = float(dgamma0.abs().max().item()) + 1.0
        rel = float((dgamma1 - dgamma0).abs().max().item()) / denom
        assert rel <= 1e-4, f"dgamma run-to-run relative diff {rel:.3e} exceeds 1e-4"

    @pytest.mark.parametrize("c", [96, 384, 768, 1024])
    def test_other_widths_near_bitwise(self, c: int) -> None:
        # any norm-axis width is served: masked tiles for non-pow2 widths,
        # column-tile loops beyond the 512-lane tile cap; non-pow2 and multi-tile
        # reductions keep a deterministic order that is near-bitwise (not
        # verified bitwise) against the pure-torch face
        shape = [1, 2048, 4, c]
        x = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        g = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        w = (1.0 + 0.1 * torch.randn(c, device=DEVICE)).to(torch.float32)
        from xtuner.v1.ops.kda.npu_backend import torch_rms_norm_gated

        x_e = x.clone().requires_grad_(True)
        g_e = g.clone().requires_grad_(True)
        w_e = w.clone().requires_grad_(True)
        out_e = torch_rms_norm_gated(x_e, g_e, w_e, 1e-5)
        out_e.backward(torch.ones_like(out_e))
        x_f = x.clone().requires_grad_(True)
        g_f = g.clone().requires_grad_(True)
        w_f = w.clone().requires_grad_(True)
        out_f = fused_rms_norm_gated(x_f, g_f, w_f, 1e-5)
        out_f.backward(torch.ones_like(out_f))
        mism_out = int((out_f != out_e).sum().item())
        mism_dx = int((x_f.grad != x_e.grad).sum().item())
        mism_dg = int((g_f.grad != g_e.grad).sum().item())
        assert mism_out / out_f.numel() < 1e-4, f"width {c} out mismatch {mism_out}"
        assert mism_dx / out_f.numel() < 1e-4, f"width {c} dx mismatch {mism_dx}"
        assert mism_dg / out_f.numel() < 1e-4, f"width {c} dg mismatch {mism_dg}"
        assert float((out_f.float() - out_e.float()).abs().max().item()) <= 2e-2, f"width {c} out maxabs"
        _assert_dgamma_near_bitwise(w_f.grad, w_e.grad, f"width {c} dgamma")

    @pytest.mark.parametrize("c", [64, 512])
    def test_pow2_widths_bitwise(self, c: int) -> None:
        shape = [1, 8192, 8, c]
        x = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        g = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        w = (1.0 + 0.1 * torch.randn(c, device=DEVICE)).to(torch.float32)
        out_e, out_f, dx_e, dx_f, dg_e, dg_f, dgamma_e, dgamma_f = _gated_reference_vs_fused(x, g, w)
        _assert_bitwise(out_f, out_e, f"pow2 {c} forward")
        _assert_bitwise(dx_f, dx_e, f"pow2 {c} dx")
        _assert_bitwise(dg_f, dg_e, f"pow2 {c} dg")
        _assert_dgamma_near_bitwise(dgamma_f, dgamma_e, f"pow2 {c} dgamma")

    def test_fp32_input_bitwise(self) -> None:
        shape = [1, 8192, 8, 128]
        x = torch.randn(shape, dtype=torch.float32, device=DEVICE)
        g = torch.randn(shape, dtype=torch.float32, device=DEVICE)
        w = (1.0 + 0.1 * torch.randn(shape[-1], device=DEVICE)).to(torch.float32)
        out_e, out_f, dx_e, dx_f, dg_e, dg_f, dgamma_e, dgamma_f = _gated_reference_vs_fused(x, g, w)
        assert out_f.dtype == torch.float32
        _assert_bitwise(out_f, out_e, "fp32 full-face forward")
        _assert_bitwise(dx_f, dx_e, "fp32 full-face dx")
        _assert_bitwise(dg_f, dg_e, "fp32 full-face dg")
        _assert_dgamma_near_bitwise(dgamma_f, dgamma_e, "fp32 full-face dgamma")

    def test_non_contiguous_inputs_normalized_bitwise(self) -> None:
        c = 128
        wide = [1, 8192, 8, c * 2]
        xb = torch.randn(wide, dtype=torch.bfloat16, device=DEVICE)
        gb = torch.randn(wide, dtype=torch.bfloat16, device=DEVICE)
        x_nc = xb[:, :, :, ::2]
        g_nc = gb[:, :, :, ::2]
        assert not x_nc.is_contiguous() and not g_nc.is_contiguous()
        w = (1.0 + 0.1 * torch.randn(c, device=DEVICE)).to(torch.float32)
        got = fused_rms_norm_gated(x_nc, g_nc, w, 1e-5)
        ref = fused_rms_norm_gated(x_nc.contiguous(), g_nc.contiguous(), w, 1e-5)
        assert torch.equal(got, ref), "non-contiguous normalization changed the result"

    def test_mixed_dtypes_route_to_reference(self) -> None:
        # mixed x/g dtypes shift the fp32-store rounding (verified unsupported),
        # so the gate refuses them and rms_norm_gated routes to the torch face
        shape = [1, 512, 4, 128]
        x = torch.randn(shape, dtype=torch.float32, device=DEVICE)
        g = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        w = (1.0 + 0.1 * torch.randn(128, device=DEVICE)).to(torch.float32)
        from xtuner.v1.ops.kda.npu_backend import rms_norm_gated, torch_rms_norm_gated

        assert not _rms_norm_gated_ok(x, g, w), "gate should reject mixed x/g dtypes"
        got = rms_norm_gated(x, g, w, eps=1e-5)
        ref = torch_rms_norm_gated(x, g, w, 1e-5)
        assert torch.equal(got, ref), "mixed-dtype routing diverged from the torch face"
