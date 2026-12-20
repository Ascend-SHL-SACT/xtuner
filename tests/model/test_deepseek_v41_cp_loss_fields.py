"""DeepSeek-V4.1 CP loss remap: explicit ``sequence_fields`` declaration on loss kwargs.

TestSequenceFieldsDeclaration
    test_declared_fields_remap_and_skip_none: only declared sequence fields are permuted; None and undeclared fields stay.
    test_declared_non_sequence_field_raises: a declared field that is not a [B, local_width, ...] tensor raises ValueError.
    test_undeclared_sequence_tensor_raises: loss kwargs without sequence_fields holding a sequence tensor raises ValueError.
    test_undeclared_without_sequence_tensor_passes_through: without declaration or sequence tensors, the same ctx is returned.
    test_critic_kwargs_remaps_declared_fields: CriticLossKwargs declared fields are permuted and optional None fields stay.
    test_ce_loss_kwargs_remaps_labels_and_weight: existing CELossKwargs label and weight remapping is unchanged.
"""

from types import SimpleNamespace
from typing import ClassVar

import pytest
import torch

from xtuner.v1.loss.base_loss_ctx import BaseLossKwargs
from xtuner.v1.loss.ce_loss import CELossConfig
from xtuner.v1.loss.critic_loss import CriticLossConfig
from xtuner.v1.model.moe.deepseek_v41._cp_ops import remap_loss_ctx


class _DeclaredKwargs(BaseLossKwargs):
    labels: torch.Tensor
    weight: torch.Tensor | None = None
    aux: torch.Tensor | None = None
    untouched: torch.Tensor | None = None
    sequence_fields: ClassVar[tuple[str, ...]] = ("labels", "weight", "aux")


class _UndeclaredKwargs(BaseLossKwargs):
    labels: torch.Tensor
    scalar: torch.Tensor | None = None


class TestSequenceFieldsDeclaration:
    # Only declared sequence fields are permuted by the doc-chunk permutation; None and undeclared fields stay.
    def test_declared_fields_remap_and_skip_none(self):
        labels = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        weight = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80]], dtype=torch.float32)
        untouched = torch.arange(8, dtype=torch.float32).unsqueeze(0)
        ctx = SimpleNamespace(
            loss_kwargs=_DeclaredKwargs(labels=labels, weight=weight, aux=None, untouched=untouched)
        )
        permutation = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0])
        remapped = remap_loss_ctx(
            {"lm": ctx}, group=None, permutation=permutation, chunk=slice(2, 6), local_width=8
        )["lm"]
        # chunk slice(2, 6) takes original positions [5, 4, 3, 2] after the reversed permutation.
        assert torch.equal(remapped.loss_kwargs.labels, labels[:, [5, 4, 3, 2]])
        assert torch.equal(remapped.loss_kwargs.weight, weight[:, [5, 4, 3, 2]])
        assert remapped.loss_kwargs.aux is None
        assert torch.equal(remapped.loss_kwargs.untouched, untouched)
        assert torch.equal(ctx.loss_kwargs.labels, labels)

    # A declared sequence field that is not a [B, local_width, ...] tensor raises ValueError.
    def test_declared_non_sequence_field_raises(self):
        ctx = SimpleNamespace(loss_kwargs=_DeclaredKwargs(labels=torch.ones(1, 4), aux=torch.ones(4)))
        with pytest.raises(ValueError, match="declared a sequence field"):
            remap_loss_ctx(ctx, group=None, permutation=torch.arange(4), chunk=slice(0, 4), local_width=4)

    # Loss kwargs without sequence_fields holding a [B, local_width, ...] tensor raises ValueError naming sequence_fields.
    def test_undeclared_sequence_tensor_raises(self):
        ctx = SimpleNamespace(loss_kwargs=_UndeclaredKwargs(labels=torch.ones(1, 4)))
        with pytest.raises(ValueError, match="sequence_fields"):
            remap_loss_ctx(ctx, group=None, permutation=torch.arange(4), chunk=slice(0, 4), local_width=4)

    # Without sequence_fields and without sequence tensors, ctx passes through unchanged (same object).
    def test_undeclared_without_sequence_tensor_passes_through(self):
        # Neither a 2-D tensor with shape[1] != local_width nor a scalar tensor triggers sequence remapping.
        ctx = SimpleNamespace(loss_kwargs=_UndeclaredKwargs(labels=torch.ones(1, 2), scalar=torch.tensor(3.0)))
        returned = remap_loss_ctx(ctx, group=None, permutation=torch.arange(4), chunk=slice(0, 4), local_width=4)
        assert returned is ctx

    # CriticLossKwargs declared fields are permuted; optional None fields stay.
    def test_critic_kwargs_remaps_declared_fields(self):
        labels = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        returns = torch.arange(8, dtype=torch.float32).unsqueeze(0)
        loss_ctx = CriticLossConfig().build(
            {"shifted_labels": labels, "returns": returns}, sp_mesh=None, device="cpu"
        )
        permutation = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0])
        remapped = remap_loss_ctx(
            {"value": loss_ctx}, group=None, permutation=permutation, chunk=slice(2, 6), local_width=8
        )["value"]
        assert torch.equal(remapped.loss_kwargs.shifted_labels, labels[:, [5, 4, 3, 2]])
        assert torch.equal(remapped.loss_kwargs.returns, returns[:, [5, 4, 3, 2]])
        assert torch.equal(remapped.loss_kwargs.loss_weight, loss_ctx.loss_kwargs.loss_weight[:, [5, 4, 3, 2]])
        assert remapped.loss_kwargs.old_values is None

    # Existing CELossKwargs shifted_labels and loss_weight remapping is unchanged.
    def test_ce_loss_kwargs_remaps_labels_and_weight(self):
        labels = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        loss_ctx = CELossConfig(mode="chunk", chunk_size=4).build(
            {"shifted_labels": labels}, sp_mesh=None, device="cpu"
        )
        permutation = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0])
        remapped = remap_loss_ctx(
            {"lm": loss_ctx}, group=None, permutation=permutation, chunk=slice(2, 6), local_width=8
        )["lm"]
        assert torch.equal(remapped.loss_kwargs.shifted_labels, labels[:, [5, 4, 3, 2]])
        assert torch.equal(remapped.loss_kwargs.loss_weight, loss_ctx.loss_kwargs.loss_weight[:, [5, 4, 3, 2]])
