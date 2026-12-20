# Copyright (c) OpenMMLab. All rights reserved.
"""Make the reference modules read their parameters as plain tensors.

Under expert parallelism, FSDP2 hands the unsharded non-expert parameters back
as ``Replicate`` ``DTensor``s (the parameter is whole on every rank, so the
unwrap is a local view and communicates nothing; the gradient reaches the
``DTensor`` and XTuner reduces it, as it does for every XTuner module). The
reference modules read their parameters raw, and ``torch_npu`` and ``aten``
reject an operator called with mixed plain-tensor and ``DTensor`` arguments.
The two reference classes that read parameters directly are wrapped here to
unwrap them first; their math is untouched.
"""

import contextlib
from collections.abc import Iterator

import torch.nn as nn
from torch.distributed.tensor import DTensor

from xtuner.v1.utils.dtensor import materialize_full


@contextlib.contextmanager
def _materialized(module: nn.Module, names: tuple[str, ...]) -> Iterator[None]:
    """Let a module read the named parameters or buffers as plain tensors."""
    saved_parameters = {name: module._parameters[name] for name in names if name in module._parameters}
    saved_buffers = {name: module._buffers[name] for name in names if name in module._buffers}
    for name, parameter in saved_parameters.items():
        if isinstance(parameter, DTensor):
            module._parameters[name] = materialize_full(parameter, name=name)
    for name, buffer in saved_buffers.items():
        if isinstance(buffer, DTensor):
            module._buffers[name] = materialize_full(buffer, name=name)
    try:
        yield
    finally:
        module._parameters.update(saved_parameters)
        module._buffers.update(saved_buffers)


def _install() -> None:
    from torchtitan_npu.override.common.rms_norm import AscRMSNorm
    from torchtitan_npu.patches.torchtitan.models.common.linear import BatchedLinear

    if not getattr(AscRMSNorm.forward, "_xtuner_dtensor_safe", False):
        original_rms_norm = AscRMSNorm.forward

        def forward(self, x):  # type: ignore[no-untyped-def]
            with _materialized(self, ("weight",)):
                return original_rms_norm(self, x)

        forward._xtuner_dtensor_safe = True  # type: ignore[attr-defined]
        AscRMSNorm.forward = forward  # type: ignore[method-assign]

    if not getattr(BatchedLinear.forward, "_xtuner_dtensor_safe", False):
        original_batched = BatchedLinear.forward

        def forward(self, x):  # type: ignore[no-untyped-def]
            with _materialized(self, ("weight", "bias")):
                return original_batched(self, x)

        forward._xtuner_dtensor_safe = True  # type: ignore[attr-defined]
        BatchedLinear.forward = forward  # type: ignore[method-assign]


_install()
