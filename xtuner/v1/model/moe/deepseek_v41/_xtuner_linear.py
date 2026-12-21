# Copyright (c) OpenMMLab. All rights reserved.
"""Route the torchtitan ``Linear`` the V4.1 model builds through XTuner's ``build_linear``.

The reference model builds every projection as ``torchtitan.models.common.linear.Linear``
through ``Linear.Config.build()``. XTuner's linear W8A8 QAT (``XTUNER_QUANT_LINEAR``)
applies to layers created by :func:`xtuner.v1.module.linear.build_linear`, so this
module replaces that one ``build``: it now returns ``build_linear(...)``. The
reference model files are untouched.

The layer is then not a reference module, so the reference ``init_states`` passes over
it. XTuner's weight initialization initializes a module through its ``init_weights``
and otherwise applies its own default initializer; the layer therefore carries the
config's initializers, as the reference ``Module.Config.build`` gives them to its own
modules, and applies them from ``init_weights``.
"""

from types import MethodType

import torch.nn as nn
from torchtitan.models.common.linear import Linear

from xtuner.v1.module.linear import build_linear
from xtuner.v1.quantization.linear.config import LinearQuantConfig, linear_quant_config_from_env


# The QAT config read once at import; ``None`` keeps the plain ``nn.Linear``.
_QUANT_CFG: LinearQuantConfig | None = linear_quant_config_from_env()


def _init_states(self: nn.Module) -> None:
    """Initialize the layer's own parameters with the config's initializers.

    This is what the reference ``Module._init_self_parameters`` does for a module
    that has ``param_init``.
    """
    initializers = getattr(self, "_param_init")
    for name, parameter in self.named_parameters(recurse=False):
        initializers[name](parameter)


def _build(self, **kwargs):
    """Construct the linear layer through XTuner's factory.

    Args:
        **kwargs: Must be empty; a ``Linear.Config`` takes no runtime objects.

    Returns:
        torch.nn.Module: The layer ``build_linear`` returns for this config.
    """
    if kwargs:
        raise TypeError(f"{type(self).__qualname__}.build takes no keyword arguments: {sorted(kwargs)}")
    layer = build_linear(self.in_features, self.out_features, bias=self.bias, linear_quant_cfg=_QUANT_CFG)
    layer._param_init = self.param_init  # type: ignore[attr-defined]
    layer.init_weights = MethodType(_init_states, layer)  # type: ignore[attr-defined]
    return layer


def _install() -> None:
    build = Linear.Config.__dict__.get("build")
    if build is not None and getattr(build, "_xtuner_build_linear", False):
        return
    _build._xtuner_build_linear = True  # type: ignore[attr-defined]
    Linear.Config.build = _build  # type: ignore[method-assign]


_install()
