# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash model.

The model math is the torchtitan-npu training implementation, used from where
it is installed (``torchtitan_npu.models.deepseek_v4_1``): the XTuner layer
imports its attention, compressor, indexer and hyper-connection modules
directly, so the reference's operator overrides apply to the classes this
package builds. ``config_builders.py`` holds its attention and MoE config
builders, copied verbatim.

The XTuner-facing model is built in ``xtuner_model.py``.
"""

from . import _torchtitan_imports as _torchtitan_imports  # noqa: F401  (must come first)  # isort: skip

# The reference model-level patches, applied at import as its package init does.
from torchtitan_npu.patches.torchtitan.models.common import (  # noqa: F401,E402
    moe as _moe_patch,
)
from torchtitan_npu.patches.torchtitan.models.common import (  # noqa: F401,E402
    rope as _rope_patch,
)
from torchtitan_npu.patches.torchtitan.models.common import (  # noqa: F401,E402
    token_dispatcher as _token_dispatcher_patch,
)

from . import _xtuner_linear as _xtuner_linear  # noqa: F401,E402  (QAT factory for Linear)
from . import _reference_dtensor as _reference_dtensor  # noqa: F401,E402  (DTensor-safe reference modules)


__all__ = ["_xtuner_linear"]
