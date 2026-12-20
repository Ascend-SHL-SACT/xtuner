# Copyright (c) OpenMMLab. All rights reserved.
"""Make ``torchtitan_npu`` importable on torch 2.10 without its framework init.

The DeepSeek-V4.1 model files import helpers from ``torchtitan_npu``. Importing
that package the usual way fails on this torch (2.10): its root ``__init__``
pulls in the whole training framework, which reads
``torch.distributed.fsdp.DataParallelMeshDims``, a name this torch version does
not have.

The model files, the model-level patches and the operator overrides do not use
that name. So each package under ``torchtitan_npu`` gets its ``__init__`` run,
and only when that fails is the package loaded without it: ``__path__`` real,
its modules loading from their files as usual. Nothing is patched or
replaced, and the copied model files stay verbatim.
"""

import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path


_ROOT_NAME = "torchtitan_npu"


def _package_root() -> Path:
    """Locate the ``torchtitan_npu`` source tree without running its init.

    Returns:
        Path: Directory holding the ``torchtitan_npu`` package.
    """
    spec = importlib.util.find_spec(_ROOT_NAME)
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError(f"{_ROOT_NAME} is not installed")
    return Path(next(iter(spec.submodule_search_locations)))


_ROOT = _package_root()


class _PackageLoader(importlib.abc.Loader):
    """Create the package module, then run its ``__init__`` if it imports cleanly."""

    def create_module(self, spec):
        module = types.ModuleType(spec.name)
        module.__path__ = list(spec.submodule_search_locations)
        module.__package__ = spec.name
        module.__spec__ = spec
        return module

    def exec_module(self, module) -> None:
        init_file = Path(module.__path__[0]) / "__init__.py"
        if not init_file.is_file():
            return
        module.__file__ = str(init_file)
        imported_before = set(sys.modules)
        try:
            importlib.machinery.SourceFileLoader(module.__name__, str(init_file)).exec_module(module)
        except ImportError:
            # The ``__init__`` needs the training framework. Modules it had imported
            # by then were imported through it; drop them so each is imported again
            # on its own, through this loader.
            for name in set(sys.modules) - imported_before:
                if name.startswith(_ROOT_NAME + "."):
                    del sys.modules[name]


class _FrameworklessFinder(importlib.abc.MetaPathFinder):
    """Load every package under ``torchtitan_npu``, its ``__init__`` run unless it fails."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname != _ROOT_NAME and not fullname.startswith(_ROOT_NAME + "."):
            return None
        directory = _ROOT.joinpath(*fullname.split(".")[1:])
        if not directory.is_dir():
            return None
        spec = importlib.util.spec_from_loader(fullname, _PackageLoader(), is_package=True)
        spec.submodule_search_locations = [str(directory)]
        return spec


def _install() -> None:
    if any(isinstance(finder, _FrameworklessFinder) for finder in sys.meta_path):
        return
    sys.meta_path.insert(0, _FrameworklessFinder())


_install()
