"""Model initialization routing in ``Trainer.build_engine``: HF load, random init, and buffer rebuild on resume.

TestBuildEngineInitRouting
    test_build_engine_initializes_random_init_resume: with a checkpoint path, only buffers are rebuilt; weights are not re-initialized.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from xtuner.v1.train.trainer import Trainer


class TestBuildEngineInitRouting:
    @staticmethod
    def _build_engine_kwargs(*, model_path: Path | None, load_checkpoint_path: Path | None, ignore_frozen: bool):
        model_config = SimpleNamespace(dcp_ignore_frozen_params=ignore_frozen, compile_cfg=None)
        return {
            "model_path": model_path,
            "model_config": model_config,
            "optim_config": MagicMock(),
            "fsdp_config": MagicMock(),
            "load_checkpoint_path": load_checkpoint_path,
            "strict": True,
        }

    @pytest.mark.parametrize(
        ("model_path", "load_checkpoint_path", "ignore_frozen", "from_hf", "init_weights", "init_buffers"),
        [
            (None, None, True, False, True, False),
            (None, Path("/ckpt"), True, False, False, True),
            (Path("/hf"), None, True, True, False, False),
            (Path("/hf"), Path("/ckpt"), True, True, False, False),
            (Path("/hf"), Path("/ckpt"), False, False, False, True),
        ],
    )
    def test_build_engine_initializes_random_init_resume(
        self,
        tmp_path: Path,
        model_path: Path | None,
        load_checkpoint_path: Path | None,
        ignore_frozen: bool,
        from_hf: bool,
        init_weights: bool,
        init_buffers: bool,
    ) -> None:
        # Resume does not re-initialize weights; it only rebuilds model-derived buffers.
        engine = MagicMock()
        engine.model.compile_cfg = None
        with patch("xtuner.v1.train.trainer.TrainEngine", return_value=engine) as engine_cls:
            result = Trainer.build_engine(
                MagicMock(),
                **self._build_engine_kwargs(
                    model_path=model_path,
                    load_checkpoint_path=load_checkpoint_path,
                    ignore_frozen=ignore_frozen,
                ),
            )
        assert result is engine
        engine_cls.assert_called_once()
        assert engine.from_hf.called is from_hf
        if from_hf:
            engine.from_hf.assert_called_once_with(hf_path=model_path, strict=True)
        assert engine.init_model_weights.called is init_weights
        assert engine.init_model_buffers.called is init_buffers
