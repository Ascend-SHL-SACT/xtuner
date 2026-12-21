"""Trainer performance metrics use rank-invariant seqlen totals, and old checkpoints still load.

TestTrainerSeqlenPerformanceMetrics
    test_approximate_total_is_rank_invariant: ranks with different consumed tokens but the same seqlen total report the same global total.
    test_eta_seconds_uses_seqlen_tgs: ETA is finite and driven by seqlen throughput, even when consumed tokens are zero.
    test_performance_statistics_keys: every declared PerformanceStatistics field is returned.

TestTrainerCheckpointSeqlenFallback
    test_old_checkpoint_falls_back_to_total_consumed_tokens: train_state without total_seqlen_tokens uses total_consumed_tokens.
    test_new_checkpoint_restores_total_seqlen_tokens: train_state with total_seqlen_tokens restores it directly.
"""

import json
import math
import types

import pytest
import torch

from xtuner.v1.config.optim import LRConfig
from xtuner.v1.train.trainer import LoadCheckpointConfig, PerformanceStatistics, Trainer


class _MetricTrainer(Trainer):
    """A Trainer with only the fields ``_compute_performance_metrics`` reads."""

    def __init__(
        self,
        *,
        world_size: int,
        init_total_tokens: int,
        init_total_seqlen_tokens: int,
        local_total_consumed_tokens: int,
        local_total_seqlen_tokens: int,
        total_step: int,
        cur_step: int,
        train_time: float,
        train_time_offset: float,
    ):
        self._fake_world_size = world_size
        self._init_total_tokens = init_total_tokens
        self._init_total_seqlen_tokens = init_total_seqlen_tokens
        self._local_total_consumed_tokens = local_total_consumed_tokens
        self._local_total_seqlen_tokens = local_total_seqlen_tokens
        self._total_step = total_step
        self._cur_step = cur_step
        self._train_time = train_time
        self._train_time_offset = train_time_offset

    @property
    def world_size(self) -> int:
        return self._fake_world_size


class TestTrainerSeqlenPerformanceMetrics:
    def _metrics(self, *, consumed_total: int, local_step_consumed: int, local_step_seqlen: int, step_time: float):
        trainer = _MetricTrainer(
            world_size=2,
            init_total_tokens=900,
            init_total_seqlen_tokens=1000,
            local_total_consumed_tokens=consumed_total,
            local_total_seqlen_tokens=200,
            total_step=10,
            cur_step=2,
            train_time=4.0,
            train_time_offset=0.5,
        )
        return trainer._compute_performance_metrics(
            local_step_consumed_tokens=local_step_consumed,
            local_step_seqlen_tokens=local_step_seqlen,
            local_step_consumed_img_tokens=None,
            step_time=step_time,
        )

    def test_approximate_total_is_rank_invariant(self):
        rank_a = self._metrics(consumed_total=150, local_step_consumed=90, local_step_seqlen=100, step_time=2.0)
        rank_b = self._metrics(consumed_total=250, local_step_consumed=100, local_step_seqlen=100, step_time=2.0)
        expected = 1000 + 200 * 2
        assert rank_a["approximate_total_consumed_tokens"] == expected
        assert rank_b["approximate_total_consumed_tokens"] == expected
        assert rank_a["local_total_consumed_tokens"] != rank_b["local_total_consumed_tokens"]

    def test_eta_seconds_uses_seqlen_tgs(self):
        # consumed tokens are zero (tgs == 0), so only seqlen_tgs can keep the ETA finite.
        metrics = self._metrics(consumed_total=0, local_step_consumed=0, local_step_seqlen=100, step_time=2.0)
        approximate_total = 1000 + 200 * 2
        remaining_tokens = (10 - 2) * (approximate_total / 2 / 2)
        expected_eta = remaining_tokens / (100 / 2.0)
        assert metrics["tgs"] == 0.0
        assert metrics["seqlen_tgs"] == 50.0
        assert math.isfinite(metrics["eta_seconds"])
        assert metrics["eta_seconds"] == pytest.approx(expected_eta)
        assert metrics["eta_seconds"] > 0
        assert metrics["e2e_train_time"] == pytest.approx(4.5)

    def test_performance_statistics_keys(self):
        metrics = self._metrics(consumed_total=150, local_step_consumed=90, local_step_seqlen=100, step_time=2.0)
        assert set(metrics) == set(PerformanceStatistics.__annotations__)


def _load_trainer(tmp_path, train_state: dict) -> Trainer:
    checkpoint = tmp_path / "ckpt-step-2"
    (checkpoint / Trainer._SAVE_WEIGHTS_DIR).mkdir(parents=True)
    (checkpoint / Trainer._SAVE_DATALOADER_DIR).write_bytes(b"")
    (checkpoint / Trainer._SAVE_TRAIN_STATE_PATH).write_text(json.dumps(train_state))

    trainer = object.__new__(Trainer)
    param = torch.nn.Parameter(torch.zeros(1))
    trainer._engine = types.SimpleNamespace(
        optimizer=torch.optim.AdamW([param], lr=1e-4),
        load_dcp=lambda **kwargs: None,
    )
    trainer._dataloader = None
    trainer._lr_cfg = LRConfig(lr_type="cosine", warmup_ratio=0.0, lr_min=1e-6)
    trainer._total_step = 10
    trainer._cur_step = 0
    trainer._cur_epoch = 0
    trainer._train_time_offset = 0
    trainer._init_total_tokens = 0
    trainer._init_total_seqlen_tokens = 0
    trainer._load_checkpoint_cfg = LoadCheckpointConfig(
        checkpoint_path=checkpoint,
        load_optimizer_states=False,
        load_optimizer_args=False,
        load_dataset=True,
        load_scheduler=False,
    )
    trainer._load_checkpoint()
    return trainer


class TestTrainerCheckpointSeqlenFallback:
    def test_old_checkpoint_falls_back_to_total_consumed_tokens(self, tmp_path):
        trainer = _load_trainer(
            tmp_path,
            {"cur_step": 2, "cur_epoch": 1, "total_consumed_tokens": 500, "train_time_offset": 3.0},
        )
        assert trainer._init_total_tokens == 500
        assert trainer._init_total_seqlen_tokens == 500
        assert trainer._train_time_offset == 3.0

    def test_new_checkpoint_restores_total_seqlen_tokens(self, tmp_path):
        trainer = _load_trainer(
            tmp_path,
            {
                "cur_step": 2,
                "cur_epoch": 1,
                "total_consumed_tokens": 500,
                "total_seqlen_tokens": 640,
                "train_time_offset": 3.0,
            },
        )
        assert trainer._init_total_tokens == 500
        assert trainer._init_total_seqlen_tokens == 640
