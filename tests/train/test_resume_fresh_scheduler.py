"""Fresh-scheduler checkpoint handoff: ``load_scheduler=False`` restores the peak LR.

Resuming with ``load_scheduler=False`` rebuilds the LR scheduler over the remaining
steps (``scheduler_step = total_step - cur_step``). The rebuilt schedule must start at
the configured peak LR on the first resumed update and land on ``lr_min`` at the end.
"""

import math
import types

import pytest
import torch

from xtuner.v1.config.optim import LRConfig
from xtuner.v1.train.trainer import Trainer


def _fresh_scheduler(lr_cfg: LRConfig, scheduler_step: int) -> torch.optim.lr_scheduler.LRScheduler:
    """Build the trainer's scheduler against a one-parameter AdamW, as a resume would."""
    trainer = object.__new__(Trainer)
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([param], lr=1e-4)
    trainer._engine = types.SimpleNamespace(optimizer=optimizer)
    trainer._lr_cfg = lr_cfg
    return trainer.build_lr_scheduler(lr_cfg, scheduler_step)


class TestResumeFreshScheduler:
    def test_cosine_without_warmup_starts_at_peak_and_ends_at_floor(self):
        lr_cfg = LRConfig(lr_type="cosine", warmup_ratio=0.0, lr_min=1e-6)
        scheduler = _fresh_scheduler(lr_cfg, scheduler_step=6)

        assert scheduler.get_last_lr() == [1e-4]
        lrs = []
        for _ in range(6):
            scheduler.step()
            lrs.append(scheduler.get_last_lr()[0])
        assert lrs[0] < 1e-4, "the first resumed update already decays below the peak"
        assert abs(lrs[-1] - 1e-6) < 1e-12
        expected = [
            1e-4 * (1e-6 / 1e-4 + (1 - 1e-6 / 1e-4) * (1 + math.cos(math.pi * step / 6)) / 2) for step in range(1, 7)
        ]
        assert lrs == pytest.approx(expected)

    def test_linear_without_warmup_reaches_the_floor(self):
        lr_cfg = LRConfig(lr_type="linear", warmup_ratio=0.0, lr_min=1e-6)
        scheduler = _fresh_scheduler(lr_cfg, scheduler_step=4)
        for _ in range(4):
            scheduler.step()
        assert abs(scheduler.get_last_lr()[0] - 1e-6) < 1e-12

    def test_warmup_ratio_scales_to_the_remaining_steps(self):
        """A resumed run's warmup covers ``warmup_ratio * remaining steps`` steps."""
        lr_cfg = LRConfig(lr_type="constant", warmup_ratio=0.5, lr_min=1e-6)
        scheduler = _fresh_scheduler(lr_cfg, scheduler_step=6)
        # LambdaLR evaluates the warmup lambda at 0 on construction, then 1/3, 2/3, 1.
        assert scheduler.get_last_lr() == [0.0]
        scheduler.step()
        assert scheduler.get_last_lr() == pytest.approx([1e-4 / 3])
        scheduler.step()
        assert scheduler.get_last_lr() == pytest.approx([2e-4 / 3])
        scheduler.step()
        assert scheduler.get_last_lr() == [1e-4]
