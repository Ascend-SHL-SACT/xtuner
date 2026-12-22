"""Tests for the ``XTUNER_VIT_KEEP_PARAMS`` knob in ``BaseComposeModel.fully_shard``."""

import os
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from xtuner.v1.model.compose import base as compose_base


@pytest.fixture()
def gloo_world1(tmp_path: Path):
    """Single-process gloo world, the precondition for building a device mesh."""
    if dist.is_initialized():
        if dist.get_world_size() != 1:
            pytest.skip("requires a single-process world")
        yield
        return
    dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "gloo_store"), 1), rank=0, world_size=1)
    try:
        yield
    finally:
        dist.destroy_process_group()


def _sharded_tower() -> torch.nn.Module:
    """A stand-in for the vision tower: every block is its own FSDP unit.

    The blocks hang off a plain module that is not itself an FSDP unit, the same
    layout as the vision tower's ``blocks``.
    """
    mesh = init_device_mesh("cpu", (1,))
    tower = torch.nn.Module()
    tower.blocks = torch.nn.ModuleList(torch.nn.Linear(4, 4) for _ in range(2))
    for block in tower.blocks:
        fully_shard(block, mesh=mesh)
    return tower


def _param_groups(tower: torch.nn.Module) -> list:
    return [block._get_fsdp_state()._fsdp_param_group for block in tower.blocks]  # type: ignore[attr-defined]


class TestVitKeepParams:
    def test_knob_on_disables_reshard_after_forward_on_every_block(self, gloo_world1):
        tower = _sharded_tower()
        with mock.patch.dict(os.environ, {"XTUNER_VIT_KEEP_PARAMS": "1"}):
            assert compose_base._vit_keep_params_enabled()
            count = compose_base._disable_reshard_after_forward(tower)
        assert count == 2
        assert [group._reshard_after_forward for group in _param_groups(tower)] == [False, False]

    def test_knob_is_off_by_default(self, gloo_world1):
        with mock.patch.dict(os.environ, {}, clear=True):
            assert not compose_base._vit_keep_params_enabled()

    def test_blocks_reshard_after_the_forward_without_the_knob(self, gloo_world1):
        tower = _sharded_tower()
        assert [group._reshard_after_forward for group in _param_groups(tower)] == [True, True]

    def test_reshard_after_backward_is_left_unchanged(self, gloo_world1):
        # The knob only skips the reshard after the forward: FSDP still reshards
        # after the backward, so the optimizer keeps seeing sharded parameters.
        tower = _sharded_tower()
        compose_base._disable_reshard_after_forward(tower)
        assert all(group.reshard_after_backward for group in _param_groups(tower))

    def test_module_without_fsdp_units_counts_zero(self, gloo_world1):
        assert compose_base._disable_reshard_after_forward(torch.nn.Linear(4, 4)) == 0
