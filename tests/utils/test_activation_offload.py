"""Tests for saved-tensor offload lifecycle management."""

from unittest import mock

import pytest
import torch

from xtuner.v1.utils import activation_offload as offload_mod
from xtuner.v1.utils.activation_offload import OffloadItem, OffloadManager, SingletonMeta


@pytest.fixture
def manager():
    # OffloadManager is a process-level singleton; rebuild it per test so no
    # runtime state leaks across cases.
    SingletonMeta._instances.pop(OffloadManager, None)
    yield OffloadManager()
    SingletonMeta._instances.pop(OffloadManager, None)


class TestOffloadManager:
    def test_clear_step_releases_runtime_state_and_preserves_pin_cache(self, manager):
        manager.items["text_0_0"] = OffloadItem()
        manager.may_npu_tensors["text_0_1"] = OffloadItem()
        manager.items["other_0_0"] = OffloadItem()
        manager.pin_memory_cache["text_0_0"] = mock.sentinel.pinned_buffer

        manager.clear_step(group="text")

        assert "text_0_0" not in manager.items
        assert "text_0_1" not in manager.may_npu_tensors
        assert "other_0_0" in manager.items
        assert manager.pin_memory_cache["text_0_0"] is mock.sentinel.pinned_buffer

    def test_clear_step_is_noop_without_offload(self, manager):
        manager.clear_step()  # no entries; must not raise
        assert not manager.items

    def test_clear_step_skips_device_sync_when_empty(self, manager):
        # The early exit must precede torch.cuda.synchronize(): clear_step runs unconditionally at the
        # train-step boundary, and steps without offload traffic must not pay a full-device sync.
        with mock.patch("torch.cuda.synchronize") as sync_mock:
            manager.clear_step()
        sync_mock.assert_not_called()

    def test_clear_step_syncs_before_releasing_pending_offloads(self, manager):
        # With pending offload items the fence is mandatory: references may only be dropped after the
        # device drained, since launch_d2h reads tensors on unowned streams.
        manager.items["text_0_0"] = OffloadItem()
        with mock.patch("torch.cuda.synchronize") as sync_mock:
            manager.clear_step()
        sync_mock.assert_called_once_with()
        assert not manager.items


class TestAclrtMemcpyFallback:
    """The raw H2D copy hands back to the dispatched copy when libascendcl is unavailable, and a
    failed driver call surfaces the driver's own recent-error message (the NPU stream handle is
    resolved by the caller before this function runs)."""

    def test_a_host_without_libascendcl_falls_back(self, monkeypatch):
        monkeypatch.setattr(offload_mod, "_acl_lib", False)
        assert offload_mod._aclrt_memcpy_h2d_async(torch.zeros(4), torch.ones(4), 0) is False

    def test_a_failed_driver_call_raises_with_the_driver_error(self, monkeypatch):
        lib = mock.MagicMock()
        lib.aclrtMemcpyAsync.return_value = 7
        lib.aclGetRecentErrMsg.return_value = b"driver says no"
        monkeypatch.setattr(offload_mod, "_acl_lib", lib)
        with pytest.raises(RuntimeError, match="driver says no"):
            offload_mod._aclrt_memcpy_h2d_async(torch.zeros(4), torch.ones(4), 12345)
