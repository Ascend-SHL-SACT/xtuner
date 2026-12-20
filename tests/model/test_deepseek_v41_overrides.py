"""The override entries a DeepSeek-V4.1 layer runs: the fused hyper-connection write-backs.

The write-backs are two override factories, the reference ``mhc.asc_hc_post`` and its
token-chunked form ``_mhc_chunked.asc_hc_post_chunked``. Both run the CANN ``mhc_post``
operator, which is built for four residual branches. A model of another branch count must
drop both entries, be each a bare path or a path with its factory's keyword arguments, and
keep every other entry in order; a model of four branches keeps them all. The token-chunked
premix factory rejects the shapes the reference one rejects, before anything is built.

TestRunnableEntries:
    test_four_branches_keep_every_entry_in_order
    test_another_branch_count_drops_both_write_backs
    test_the_default_entries_of_another_branch_count_keep_the_operators_that_run
    test_the_write_back_paths_are_the_factories_import_paths

TestChunkedPremixShapeCheck:
    test_another_shape_is_rejected_as_the_reference_rejects_it
    test_the_operator_shape_builds_the_chunked_premix
"""

import pytest

# Install the reference package's import hook; must run before any torchtitan_npu import.
import xtuner.v1.model.moe.deepseek_v41  # noqa: F401  (installs the reference import hook)
from torchtitan_npu.models.deepseek_v4_1.mhc import HcPre
from torchtitan_npu.override.deepseek_v4_1.mhc import AscV41HcPrePremix, asc_hc_post, asc_hc_premix

from xtuner.v1.model.moe.deepseek_v41 import _mhc_chunked, _overrides, config_builders
from xtuner.v1.model.moe.deepseek_v41._mhc_chunked import ChunkedAscV41HcPrePremix
from xtuner.v1.model.moe.deepseek_v41.xtuner_model import DeepSeekV41Config

#: The fused write-backs, as a model config lists them: the reference operator and its
#: token-chunked form.
REFERENCE_WRITE_BACK = "torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_post"
CHUNKED_WRITE_BACK = "xtuner.v1.model.moe.deepseek_v41._mhc_chunked.asc_hc_post_chunked"

#: Entries that run with any branch count: two fused operators, and the fused sparse
#: attention with the model's geometry attached to its entry.
OTHER_ENTRIES = [
    "torchtitan_npu.override.common.rms_norm.asc",
    "torchtitan_npu.override.common.rope.asc_complex",
    (_overrides.SPARSE_ATTENTION_ASC, {"num_heads": 2, "head_dim": 64}),
]

#: The error of a premix shape the operator is not built for.
PREMIX_SHAPE_ERROR = "mhc.asc_hc_premix requires hc_mult=4 and sinkhorn_iters=20"


def _entries():
    """The other entries, with both write-backs around and between them, each as a bare path and with arguments."""
    norm, rope, sparse = OTHER_ENTRIES
    return [
        (REFERENCE_WRITE_BACK, {}),
        norm,
        CHUNKED_WRITE_BACK,
        rope,
        (CHUNKED_WRITE_BACK, {}),
        sparse,
        REFERENCE_WRITE_BACK,
    ]


def _premix_config(hc_mult: int, sinkhorn_iters: int) -> HcPre.Config:
    """The hyper-connection config of a reference block, at the given shape."""
    return HcPre.Config(
        hc_mult=hc_mult,
        dim=64,
        sinkhorn_iters=sinkhorn_iters,
        hc_eps=1e-6,
        norm_eps=1e-6,
        param_init=config_builders._HC_PARAM_INIT,
    )


class TestRunnableEntries:
    """The entries a layer keeps for the branch count of its model."""

    def test_four_branches_keep_every_entry_in_order(self):
        # With 4 branches the kernel runs: entries are kept in order and a new list is returned.
        entries = _entries()
        runnable = _overrides.runnable_entries(entries, hc_mult=4)
        assert runnable == entries
        assert runnable is not entries

    @pytest.mark.parametrize("hc_mult", [1, 2, 3, 8])
    def test_another_branch_count_drops_both_write_backs(self, hc_mult):
        # With a branch count other than 4 both write-backs are removed, both the bare path and the tuple form with arguments; other entries keep their order and the input is not mutated.
        entries = _entries()
        runnable = _overrides.runnable_entries(entries, hc_mult=hc_mult)
        assert runnable == OTHER_ENTRIES
        assert entries == _entries()

    def test_the_default_entries_of_another_branch_count_keep_the_operators_that_run(self):
        # The model config's default entries list the chunked write-back: 4 branches enable it as usual, other branch counts only remove it.
        defaults = list(DeepSeekV41Config.model_fields["overrides"].default)
        assert CHUNKED_WRITE_BACK in defaults, defaults
        assert _overrides.runnable_entries(defaults, hc_mult=4) == defaults
        assert _overrides.runnable_entries(defaults, hc_mult=2) == [
            entry for entry in defaults if entry != CHUNKED_WRITE_BACK
        ]

    def test_the_write_back_paths_are_the_factories_import_paths(self):
        # HC_POST_ASC is the import path of both write-back factories, i.e. what a user lists in overrides.
        factories = (asc_hc_post, _mhc_chunked.asc_hc_post_chunked)
        assert _overrides.HC_POST_ASC == (REFERENCE_WRITE_BACK, CHUNKED_WRITE_BACK)
        assert _overrides.HC_POST_ASC == tuple(f"{factory.__module__}.{factory.__name__}" for factory in factories)


class TestChunkedPremixShapeCheck:
    """The token-chunked premix factory checks its shape the way the reference one does."""

    @pytest.mark.parametrize(("hc_mult", "sinkhorn_iters"), [(2, 20), (8, 20), (4, 5), (2, 5)])
    def test_another_shape_is_rejected_as_the_reference_rejects_it(self, hc_mult, sinkhorn_iters):
        # The chunked factory runs the reference factory first: when the branch count or Sinkhorn iteration count does not match the kernel shape, the same ValueError is raised before building the model.
        config = _premix_config(hc_mult, sinkhorn_iters)
        with pytest.raises(ValueError, match=PREMIX_SHAPE_ERROR):
            asc_hc_premix(config)
        with pytest.raises(ValueError, match=PREMIX_SHAPE_ERROR):
            _mhc_chunked.asc_hc_premix_chunked(config)

    def test_the_operator_shape_builds_the_chunked_premix(self):
        # The kernel shape check passes: returns a chunked premix config, a subclass of the reference premix config with the same fields.
        config = _mhc_chunked.asc_hc_premix_chunked(_premix_config(4, 20))
        assert isinstance(config, ChunkedAscV41HcPrePremix.Config)
        assert isinstance(config, AscV41HcPrePremix.Config)
        assert (config.hc_mult, config.sinkhorn_iters, config.dim) == (4, 20, 64)
