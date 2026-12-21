"""DeepSeek-V4.1 sequence-parallel layout helpers: document alignment and loss remapping."""

import torch

from xtuner.v1.loss.ce_loss import CELossConfig
from xtuner.v1.model.moe.deepseek_v41._cp_ops import cp_doc_alignment, remap_loss_ctx


class TestCPDocAlignment:
    # Document alignment = CP degree x lcm of the pooling ratios.
    def test_alignment_is_cp_degree_times_pooling_ratio_lcm(self):
        assert cp_doc_alignment([0, 0, 2, 1], 2) == 4
        assert cp_doc_alignment([0, 0, 2, 1], 4) == 8
        assert cp_doc_alignment([0], 2) == 2


class TestCPLossRemap:
    # Sequence fields are remapped with the doc-chunk permutation; the original loss ctx is untouched.
    def test_sequence_fields_follow_the_doc_chunk_permutation(self):
        labels = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        loss_ctx = CELossConfig(mode="chunk", chunk_size=4).build(
            {"shifted_labels": labels}, sp_mesh=None, device="cpu"
        )
        permutation = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0])
        remapped = remap_loss_ctx(
            {"lm": loss_ctx}, group=None, permutation=permutation, chunk=slice(2, 6), local_width=8
        )
        key = "shifted_labels"
        assert torch.equal(getattr(remapped["lm"].loss_kwargs, key), labels[:, [5, 4, 3, 2]])
        assert torch.equal(getattr(loss_ctx.loss_kwargs, key), labels)
