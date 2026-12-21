"""The collator that aligns packed documents to the compression grid.

DeepSeek-V4.1 pools every two tokens of a row into one compressed KV entry and
reads each document's entries from the row's document boundaries. When every
boundary is a multiple of the pooling ratio, no entry straddles two documents.
"""

import numpy as np
import pytest
import torch

from xtuner.v1.datasets.collator import deepseek_v41_sft_collator
from xtuner.v1.datasets.packing import _LegacySoftPackDataset
from xtuner.v1.utils import IGNORE_INDEX


ALIGNMENT = 2
PAD = 2


def _document(length: int, first: int = 10):
    """A document whose labels equal its ids: every token is a prediction target."""
    ids = list(range(first, first + length))
    return {"input_ids": ids, "labels": list(ids), "num_tokens": length}


def _collate(row, **kwargs):
    settings = {"pack_max_length": 64, "padding_token_idx": PAD, "doc_alignment": ALIGNMENT, **kwargs}
    item = deepseek_v41_sft_collator([row], **settings)[0]
    boundaries = item["seq_ctx"].cu_seq_lens_q.tolist()
    return item["seq_ctx"].input_ids[0].tolist(), item["shifted_labels"][0].tolist(), boundaries


class TestDocumentAlignment:
    @pytest.mark.parametrize("lengths", [[5], [7, 4], [3, 5, 8], [1], [6, 1]])
    def test_every_document_boundary_is_on_a_compression_block(self, lengths):
        _, _, boundaries = _collate([_document(length) for length in lengths])
        assert boundaries[0] == 0
        assert all(boundary % ALIGNMENT == 0 for boundary in boundaries), boundaries

    def test_labels_of_the_documents_are_unchanged(self):
        """Each token keeps the label it had: the next token of its own document."""
        documents = [_document(7, 10), _document(4, 50), _document(5, 70)]
        ids, labels, boundaries = _collate(documents)
        for document, start, end in zip(documents, boundaries[:-1], boundaries[1:]):
            tokens_in_row = ids[start:end]
            expected = document["input_ids"][1:]
            assert tokens_in_row[: len(expected)] == document["input_ids"][:-1]
            assert labels[start : start + len(expected)] == expected

    def test_pads_are_never_a_prediction_position(self):
        """A pad has no label: it is not trained to predict the next document's first token."""
        ids, labels, _ = _collate([_document(7, 10), _document(4, 50)])
        pad_positions = [index for index, token in enumerate(ids) if token == PAD]
        assert pad_positions
        assert all(labels[index] == IGNORE_INDEX for index in pad_positions)

    def test_the_last_document_is_cut_by_one_token_on_an_aligned_length(self):
        """A row's last document loses its last token, which has no target; the rest stays aligned."""
        documents = [_document(5, 70)]
        ids, labels, boundaries = _collate(documents, pack_to_max_length=False)
        assert boundaries == [0, 4]
        assert ids == [70, 71, 72, 73] and labels == [71, 72, 73, 74]

    def test_the_row_is_not_padded_to_its_maximum_by_default(self):
        """Without packing to the maximum, the row holds its documents and nothing more."""
        ids, _, _ = _collate([_document(7, 10), _document(4, 50)], pack_to_max_length=False)
        assert len(ids) == 8 + 4

    def test_a_row_padded_to_its_maximum_keeps_its_boundaries(self):
        """The padding of the row starts a new document, on a block of its own."""
        _, _, boundaries = _collate([_document(7)], pack_to_max_length=True, pad_chunk_size=1000)
        assert boundaries[-1] % ALIGNMENT == 0
        assert all(boundary % ALIGNMENT == 0 for boundary in boundaries), boundaries

    def test_a_row_dropped_for_oversize_stays_aligned(self):
        """Dropping documents for an oversize row re-aligns the last document kept.

        The dropped document was the one aligned to one token past a multiple. The last
        document kept was aligned as an interior one, so the row's cut token would leave
        it off the compression grid without a re-alignment.
        """
        row = [_document(30, 10), _document(30, 100), _document(8, 200)]
        _, _, boundaries = _collate(row)
        assert boundaries == [0, 30, 60, 64], boundaries
        assert all(boundary % ALIGNMENT == 0 for boundary in boundaries), boundaries

    def test_pads_are_the_padding_token(self):
        ids, _, _ = _collate([_document(7, 10), _document(4, 50)], pack_to_max_length=False)
        assert ids[7] == PAD

    def test_other_models_are_unaffected(self):
        """The default collator does not align: it keeps the documents' lengths."""
        from xtuner.v1.datasets.collator import sft_llm_collator

        item = sft_llm_collator([[_document(7), _document(4)]], 64, PAD, False)[0]
        boundaries = item["seq_ctx"].cu_seq_lens_q.tolist()
        assert boundaries == [0, 7, 10]

    def test_output_shapes_match(self):
        ids, labels, _ = _collate([_document(7), _document(4)])
        assert len(ids) == len(labels)
        assert torch.tensor(ids).shape[0] > 0

    def test_exact_fit_after_dropping_the_last_token_keeps_all_documents(self):
        """A raw aligned total of pack_max + 1 still fills the row exactly after the shift."""
        row = [_document(30, 10), _document(30, 100), _document(5, 200)]
        ids, labels, boundaries = _collate(row)
        assert len(ids) == 64 and len(labels) == 64
        assert boundaries == [0, 30, 60, 64], boundaries
        assert ids[60:64] == [200, 201, 202, 203]


class TestAlignedSoftPacking:
    def test_pack_budget_counts_collator_alignment_padding(self):
        """The packer budgets aligned document lengths, so the collator keeps every document."""

        class _FakeDataset:
            def __init__(self, lengths):
                self.lengths = lengths
                self.num_tokens = np.asarray(lengths, dtype=np.int64)
                self.proxy_attn_flops = np.asarray(lengths, dtype=np.int64) ** 2

            def __len__(self):
                return len(self.lengths)

            def __getitem__(self, index):
                length = self.lengths[index]
                ids = [1 + index * 10 + offset for offset in range(length)]
                labels = [-100] + ids[1:]
                return {"input_ids": ids, "labels": labels, "num_tokens": length}

        alignment = 4
        pack_max_length = 20
        # Each document rounds up from 5 to 8 tokens, so a pack holds at most two of them;
        # raw token counts would have packed four documents per row.
        packed = _LegacySoftPackDataset(
            [_FakeDataset([5] * 8)],
            pack_max_length=pack_max_length,
            global_pack=True,
            seed=0,
            pack_token_alignment=alignment,
        )
        assert len(packed) == 4
        for index in range(len(packed)):
            row = packed[index]
            assert len(row) == 2
            item = deepseek_v41_sft_collator(
                [row],
                pack_max_length=pack_max_length,
                padding_token_idx=0,
                pack_to_max_length=False,
                pad_chunk_size=100,
                doc_alignment=alignment,
            )[0]
            boundaries = item["seq_ctx"].cu_seq_lens_q.tolist()
            assert len(boundaries) - 1 == len(row)
            assert all(boundary % alignment == 0 for boundary in boundaries), boundaries
