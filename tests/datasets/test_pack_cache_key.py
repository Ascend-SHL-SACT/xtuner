"""The cache directory of the soft-pack datasets, and its key for a document alignment of one.

With a pack cache configured (``XTUNER_PACK_CACHE_DIR``), the packing of the soft-pack
datasets is stored under a directory named by an xxhash128 of
``f"{seed}_{pack_max_length}_{global_pack}"`` followed by the token counts of the
datasets. That is the key the packing wrote before the document alignment existed. An
alignment above one rounds the token counts up before they are hashed and adds
``_{alignment}`` to the key, so an aligned packing never reads a cache packed without it.
An alignment of one hashes the raw counts under the old key: the caches of the models that
do not align documents keep hitting.

TestSoftPackCacheKey:
    test_alignment_one_keeps_the_directory_of_the_pre_alignment_build
    test_an_alignment_above_one_gets_its_own_directory
    test_the_cache_of_a_pre_alignment_build_is_loaded_without_packing
"""

from pathlib import Path

import numpy as np
import pytest
import xxhash

from xtuner.v1.datasets import utils
from xtuner.v1.datasets.packing import ExpandSoftPackDataset, _LegacySoftPackDataset

#: The soft-pack datasets the dataloader builds, for the ``__legacy`` and the ``soft`` pack level.
PACK_CLASSES = [_LegacySoftPackDataset, ExpandSoftPackDataset]

#: The token counts of two datasets, int64 as the JSONL datasets state them.
LENGTHS = ([5, 7, 3, 9], [2, 11, 4])

#: The cache directories the packing wrote before the document alignment existed, for the
#: token counts above. Each row: ``seed``, ``pack_max_length``, ``global_pack``, directory.
WRITTEN_BEFORE_ALIGNMENT = [
    (0, 20, False, "3e10082525dc0e74d2d1b4d7609b448d"),
    (0, 20, True, "502e6abe1221d44b44fa8fbe9fd8d784"),
    (42, 32, False, "018d7e0556dd3af9fde298f46d3a6225"),
    (42, 32, True, "027ca0e22e4785ec1a7e783977451293"),
]


class _TokenCounts:
    """A dataset reduced to what the packing reads: the token counts of its documents."""

    def __init__(self, lengths):
        self.num_tokens = np.asarray(lengths, dtype=np.int64)
        self.proxy_attn_flops = self.num_tokens**2

    def __len__(self):
        return len(self.num_tokens)

    def __getitem__(self, index):
        return {"input_ids": [1] * int(self.num_tokens[index])}


def _datasets():
    """Two datasets of the token counts ``LENGTHS``."""
    return [_TokenCounts(lengths) for lengths in LENGTHS]


def _pack(pack_class, datasets, **settings):
    """Build a soft-pack dataset on the configured cache, its packing done in this process."""
    # Chunked packing starts a pool of worker processes by default; with one worker it
    # completes in this process.
    if pack_class is ExpandSoftPackDataset:
        settings.setdefault("pack_workers", 1)
    return pack_class(datasets, **settings)


def _cache_file(packed) -> Path:
    """The file a dataset loaded its packing from."""
    return Path(packed.pack_infos["longest"].filename)


def _cache_directory(packed) -> str:
    """The name of the directory a dataset stored its packing under, or loaded it from."""
    return _cache_file(packed).parent.name


def _directory_before_alignment(seed, pack_max_length, global_pack, datasets) -> str:
    """The cache directory the packing wrote before the document alignment existed.

    The key is an xxhash128 of ``f"{seed}_{pack_max_length}_{global_pack}"``, then the raw
    token counts of the datasets: one update per dataset, or one update of their
    concatenation when the packing is global.
    """
    counts = [dataset.num_tokens for dataset in datasets]
    digest = xxhash.xxh128()
    digest.update(f"{seed}_{pack_max_length}_{global_pack}".encode())
    for count in [np.concatenate(counts)] if global_pack else counts:
        digest.update(np.ascontiguousarray(count).data.tobytes())
    return digest.hexdigest()


def _write_cache(directory: Path) -> dict:
    """Write a pack cache the way the packing does, holding arrays no packing of these datasets produces."""
    arrays = {"dataset_id": [7, 7], "indices": [0], "indices_cu_len": [0, 1], "longest": [42, 42]}
    directory.mkdir(parents=True)
    for field, values in arrays.items():
        np.save(directory / f"{field}.npy", np.asarray(values, dtype=np.int64))
    return arrays


@pytest.fixture
def pack_cache(tmp_path, monkeypatch):
    """A pack cache of the test's own: the datasets store and read their packing on it.

    The mmap directory is cached in a process global on its first use, so the cache env var
    alone would keep every test on the first test's directory; the global is reset as well.
    """
    monkeypatch.setenv("XTUNER_PACK_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(utils, "_MMAP_DIR", None)


class TestSoftPackCacheKey:
    """The key of the cache directory against the document alignment."""

    @pytest.mark.parametrize("pack_class", PACK_CLASSES)
    @pytest.mark.parametrize(("seed", "pack_max_length", "global_pack", "written_before"), WRITTEN_BEFORE_ALIGNMENT)
    def test_alignment_one_keeps_the_directory_of_the_pre_alignment_build(
        self, pack_cache, pack_class, seed, pack_max_length, global_pack, written_before
    ):
        # Alignment 1 uses the cache directory that packing wrote before the alignment
        # feature existed: models without document alignment keep hitting old caches.
        datasets = _datasets()
        packed = _pack(
            pack_class,
            datasets,
            seed=seed,
            pack_max_length=pack_max_length,
            global_pack=global_pack,
            pack_token_alignment=1,
        )
        assert _cache_directory(packed) == written_before
        assert _cache_directory(packed) == _directory_before_alignment(seed, pack_max_length, global_pack, datasets)

    @pytest.mark.parametrize("pack_class", PACK_CLASSES)
    @pytest.mark.parametrize(("first", "second"), [(1, 2), (1, 4), (2, 4)])
    def test_an_alignment_above_one_gets_its_own_directory(self, pack_cache, pack_class, first, second):
        # Alignment > 1 packs aligned token counts: its cache directory differs from the
        # alignment-1 one, and two different alignments differ from each other.
        names = [
            _cache_directory(
                _pack(pack_class, _datasets(), seed=0, pack_max_length=20, pack_token_alignment=alignment)
            )
            for alignment in (first, second)
        ]
        assert names[0] != names[1], names

    @pytest.mark.parametrize("pack_class", PACK_CLASSES)
    def test_the_cache_of_a_pre_alignment_build_is_loaded_without_packing(self, pack_cache, pack_class):
        # A cache directory written before the alignment feature: a build without alignment
        # (alignment argument omitted) loads it directly without repacking.
        datasets = _datasets()
        # All cache directories live under the same home directory, so any build finds it.
        store = _cache_file(_pack(pack_class, _datasets(), seed=11, pack_max_length=20)).parents[1]
        name = _directory_before_alignment(7, 20, False, datasets)
        arrays = _write_cache(store / name)
        loaded = _pack(pack_class, datasets, seed=7, pack_max_length=20)
        assert _cache_directory(loaded) == name
        assert {field: loaded.pack_infos[field].tolist() for field in arrays} == arrays
