"""D1 boundary-band tests: the packed truncation of boundary rows (visible prefix ==
select_k, non-empty tail) must drop the LOWEST-SCORING pools' tokens -- the
MindSpeed-MM ``pack_visible_tail`` policy the aclnn_v2 dense fill's ascending-id rows
are re-ordered to match in ``npu_kpool_topk_indices``.

Geometry uses a small ``select_k`` (index_topk=8, kpool=4) so boundary rows appear at
doc-local positions {4*select_k, +1, +2} inside short documents, with a mixed-length
doc list (lengths that are not kpool multiples) to exercise the per-document pool
base. Assertions are on the packed rows' valid token SETS (slot order is
accumulation-order noise): each boundary row must keep all visible tokens minus
exactly the last `tail` slots of the score-ordered expansion, with the truncated
pool's fp32 score at (or within einsum-noise of) the visible-pool minimum. The seed
is scanned so no boundary row has exactly tied pool scores -- NPU topk order on ties
is not stable, which would make a strict token-level assertion flaky.
"""

import os

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.ops.sparse_mla.kpool import _doc_pool_layout, build_pools
from xtuner.v1.ops.sparse_mla.kpool_npu import _cached_boundary_rows, npu_kpool_topk_indices

N_HEADS, HEAD_DIM, KPOOL, TOPK, ALIGN = 32, 128, 4, 8, 8
SELECT_K = TOPK // KPOOL
DOCS = [67, 101, 3, 205]  # mixed lengths; boundary rows in docs 0/1/3


def _case(device, seed):
    torch.manual_seed(seed)
    s = sum(DOCS)
    cu = torch.tensor([0] + torch.tensor(DOCS).cumsum(0).tolist(), dtype=torch.int32, device=device)
    ctx = SequenceContext(
        input_ids=None, cu_seq_lens_q=cu, cu_seq_lens_k=cu,
        max_length_q=max(DOCS), max_length_k=max(DOCS), device=device,
    )
    q = torch.randn(1, s, N_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, s, HEAD_DIM, device=device, dtype=torch.bfloat16)
    gates = torch.randn_like(k)
    weights = torch.randn(1, s, N_HEADS, device=device)
    ape = torch.randn(KPOOL, HEAD_DIM, device=device, dtype=torch.bfloat16)
    return q, k, gates, weights, ape, ctx


def _boundary_rows_with_scores(device, seed):
    """Build the case at `seed`; return the tensors plus per-boundary-row metadata with
    fp32 visible-pool scores. Raises ValueError if any row has tied pool scores."""
    q, k, gates, weights, ape, ctx = _case(device, seed)
    cu64 = ctx.cu_seq_lens_q.to(device=device, dtype=torch.int64)
    _n_pools_per_doc, doc_pool_start = _doc_pool_layout(cu64, KPOOL)
    pool_key, _pi, _ = build_pools(k.squeeze(0), gates.squeeze(0), ape, ctx, index_kpool=KPOOL)
    doc_start = [0] + torch.tensor(DOCS).cumsum(0).tolist()[:-1]
    metas = []
    for d, length in enumerate(DOCS):
        tok_base = doc_start[d]
        pool_base = int(doc_pool_start[d])
        n_pools = (length + KPOOL - 1) // KPOOL
        pool_doc = pool_key[pool_base : pool_base + n_pools].float()
        for p in range(SELECT_K * KPOOL, min(length, SELECT_K * KPOOL + KPOOL)):
            t = (p + 1) % KPOOL
            if t == 0:
                continue
            r = tok_base + p
            sc = torch.relu(
                torch.einsum("hd,pd->hp", q[0, r].float(), pool_doc) * (HEAD_DIM**-0.5)
            )
            idx = torch.einsum("hp,h->p", sc, weights[0, r].float() * (N_HEADS**-0.5))
            vis = torch.arange(n_pools, device=q.device) < (p + 1) // KPOOL
            vals = idx[vis]
            if len(vals.unique()) != len(vals):
                raise ValueError(f"tied pool scores at row {r}")
            order = vals.topk(len(vals)).indices  # score-desc, deterministic (distinct)
            metas.append({
                "row": r, "tok_base": tok_base, "pool_base": pool_base,
                "p": p, "t": t,
                "low_pools": [int(v) for v in order[-t:]],  # score-lowest `tail` pools
                "scores": vals,
            })
    return q, k, gates, weights, ape, ctx, metas


def _find_clean_seed(device):
    for seed in range(24):
        try:
            return _boundary_rows_with_scores(device, seed)
        except ValueError:
            continue
    raise RuntimeError("no seed in 0..23 yielded tie-free boundary rows")


def _expected_dropped(pool_base, t, low_pools):
    """The last `t` slots of the score-ordered expansion: the score-lowest pool's
    trailing tokens first, then the next pool's, and so on."""
    out = set()
    remaining = t
    for lp in reversed(low_pools):
        take = min(remaining, KPOOL)
        out |= {pool_base + lp * KPOOL + s for s in range(KPOOL - take, KPOOL)}
        remaining -= take
        if remaining == 0:
            break
    return out


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires NPU")
def test_boundary_rows_drop_near_min_score_pool():
    """Every boundary row keeps all visible tokens minus exactly the last `tail` slots
    of its score-ordered expansion, and the truncated pool's fp32 score is at the
    visible-pool minimum (within einsum noise vs the batched production einsum)."""
    q, k, gates, weights, ape, ctx, metas = _find_clean_seed("npu")
    out = npu_kpool_topk_indices(
        q, k, gates, weights, ape, ctx,
        index_head_dim=HEAD_DIM, index_topk=TOPK, index_kpool=KPOOL, alignment=ALIGN,
    )
    assert len(metas) == 9
    for m in metas:
        r = m["row"]
        dropped = (
            set(range(m["tok_base"], m["tok_base"] + m["p"] + 1))
            - set(out[r, 0][out[r, 0] >= 0].long().tolist())
        )
        expect = _expected_dropped(m["tok_base"], m["t"], m["low_pools"])
        assert dropped == expect, (r, sorted(dropped), sorted(expect))
        dropped_pool = (next(iter(dropped)) - m["tok_base"]) // KPOOL  # doc-local pool id
        dropped_score = float(m["scores"][dropped_pool])
        assert dropped_score <= float(m["scores"].min()) + 1e-4, (
            r, dropped_pool, dropped_score, float(m["scores"].min()))


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires NPU")
def test_boundary_rows_match_cached_selection():
    """The cached boundary rows must be exactly the band rows the pack truncates."""
    q, k, gates, weights, ape, ctx, metas = _find_clean_seed("npu")
    bnd_rows, _bnd_base = _cached_boundary_rows(
        ctx, q.shape[1], SELECT_K, KPOOL, q.device, int(ctx.shard_start)
    )
    assert sorted(bnd_rows.tolist()) == sorted(m["row"] for m in metas)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires NPU")
def test_tail_zero_band_row_keeps_selection():
    """A band row with tail == 0 (no pack truncation) must keep its selection's own
    top-k set -- the reorder must not touch it."""
    q, k, gates, weights, ape, ctx, _metas = _find_clean_seed("npu")
    out = npu_kpool_topk_indices(
        q, k, gates, weights, ape, ctx,
        index_head_dim=HEAD_DIM, index_topk=TOPK, index_kpool=KPOOL, alignment=ALIGN,
    )
    # p = 4*select_k + 3 = 11 in doc 0: prefix == select_k, tail == 0
    row = out[11, 0]
    valid = set(row[row >= 0].long().tolist())
    dropped = set(range(0, 12)) - valid
    # selection dropped exactly one full pool (the score-lowest of 3 candidates):
    # 3 pools x 4 tokens - width 8 = 4 tokens from ONE pool
    assert len(dropped) == 4 and len({tok // KPOOL for tok in dropped}) == 1, sorted(dropped)


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires NPU")
def test_cache_hit_returns_identical_rows():
    """The pack-level cache must serve identical rows on repeat calls."""
    q, k, gates, weights, ape, ctx, _metas = _find_clean_seed("npu")
    kw = dict(index_head_dim=HEAD_DIM, index_topk=TOPK, index_kpool=KPOOL, alignment=ALIGN)
    a = npu_kpool_topk_indices(q, k, gates, weights, ape, ctx, **kw)
    b = npu_kpool_topk_indices(q, k, gates, weights, ape, ctx, **kw)
    assert torch.equal(a, b)


def test_default_backend_is_production_face():
    """The in-code default backend must be the production face (aclnn_v2): a silent
    revert to the slower in-house chain would otherwise not trip any test."""
    if os.environ.get("XTUNER_KPOOL_INDEXER_BACKEND"):
        pytest.skip("backend explicitly set via env; default not under test")
    from xtuner.v1.ops.sparse_mla.kpool_npu import _INDEXER_ACLNN_V2, _INDEXER_BACKEND

    assert _INDEXER_BACKEND == "aclnn_v2"
    assert _INDEXER_ACLNN_V2 is True
