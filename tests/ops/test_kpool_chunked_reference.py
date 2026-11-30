"""D1 chunked eager reference (chunked_torch_kpool_topk_indices) vs the dense face.

Scoring and selection are row-independent (each query row contracts over d, reduces
over h, and top-k sorts its own row), so query-chunking is exact: the suite pins
chunked ≡ dense_torch_kpool_topk_indices **bitwise** on geometries where the dense
score tensor fits, on CPU and NPU. Production-geometry quantification against the
production backends (triton / aclnn_v2) is the D1 probe in
npu_glm53_25b_compile_repro/; this suite owns the chunking-equivalence contract.
"""

import pytest
import torch

# expand_pools_and_tail is @torch.compile'd; dynamo's TMA probe calls
# torch.cuda.get_device_capability(), which returns None on CUDA-less NPU boxes and
# crashes the compiled call before any math runs. Compilation is numerics-neutral for
# these pure-torch reference faces; the autouse fixture restores the flag so the
# disable does not leak into other suites sharing the pytest process.
@pytest.fixture(autouse=True)
def _dynamo_disabled():
    saved = torch._dynamo.config.disable
    torch._dynamo.config.disable = True
    yield
    torch._dynamo.config.disable = saved

from torch import Tensor

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.ops.comm import gather_for_sequence_parallel
from xtuner.v1.ops.sparse_mla.kpool import (
    build_pools,
    expand_pools_and_tail,
    pool_causal_ranges,
    torch_kpool_topk_indices,
)

# (document lengths, shard_start, query_len, index_topk)
CASES = [
    ([3, 7, 131, 1098], 0, 1239, 64),
    ([131, 1098], 128, 1029, 64),
    ([3, 7], 3, 7, 2048),
    ([512, 313], 0, 825, 256),
]

N_HEADS, HEAD_DIM, KPOOL = 32, 128, 4


@torch.no_grad()
def chunked_torch_kpool_topk_indices(
    q: Tensor,
    k: Tensor,
    gate_scores: Tensor,
    weights: Tensor,
    kpool_ape: Tensor,
    seq_ctx: SequenceContext,
    *,
    index_head_dim: int,
    index_topk: int,
    index_kpool: int = 4,
    always_select_tail: bool = True,
    alignment: int = 512,
    query_chunk_size: int = 1024,
) -> Tensor:
    """Chunked reference KPool top-k: the dense reference's math applied a query chunk
    at a time, so peak score memory is ``[chunk, Ni, P]`` fp32 instead of ``[S, Ni, P]``.

    Scoring and selection are row-independent (each query row contracts over ``d`` and
    reduces over ``h`` on its own, top-k sorts its own row), so the chunking is exact --
    the test suite pins chunked ≡ dense bitwise on geometries where the dense face fits.
    This is the reference arm that makes production-geometry (``S`` up to 128K) D1
    comparisons possible; the dense face OOMs there on the materialized score tensor.
    """
    assert index_topk % index_kpool == 0
    assert query_chunk_size > 0
    sp_mesh = seq_ctx.sequence_parallel_mesh
    k = gather_for_sequence_parallel(k.squeeze(0), dim=0, sp_mesh=sp_mesh)
    gate_scores = gather_for_sequence_parallel(gate_scores.squeeze(0), dim=0, sp_mesh=sp_mesh)

    pool_key, pool_index, _ = build_pools(k, gate_scores, kpool_ape, seq_ctx, index_kpool=index_kpool)

    q_local = q.squeeze(0)  # [S, Ni, Di]
    starts, ends = pool_causal_ranges(seq_ctx, pool_index, q_local.shape[0], q_local.device)

    index_n_heads = q_local.shape[1]
    scaled_weights = weights.squeeze(0).float() * (index_n_heads**-0.5)  # [S, Ni]
    num_pools = pool_key.shape[0]
    select_k = min(index_topk // index_kpool, num_pools)
    pool_ids = torch.arange(num_pools, device=q_local.device).unsqueeze(0)  # [1, P]

    seq_len = q_local.shape[0]
    pool_key_f = pool_key.float()
    picks: list[Tensor] = []
    for beg in range(0, seq_len, query_chunk_size):
        end = min(beg + query_chunk_size, seq_len)
        scores = torch.relu(
            torch.einsum("shd,pd->shp", q_local[beg:end].float(), pool_key_f) * (index_head_dim**-0.5)
        )
        index_scores = torch.einsum("shp,sh->sp", scores, scaled_weights[beg:end])  # [c, P]
        visible = (pool_ids >= starts[beg:end].unsqueeze(-1)) & (pool_ids < ends[beg:end].unsqueeze(-1))
        index_scores = index_scores.masked_fill(~visible, float("-inf"))
        sel = index_scores.topk(select_k, dim=-1)
        ids = sel.indices.masked_fill(sel.values == float("-inf"), -1).to(torch.int32).unsqueeze(1)
        picks.append(ids)

    selected_pool_ids = torch.cat(picks, dim=0)  # [S, 1, select_k]

    return expand_pools_and_tail(
        selected_pool_ids,
        pool_index,
        seq_ctx,
        index_topk=index_topk,
        index_kpool=index_kpool,
        always_select_tail=always_select_tail,
        alignment=alignment,
    )


def _case(device, lengths, shard_start, query_len, topk, seed=5):
    torch.manual_seed(seed)
    n = sum(lengths)
    cu = torch.tensor([0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32, device=device)
    ctx = SequenceContext(
        input_ids=torch.zeros(1, query_len, dtype=torch.long, device=device),
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=max(lengths),
        max_length_k=max(lengths),
        device=device,
        shard_start=shard_start,
        shard_size=query_len,
    )
    q = torch.randn(1, query_len, N_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    k = torch.randn(1, n, HEAD_DIM, device=device, dtype=torch.bfloat16)
    gates = torch.randn_like(k)
    weights = torch.randn(1, query_len, N_HEADS, device=device)
    ape = torch.randn(KPOOL, HEAD_DIM, device=device, dtype=torch.bfloat16)
    return q, k, gates, weights, ape, ctx


@pytest.mark.parametrize("lengths,shard_start,query_len,topk", CASES)
@pytest.mark.parametrize("chunk", [251, 512, 1024])
def test_chunked_equals_dense_bitwise_cpu(lengths, shard_start, query_len, topk, chunk):
    q, k, gates, weights, ape, ctx = _case("cpu", lengths, shard_start, query_len, topk)
    kw = dict(index_head_dim=HEAD_DIM, index_topk=topk, index_kpool=KPOOL, alignment=64)
    dense = torch_kpool_topk_indices(q, k, gates, weights, ape, ctx, **kw)
    chunked = chunked_torch_kpool_topk_indices(q, k, gates, weights, ape, ctx, query_chunk_size=chunk, **kw)
    assert chunked.shape == dense.shape
    assert torch.equal(chunked, dense), "chunked reference must be bitwise-identical to the dense face"


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires NPU")
@pytest.mark.parametrize("lengths,shard_start,query_len,topk", CASES)
@pytest.mark.parametrize("chunk", [512, 1024])
def test_chunked_equals_dense_bitwise_npu(lengths, shard_start, query_len, topk, chunk):
    q, k, gates, weights, ape, ctx = _case("npu", lengths, shard_start, query_len, topk)
    kw = dict(index_head_dim=HEAD_DIM, index_topk=topk, index_kpool=KPOOL, alignment=64)
    dense = torch_kpool_topk_indices(q, k, gates, weights, ape, ctx, **kw)
    chunked = chunked_torch_kpool_topk_indices(q, k, gates, weights, ape, ctx, query_chunk_size=chunk, **kw)
    assert chunked.shape == dense.shape
    assert torch.equal(chunked, dense), "chunked reference must be bitwise-identical to the dense face on NPU"


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires NPU")
def test_selection_covers_causal_window_npu():
    """Every selected token id sits inside the row's causal window (document-local)."""
    lengths, shard_start, query_len, topk = CASES[0]
    q, k, gates, weights, ape, ctx = _case("npu", lengths, shard_start, query_len, topk)
    out = chunked_torch_kpool_topk_indices(
        q, k, gates, weights, ape, ctx,
        index_head_dim=HEAD_DIM, index_topk=topk, index_kpool=KPOOL, alignment=64, query_chunk_size=512,
    )
    boundaries = [0] + torch.tensor(lengths).cumsum(0).tolist()
    for row in range(query_len):
        pos = shard_start + row
        begin = max(x for x in boundaries[:-1] if x <= pos)
        valid = out[row][out[row] >= 0]
        assert bool(((valid >= begin) & (valid <= pos)).all())
