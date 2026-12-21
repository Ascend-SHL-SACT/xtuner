from __future__ import annotations

import functools
import math
import random
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from typing_extensions import Self

from transformers import AutoTokenizer
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.ops.comm.sequence_parallel import gather_for_sequence_parallel


if TYPE_CHECKING:
    from xtuner.v1.config import FSDPConfig
    from xtuner.v1.utils.load_spec import LoadSpec


def _local_tensor(value: torch.Tensor) -> torch.Tensor:
    """Return the local value used by Engram's local compute kernels."""

    return value.to_local() if isinstance(value, DTensor) else value


@torch.no_grad()
def initialize_engram_table_shard(
    weight: torch.Tensor,
    *,
    row_start: int,
    total_rows: int,
    seed: int,
    init_std: float = 0.02,
    block_rows: int = 65_536,
) -> None:
    """Initialize one Engram table shard with Megatron's block-seeded normal.

    Each fixed global row block owns one deterministic CPU generator stream.
    Ranks generate complete intersecting blocks and copy only their local
    slices, so concatenated shards are bitwise identical for every parallel
    size. Work happens on a temporary FP32 CPU buffer, then is copied back to
    ``weight`` (any device / dtype) so large tables never materialize fully on
    GPU during init.

    Args:
        weight: Owner-local table shard of shape ``[local_rows, embed_dim]``.
        row_start: First global row stored in ``weight``.
        total_rows: Global table row count (including padding).
        seed: Hash / table seed (Megatron ``hash_seed``).
        init_std: Normal distribution standard deviation.
        block_rows: Global rows per independent RNG stream.
    """
    if weight.ndim != 2:
        raise ValueError(f"Engram table shard must be 2-D, got shape {tuple(weight.shape)}")
    row_end = row_start + int(weight.shape[0])
    if row_start < 0 or row_end > total_rows:
        raise ValueError(
            f"Engram table shard [{row_start}, {row_end}) lies outside the configured global table [0, {total_rows})."
        )
    if row_start == row_end:
        return
    if init_std < 0:
        raise ValueError(f"init_std must be non-negative, got {init_std}")
    if block_rows <= 0:
        raise ValueError(f"block_rows must be positive, got {block_rows}")

    embed_dim = int(weight.shape[1])
    cpu_weight = torch.empty(weight.shape, dtype=torch.float32, device="cpu")
    first_block = row_start // block_rows
    final_block = (row_end - 1) // block_rows
    generator = torch.Generator(device="cpu")
    modulus = 2**63 - 1
    for block_index in range(first_block, final_block + 1):
        block_start = block_index * block_rows
        block_end = min(block_start + block_rows, total_rows)
        generator.manual_seed((int(seed) + 0x9E3779B97F4A7C15 * int(block_index + 1)) % modulus)
        block = torch.empty((block_end - block_start, embed_dim), dtype=torch.float32, device="cpu")
        nn.init.normal_(block, mean=0.0, std=init_std, generator=generator)
        overlap_start = max(row_start, block_start)
        overlap_end = min(row_end, block_end)
        destination = slice(overlap_start - row_start, overlap_end - row_start)
        source = slice(overlap_start - block_start, overlap_end - block_start)
        cpu_weight[destination].copy_(block[source])
    weight.copy_(cpu_weight.to(device=weight.device, dtype=weight.dtype))


def init_ngram_device_mesh(
    *, device: str, world_size: int, ngram_parallel_size: int, mesh_prefix: str = "default"
) -> tuple[DeviceMesh, DeviceMesh, DeviceMesh] | tuple[None, None, None]:
    """Create the independent ``(ngram_fsdp, ngram)`` mesh.

    A size of one deliberately returns no mesh so the existing outer FSDP path remains unchanged.  All ranks must call
    this function in the same order.
    """
    if ngram_parallel_size <= 0 or world_size % ngram_parallel_size:
        raise ValueError("ngram_parallel_size must be a positive divisor of world_size")
    if ngram_parallel_size == 1:
        return None, None, None
    root = init_device_mesh(
        device,
        (world_size // ngram_parallel_size, ngram_parallel_size),
        mesh_dim_names=(f"{mesh_prefix}.ngram_fsdp", f"{mesh_prefix}.ngram"),
    )
    return root, root[f"{mesh_prefix}.ngram_fsdp"], root[f"{mesh_prefix}.ngram"]


def _validate_position_ids(
    position_ids: torch.Tensor,
    expected_shape: torch.Size | tuple[int, int] | None = None,
    *,
    message: str = "Engram position_ids must have shape [B,T].",
) -> torch.Tensor:
    """Validate the canonical 2D Engram position representation."""

    if position_ids.dim() != 2 or (expected_shape is not None and position_ids.shape != expected_shape):
        raise ValueError(message)
    return position_ids


def _engram_segment_ids(position_context: torch.Tensor, seq_ctx: SequenceContext) -> torch.Tensor:
    """Identify packed samples by global token index, independently of
    positions."""
    indices = torch.arange(position_context.shape[1], device=position_context.device)
    boundaries = seq_ctx.cu_seq_lens_q[1:-1].to(device=indices.device, dtype=torch.long)
    segments = torch.searchsorted(boundaries, indices, right=True)
    return segments.unsqueeze(0).expand(position_context.shape[0], -1)


def _valid_position_shift(position_ids: torch.Tensor, delay: int) -> torch.Tensor:
    """Return a mask for convolution terms whose position gap is valid."""

    if position_ids.dim() != 2:
        raise ValueError("Position IDs must have shape [B,T].")
    if delay < 0:
        raise ValueError("Convolution delay must be non-negative.")

    valid = torch.zeros_like(position_ids, dtype=torch.bool)
    if delay == 0:
        valid.fill_(True)
    elif delay < position_ids.shape[1]:
        valid[:, delay:] = position_ids[:, delay:] - position_ids[:, :-delay] == delay
    return valid.unsqueeze(-1)


def resolve_text_position_ids(seq_ctx: SequenceContext) -> torch.Tensor:
    """Return the canonical 2D text positions used by Engram addressing.

    Plain text positions are returned as-is; Qwen's 4-plane mrope positions are reduced to their text plane (plane 0).
    """

    position_ids: torch.Tensor | None = seq_ctx.position_ids
    if position_ids is None:
        raise ValueError("Qwen3.5 Engram requires text position_ids.")
    if position_ids.dim() == 3:
        if position_ids.shape[0] != 4:
            raise ValueError("Qwen3.5 Engram expects 2D positions or Qwen's 4-plane positions.")
        position_ids = position_ids[0]
    return _validate_position_ids(
        position_ids,
        message="Qwen3.5 Engram expects 2D positions or Qwen's 4-plane positions.",
    )


class NGramConfig(BaseModel):
    """Configuration contract for the Qwen3.5 Engram memory."""

    model_config = ConfigDict(extra="forbid")

    ngram_orders: list[int] = Field(default_factory=lambda: [2, 3])
    num_hash_heads: int = 2
    hash_embedding_dim: int = 32
    table_size_per_ngram: list[int] = Field(default_factory=lambda: [4093, 4099])
    seed: int = 0
    init_std: float = 0.02
    pad_token_id: int = 0
    injection_layer: int = 1
    conv_kernel_size: int = 4
    conv_dilation: int = 3
    conv_zero_init: bool = True
    gate_signed_sqrt: bool = True
    token_compression: Literal["identity", "normalize"] | None = None
    tokenizer_name_or_path: str | None = None

    @model_validator(mode="after")
    def _validate_values(self) -> Self:
        if not self.ngram_orders or any(order <= 0 for order in self.ngram_orders):
            raise ValueError("ngram_orders must contain positive integers.")

        if len(self.table_size_per_ngram) != len(self.ngram_orders):
            raise ValueError("table_size_per_ngram must contain one size per n-gram order.")

        if any(size <= 0 for size in self.table_size_per_ngram):
            raise ValueError("table_size_per_ngram must contain positive integers.")

        if self.num_hash_heads <= 0 or self.hash_embedding_dim <= 0:
            raise ValueError("num_hash_heads and hash_embedding_dim must be positive.")

        if self.seed < 0 or self.pad_token_id < 0 or self.injection_layer < 0:
            raise ValueError("seed, pad_token_id, and injection_layer must be non-negative.")

        if self.init_std < 0:
            raise ValueError("init_std must be non-negative.")

        if self.conv_kernel_size <= 0 or self.conv_dilation <= 0:
            raise ValueError("conv_kernel_size and conv_dilation must be positive.")

        if self.token_compression == "normalize" and not self.tokenizer_name_or_path:
            raise ValueError("Normalize token compression requires tokenizer_name_or_path.")

        return self


class EngramModelConfig(Protocol):
    """Minimal model configuration required by :class:`EngramMemory`."""

    engram_config: NGramConfig
    vocab_size: int
    hidden_size: int
    rms_norm_eps: float


class VocabParallelEmbedding(nn.Module):
    """Embedding whose rows are owned by a NGram mesh (contiguous ownership).

    Distributed lookup routes requests to the rank owning each contiguous row range.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        ngram_parallel_size: int = 1,
        shard_alignment: int | None = None,
        ngram_mesh: DeviceMesh | None = None,
        device: torch.device | None = None,
        seed: int = 0,
        init_std: float = 0.02,
        initialize: bool = True,
    ) -> None:
        super().__init__()
        if ngram_parallel_size > 1 and ngram_mesh is None:
            raise ValueError("ngram_mesh is required when ngram_parallel_size > 1")
        if ngram_mesh is not None and ngram_mesh.size() != ngram_parallel_size:
            raise ValueError("ngram_mesh size must equal ngram_parallel_size")
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.ngram_parallel_size = int(ngram_parallel_size)
        self.seed = int(seed)
        self.init_std = float(init_std)
        if shard_alignment is None:
            shard_alignment = self.ngram_parallel_size
        if shard_alignment <= 0 or shard_alignment % self.ngram_parallel_size:
            raise ValueError("shard_alignment must be a positive multiple of ngram_parallel_size")
        self.shard_alignment = int(shard_alignment)
        self.padded_num_embeddings = (
            (self.num_embeddings + self.shard_alignment - 1) // self.shard_alignment * self.shard_alignment
        )
        rank = ngram_mesh.get_local_rank() if ngram_mesh is not None else 0
        # Cache the NGram process group up front: after an outer FSDP wrap the
        # weight's device_mesh becomes the concatenated (ngram_fsdp, ngram) spmd
        # mesh, from which the routing group can no longer be recovered.
        self._ngram_group = ngram_mesh.get_group() if ngram_mesh is not None and ngram_parallel_size > 1 else None
        self.rows_per_rank = self.padded_num_embeddings // self.ngram_parallel_size
        self.local_row_start = self.rows_per_rank * rank
        self.local_row_end = self.local_row_start + self.rows_per_rank
        self._cached_row_ends: torch.Tensor | None = None
        # Allocate only the owner-local shard — never the full global table.
        local = torch.empty((self.rows_per_rank, embedding_dim), device=device)
        if ngram_mesh is not None and ngram_parallel_size > 1:
            self.weight = nn.Parameter(DTensor.from_local(local, ngram_mesh, [Shard(0)], run_check=False))
        else:
            self.weight = nn.Parameter(local)
        if initialize and not self.weight.is_meta:
            self.init_table_weights()

    def init_table_weights(self) -> None:
        """Fill the local shard with Megatron block-seeded normals (CPU then
        H2D)."""
        local = _local_tensor(self.weight)
        if isinstance(self.weight, DTensor):
            from xtuner.v1.utils.interleaved_shard import RuntimeLayout

            runs = RuntimeLayout.from_dtensor(self.weight).owned_runs()
            if runs:
                for run in runs:
                    segment = local[run.local_start : run.local_start + run.local_size]
                    initialize_engram_table_shard(
                        segment,
                        row_start=int(run.global_offset[0]),
                        total_rows=self.padded_num_embeddings,
                        seed=self.seed,
                        init_std=self.init_std,
                    )
                return
        initialize_engram_table_shard(
            local,
            row_start=self.local_row_start,
            total_rows=self.padded_num_embeddings,
            seed=self.seed,
            init_std=self.init_std,
        )

    def forward(self, global_ids: torch.Tensor) -> torch.Tensor:
        """Look up rows for the global ids, routing each id to its owner rank.

        The distributed path issues one owner-sorted all-to-all for ids and one
        for values. Both count lists are produced by a single device-to-host
        transfer, so the lookup costs exactly one host synchronization
        regardless of the ngram-parallel size. Ids are range-checked only on
        the single-rank path: a distributed bounds check would force extra
        device-to-host syncs, and ``EngramMemory`` guards its hash output with
        an asynchronous device-side assert instead.

        Args:
            global_ids (torch.Tensor): Integer tensor of global row ids.

        Returns:
            torch.Tensor: Embedded rows shaped ``[*global_ids.shape, embedding_dim]``.
        """
        self._validate_global_ids(global_ids)
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        if self.ngram_parallel_size == 1:
            return F.embedding(global_ids, weight)
        # Import lazily: the XTuner ops package imports optional dispatcher
        # components and must not slow or cycle the base module import path.
        from xtuner.v1.ops.comm.all_to_all import all_to_all_single_autograd

        group = self._ngram_group
        if group is None:
            raise RuntimeError("Distributed Engram lookup requires an n-gram process group.")
        perm, send_ids, send_splits, recv_splits = self._route_to_owners(global_ids.reshape(-1))
        received = all_to_all_single_autograd(
            send_ids,
            group=group,
            input_split_sizes=send_splits,
            output_split_sizes=recv_splits,
        ).to(torch.long)
        local_values = F.embedding(received, weight)
        returned = all_to_all_single_autograd(
            local_values,
            group=group,
            input_split_sizes=recv_splits,
            output_split_sizes=send_splits,
        )
        return self._regather(returned, perm, global_ids.shape)

    def _validate_global_ids(self, global_ids: torch.Tensor) -> None:
        if global_ids.dtype.is_floating_point or global_ids.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise ValueError("global_ids must be an integer tensor")
        # Eager range-check only on the single-rank path; a distributed bounds
        # check would force extra device-to-host syncs, and ``EngramMemory``
        # guards its hash output with an async device-side assert instead.
        if (
            self.ngram_parallel_size == 1
            and global_ids.numel()
            and (int(global_ids.min()) < 0 or int(global_ids.max()) >= self.num_embeddings)
        ):
            raise ValueError(f"global_ids must be in [0, {self.num_embeddings})")

    def _owner_row_ends(self, device: torch.device) -> torch.Tensor:
        if self._cached_row_ends is None or self._cached_row_ends.device != device:
            self._cached_row_ends = torch.tensor(
                [self.rows_per_rank * (i + 1) for i in range(self.ngram_parallel_size)],
                dtype=torch.long,
                device=device,
            )
        return self._cached_row_ends

    def _route_to_owners(self, flat_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
        ends = self._owner_row_ends(flat_ids.device)
        # A row equal to an interval end belongs to the next interval.
        owners = torch.bucketize(flat_ids, ends[:-1], right=True)
        # Stable owner sort groups each owner's request block; regathering inverts
        # this permutation without any per-owner nonzero()/item() synchronization.
        perm = torch.argsort(owners, stable=True)
        send_ids = flat_ids[perm] - self.rows_per_rank * owners[perm]
        send_counts = torch.bincount(owners, minlength=self.ngram_parallel_size).to(torch.int64)
        recv_counts = torch.empty_like(send_counts)
        torch.distributed.all_to_all_single(recv_counts, send_counts, group=self._ngram_group)
        # One stacked device-to-host transfer keeps a single sync point here.
        stacked = torch.stack((send_counts, recv_counts)).cpu().tolist()
        send_splits = [int(value) for value in stacked[0]]
        recv_splits = [int(value) for value in stacked[1]]
        return perm, send_ids, send_splits, recv_splits

    def _regather(self, returned: torch.Tensor, perm: torch.Tensor, out_shape: torch.Size) -> torch.Tensor:
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(perm.numel(), device=perm.device)
        return returned[inverse].reshape(*out_shape, self.embedding_dim)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value == 2:
        return True
    if value % 2 == 0:
        return False
    factor = 3
    while factor * factor <= value:
        if value % factor == 0:
            return False
        factor += 2
    return True


def _next_unique_prime_at_or_after(start: int, seen: set[int]) -> int:
    candidate = max(2, int(start))
    while candidate in seen or not _is_prime(candidate):
        candidate += 1
    seen.add(candidate)
    return candidate


def build_hash_moduli(table_size_per_ngram: Sequence[int], num_hash_heads: int) -> tuple[int, ...]:
    """Build one unique prime modulus for every order/head table."""

    if int(num_hash_heads) <= 0:
        raise ValueError("num_hash_heads must be positive.")

    seen: set[int] = set()
    result: list[int] = []
    for base_size in table_size_per_ngram:
        candidate = int(base_size)
        if candidate <= 0:
            raise ValueError("Engram table sizes must be positive.")
        for _ in range(int(num_hash_heads)):
            prime = _next_unique_prime_at_or_after(candidate, seen)
            result.append(prime)
            candidate = prime + 1
    return tuple(result)


def build_hash_multipliers(ngram_orders: Sequence[int], seed: int) -> tuple[tuple[int, ...], ...]:
    """Build deterministic LET-compatible int64 hash multipliers."""

    orders = tuple(int(order) for order in ngram_orders)
    if not orders or any(order <= 0 for order in orders):
        raise ValueError("ngram_orders must contain positive integers.")

    rng = random.Random(int(seed))
    rows: list[list[int]] = []
    for order_index, order in enumerate(orders):
        values: list[int] = []
        for token_index in range(order):
            value = rng.randrange(1, 2**31 - 1)
            if value % 2 == 0:
                value += 1
            values.append(value + 10007 * (order_index + 1) * (token_index + 1))
        rows.append(values)

    maximum_order = max(orders)
    return tuple(tuple(row + [1] * (maximum_order - len(row))) for row in rows)


def _normalize_token_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = unicodedata.normalize("NFD", text)
    text = "".join(character for character in text if unicodedata.category(character) != "Mn")
    return " ".join(text.lower().split()).strip()


def build_compression_lookup(tokenizer: Any, mode: str = "normalize") -> torch.Tensor:
    """Build the optional tokenizer-aware compression buffer used by Engram."""

    vocab_size = len(tokenizer)
    if mode == "identity":
        return torch.arange(vocab_size, dtype=torch.long)
    if mode != "normalize":
        raise ValueError(f"Unsupported compression mode: {mode!r}.")

    key_to_id: dict[str, int] = {}
    lookup = torch.empty(vocab_size, dtype=torch.long)
    for token_id in range(vocab_size):
        decoded = tokenizer.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in decoded:
            key = str(tokenizer.convert_ids_to_tokens(token_id))
        else:
            normalized = _normalize_token_text(decoded)
            key = normalized if normalized else decoded
        compressed_id = key_to_id.get(key)
        if compressed_id is None:
            compressed_id = len(key_to_id)
            key_to_id[key] = compressed_id
        lookup[token_id] = compressed_id
    return lookup


def _pad_lookup_to_vocab(lookup: torch.Tensor, target_vocab_size: int) -> torch.Tensor:
    if lookup.numel() == target_vocab_size:
        return lookup
    if lookup.numel() > target_vocab_size:
        return lookup[:target_vocab_size].contiguous()
    padded = torch.empty(target_vocab_size, dtype=torch.long)
    padded[: lookup.numel()] = lookup
    padded[lookup.numel() :] = torch.arange(lookup.numel(), target_vocab_size, dtype=torch.long)
    return padded


@functools.lru_cache(maxsize=None)
def _cached_compression_lookup(tokenizer_name_or_path: str, mode: str, vocab_size: int) -> torch.Tensor:
    """Build the tokenizer-derived lookup once per process.

    ``EngramMemory.__init__`` and ``reset_hash_buffers`` both need the lookup; caching keeps the tokenizer
    read (disk or Hub) to a single load per process instead of one per construction plus one per weight
    initialization.

    Args:
        tokenizer_name_or_path (str): Tokenizer path or Hub id.
        mode (str): Token compression mode (``"normalize"``).
        vocab_size (int): Model vocabulary size the lookup is padded/truncated to.

    Returns:
        torch.Tensor: CPU ``int64`` lookup of length ``vocab_size``.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path)
    return _pad_lookup_to_vocab(build_compression_lookup(tokenizer, mode=mode), vocab_size)


_ENGRAM_ADDRESSING_FIELDS = (
    "ngram_orders",
    "table_size_per_ngram",
    "num_hash_heads",
    "hash_embedding_dim",
    "seed",
    "pad_token_id",
    "token_compression",
)


def check_engram_config(saved_model_cfg: dict, current_model_cfg: dict) -> None:
    """Fail fast when the Engram addressing drifted from the checkpoint being
    resumed.

    Only the fields that determine the hash addressing are compared: they keep every tensor shape
    identical while silently pointing the loaded table at different rows. The ``compression_lookup``
    buffer and the table itself are restored from the checkpoint, and the table initialization is
    invariant to ``ngram_parallel_size``, so neither the tokenizer path nor the runtime parallel
    topology blocks a resume. Fields absent on either side (e.g. a non-Engram checkpoint) are skipped.
    The DCP planners store only the logical table rows and re-pad them to the runtime shard alignment
    on load, so a resume with a different world size keeps the same table rows.

    A checkpoint written by an older recipe may store ``token_compression=None`` even though the lookup
    was applied from a training script; that single migration is accepted because the buffer is restored
    from the checkpoint, so the addressing is unchanged.

    Args:
        saved_model_cfg (dict): Model configuration recorded in the checkpoint.
        current_model_cfg (dict): Model configuration of the current run.

    Returns:
        None
    """
    saved_spec = saved_model_cfg.get("engram_config")
    current_spec = current_model_cfg.get("engram_config")
    if not isinstance(saved_spec, dict) or not isinstance(current_spec, dict):
        return

    mismatched: dict[str, tuple[object, object]] = {}
    for field in _ENGRAM_ADDRESSING_FIELDS:
        saved = saved_spec.get(field)
        current = current_spec.get(field)
        if saved == current:
            continue
        if field == "token_compression" and saved is None and current is not None:
            # Legacy recipes configured the lookup from the training script after the
            # Trainer was built; the restored buffer keeps the addressing identical.
            continue
        mismatched[field] = (saved, current)
    if mismatched:
        details = "\n".join(
            f"  - {field}: checkpoint={saved!r}, current={current!r}" for field, (saved, current) in mismatched.items()
        )
        raise ValueError(
            "Resume checkpoint was saved with a different Engram addressing configuration; "
            f"the following fields must match the checkpoint:\n{details}"
        )


class PositionAwareCausalDepthwiseConv1d(nn.Module):
    """Engram short convolution with position-aware boundaries and state tails.

    This intentionally remains separate from ``ops.gated_deltanet.causal_conv1d``:
    that CUDA kernel has a different channel layout and state contract, and does
    not support the Engram dilation/position semantics.
    """

    def __init__(self, hidden_size: int, kernel_size: int, dilation: int, eps: float, zero_init: bool) -> None:
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        self.receptive_tail = (self.kernel_size - 1) * self.dilation
        self.zero_init = bool(zero_init)
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=self.kernel_size,
            groups=hidden_size,
            padding=self.receptive_tail,
            dilation=self.dilation,
            bias=False,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Re-apply the configured convolution initialization.

        Model-level ``init_weights`` re-randomizes every ``weight`` it finds, so
        model variants must call this afterwards to honor ``conv_zero_init``.
        """

        if self.zero_init:
            nn.init.zeros_(self.conv.weight)

    def forward(
        self,
        values: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        segment_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the causal convolution."""

        if values.dim() != 3:
            raise ValueError("Engram convolution expects values [B,T,H] and positions [B,T].")
        _validate_position_ids(
            position_ids,
            values.shape[:2],
            message="Engram convolution expects values [B,T,H] and positions [B,T].",
        )
        if segment_ids is not None:
            _validate_position_ids(segment_ids, values.shape[:2], message="segment_ids must have shape [B,T].")
        if values.shape[1] == 0:
            return values
        full_values = values
        full_positions = position_ids

        normalized = F.rms_norm(
            full_values,
            self.norm.normalized_shape,
            _local_tensor(self.norm.weight),
            self.norm.eps,
        )
        conv_weight = _local_tensor(self.conv.weight)
        # One stacked device-side check keeps the fast/slow decision to a single host synchronization.
        contiguous = full_positions.shape[1] <= 1
        if not contiguous:
            ok = full_positions[:, 1:] - full_positions[:, :-1] == 1
            if segment_ids is not None:
                ok = ok & segment_ids[:, 1:].eq(segment_ids[:, :-1])
            contiguous = bool(ok.all())
        if contiguous:
            output = F.conv1d(
                normalized.transpose(1, 2),
                conv_weight,
                bias=None,
                stride=self.conv.stride,
                padding=self.conv.padding,
                dilation=self.conv.dilation,
                groups=self.conv.groups,
            )
            output = F.silu(output[..., : full_values.shape[1]]).transpose(1, 2).contiguous()
        else:
            output = torch.zeros_like(normalized)
            for kernel_index in range(self.kernel_size):
                delay = (self.kernel_size - 1 - kernel_index) * self.dilation
                if delay == 0:
                    shifted = normalized
                elif delay >= normalized.shape[1]:
                    shifted = torch.zeros_like(normalized)
                else:
                    shifted = torch.cat(
                        (torch.zeros_like(normalized[:, :delay]), normalized[:, :-delay]),
                        dim=1,
                    )
                valid = _valid_position_shift(full_positions, delay)
                if segment_ids is not None and 0 < delay < segment_ids.shape[1]:
                    same_segment = torch.zeros_like(segment_ids, dtype=torch.bool)
                    same_segment[:, delay:] = segment_ids[:, delay:].eq(segment_ids[:, :-delay])
                    valid = valid & same_segment.unsqueeze(-1)
                valid = valid.to(normalized.dtype)
                weight = conv_weight[:, 0, kernel_index].view(1, 1, -1)
                output = output + shifted * valid * weight
            output = F.silu(output)

        return output[:, : values.shape[1]]


def _hash_ngram_ids(
    input_ids: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    compression_lookup: torch.Tensor,
    pad_token_id: int,
    ngram_orders: Sequence[int],
    num_hash_heads: int,
    hash_moduli: torch.Tensor,
    hash_multipliers: torch.Tensor,
    segment_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute local hash rows without owning a second copy of the hash
    buffers."""
    if input_ids.dim() != 2:
        raise ValueError("Engram token and position tensors must both have shape [B,T].")
    _validate_position_ids(position_ids, input_ids.shape)
    if segment_ids is not None:
        _validate_position_ids(segment_ids, input_ids.shape, message="segment_ids must have shape [B,T].")
        segment_ids = segment_ids.to(input_ids.device)
    lookup = compression_lookup.to(input_ids.device)
    torch._assert_async((input_ids >= 0).all())
    torch._assert_async((input_ids < lookup.numel()).all())
    compressed = lookup[input_ids].to(torch.long)
    compressed_pad = lookup[pad_token_id].to(torch.long)
    length = input_ids.shape[1]
    slots = []
    head_offset = 0
    for order_index, order in enumerate(ngram_orders):
        mixed = torch.zeros_like(compressed)
        for delay in range(order):
            if delay == 0:
                shifted = compressed
            elif delay >= length:
                shifted = compressed_pad.expand_as(compressed)
            else:
                shifted = torch.cat((compressed_pad.expand(compressed.shape[0], delay), compressed[:, :-delay]), dim=1)
                valid = position_ids.ge(delay)
                if segment_ids is not None:
                    same_segment = torch.cat(
                        (
                            torch.zeros_like(segment_ids[:, :delay], dtype=torch.bool),
                            segment_ids[:, delay:].eq(segment_ids[:, :-delay]),
                        ),
                        dim=1,
                    )
                    valid = valid & same_segment
                shifted = torch.where(valid, shifted, compressed_pad)
            mixed = torch.bitwise_xor(mixed, shifted * hash_multipliers[order_index, delay].to(input_ids.device))
        moduli = hash_moduli[head_offset : head_offset + num_hash_heads].to(input_ids.device)
        slots.append(torch.remainder(mixed.unsqueeze(-1), moduli))
        head_offset += num_hash_heads
    return torch.cat(slots, dim=-1)


@dataclass(frozen=True)
class _EngramContext:
    """Validated addressing and convolution context for one forward call."""

    token_ids: torch.Tensor
    position_ids: torch.Tensor
    segment_ids: torch.Tensor
    current_positions: torch.Tensor
    target_start: int
    target_length: int
    sp_mesh: DeviceMesh | None


@dataclass(frozen=True)
class EngramTableLayout:
    """Checkpoint-visible layout of one Engram hash table.

    Args:
        param_name (str): Module-relative parameter name of the table.
        logical_rows (int): Addressable row count; padding rows are runtime-only.
    """

    param_name: str
    logical_rows: int


class EngramMemory(nn.Module):
    """Causal hard n-gram memory with a replicated, trainable hash table.

    When ``engram_config.token_compression`` is set, construction reads ``tokenizer_name_or_path`` (local
    disk or the Hub); the resulting lookup is cached per process and reused by ``reset_hash_buffers``.
    """

    def __init__(
        self,
        config: EngramModelConfig,
        ngram_mesh: DeviceMesh | None = None,
        ngram_root_mesh: DeviceMesh | None = None,
    ) -> None:
        super().__init__()
        spec = getattr(config, "engram_config", None)
        if spec is None:
            raise ValueError("EngramMemory requires engram_config")
        self.spec = spec
        self.ngram_fsdp_mesh: DeviceMesh | None = None
        if ngram_root_mesh is not None:
            if ngram_root_mesh.mesh_dim_names is None:
                raise ValueError("The n-gram root mesh must be named.")
            self.ngram_fsdp_mesh = ngram_root_mesh[ngram_root_mesh.mesh_dim_names[0]]
        self.hidden_size = int(config.hidden_size)
        self.ngram_orders = tuple(spec.ngram_orders)
        self.num_hash_heads = int(spec.num_hash_heads)
        self.hash_embedding_dim = int(spec.hash_embedding_dim)
        self.maximum_order = max(self.ngram_orders)

        compression_lookup = self._build_compression_lookup(config.vocab_size, torch.get_default_device())
        compression_lookup = compression_lookup.to(dtype=torch.long)
        if compression_lookup.dim() != 1 or compression_lookup.numel() != config.vocab_size:
            raise ValueError("compression_lookup must contain exactly one int64 entry per vocabulary token.")
        if not 0 <= int(spec.pad_token_id) < int(config.vocab_size):
            raise ValueError(f"Engram pad_token_id must be inside the vocabulary, got {spec.pad_token_id}.")
        self.register_buffer("compression_lookup", compression_lookup, persistent=True)

        moduli = build_hash_moduli(spec.table_size_per_ngram, self.num_hash_heads)
        offsets = [0]
        for size in moduli[:-1]:
            offsets.append(offsets[-1] + int(size))
        self.register_buffer("hash_moduli", torch.tensor(moduli, dtype=torch.long), persistent=True)
        self.register_buffer("hash_offsets", torch.tensor(offsets, dtype=torch.long), persistent=True)
        self.register_buffer(
            "hash_multipliers",
            torch.tensor(
                build_hash_multipliers(self.ngram_orders, int(spec.seed)),
                dtype=torch.long,
            ),
            persistent=True,
        )

        # The NGram parallel size is derived from the mesh: the model-level
        # TransformerConfig.ngram_parallel_size is the single authoritative source.
        ngram_parallel_size = ngram_mesh.size() if ngram_mesh is not None else 1
        self.embedding: VocabParallelEmbedding | nn.Embedding
        if ngram_parallel_size > 1:
            self.embedding = VocabParallelEmbedding(
                sum(moduli),
                self.hash_embedding_dim,
                ngram_parallel_size=ngram_parallel_size,
                shard_alignment=ngram_root_mesh.size() if ngram_root_mesh is not None else ngram_parallel_size,
                ngram_mesh=ngram_mesh,
                seed=int(spec.seed),
                init_std=float(spec.init_std),
                initialize=False,
            )
        else:
            self.embedding = nn.Embedding(sum(moduli), self.hash_embedding_dim)
        memory_width = len(self.ngram_orders) * self.num_hash_heads * self.hash_embedding_dim
        self.key_proj = nn.Linear(memory_width, self.hidden_size, bias=False)
        self.value_proj = nn.Linear(memory_width, self.hidden_size, bias=False)
        self.key_norm = nn.RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.query_norm = nn.RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.short_conv = PositionAwareCausalDepthwiseConv1d(
            self.hidden_size,
            int(spec.conv_kernel_size),
            int(spec.conv_dilation),
            config.rms_norm_eps,
            bool(spec.conv_zero_init),
        )
        self.last_gate: torch.Tensor | None = None
        if ngram_mesh is not None and ngram_parallel_size > 1:
            # Table rows are already sharded; every other NGram parameter is a
            # logical replica across the NGram dimension.
            for module in self.modules():
                for name, parameter in list(module.named_parameters(recurse=False)):
                    if module is self.embedding and name == "weight":
                        continue
                    if not isinstance(parameter, DTensor):
                        module.register_parameter(
                            name,
                            nn.Parameter(
                                distribute_tensor(parameter, ngram_mesh, [Replicate()]),
                                requires_grad=parameter.requires_grad,
                            ),
                        )
        # Non-meta unit-test / eager construction: fill the table once here.
        # Meta → FSDP `to_empty` paths defer to :meth:`init_extra_weights`.
        if not self.embedding.weight.is_meta:
            self._init_embedding_table()

    def _build_compression_lookup(self, vocab_size: int, device: torch.device) -> torch.Tensor:
        mode = self.spec.token_compression
        if mode is None or mode == "identity":
            return torch.arange(vocab_size, dtype=torch.long, device=device)
        tokenizer_name_or_path = cast(str, self.spec.tokenizer_name_or_path)
        lookup = _cached_compression_lookup(tokenizer_name_or_path, mode, vocab_size)
        # ``.to(device)`` aliases the cached CPU tensor on CPU; clone so the buffer owns its storage.
        return lookup.to(device=device, dtype=torch.long).clone()

    def _init_embedding_table(self) -> None:
        """Initialize the hash table with Megatron local-shard block
        seeding."""
        embedding = self.embedding
        weight = embedding.weight
        seed = int(self.spec.seed)
        init_std = float(self.spec.init_std)
        if isinstance(embedding, VocabParallelEmbedding):
            embedding.seed = seed
            embedding.init_std = init_std
            embedding.init_table_weights()
            return

        local = _local_tensor(weight)
        total_rows = int(weight.shape[0])
        if isinstance(weight, DTensor):
            from xtuner.v1.utils.interleaved_shard import RuntimeLayout

            for run in RuntimeLayout.from_dtensor(weight).owned_runs():
                segment = local[run.local_start : run.local_start + run.local_size]
                initialize_engram_table_shard(
                    segment,
                    row_start=int(run.global_offset[0]),
                    total_rows=total_rows,
                    seed=seed,
                    init_std=init_std,
                )
            return
        initialize_engram_table_shard(
            local,
            row_start=0,
            total_rows=total_rows,
            seed=seed,
            init_std=init_std,
        )

    def init_extra_weights(self) -> set[str]:
        """Initialize the Engram embedding table; skip the default full_tensor
        path.

        Returns:
            set[str]: Relative parameter names already initialized.
        """
        self._init_embedding_table()
        return {"embedding.weight"}

    def dcp_table_layout(self) -> EngramTableLayout | None:
        """Return the checkpoint-visible layout of the hash table.

        The table is padded to the runtime shard alignment, but only ``num_embeddings`` rows are
        addressable. DCP uses this layout to persist exactly the logical rows and re-pad on load.

        Returns:
            EngramTableLayout | None: The table layout, or ``None`` when this module's embedding
                cannot have runtime padding (``ngram_parallel_size == 1``).
        """
        embedding = self.embedding
        if not isinstance(embedding, VocabParallelEmbedding):
            return None
        return EngramTableLayout(param_name="embedding.weight", logical_rows=embedding.num_embeddings)

    def reset_hash_buffers(self) -> None:
        """Rebuild deterministic buffers after meta/`to_empty` initialization.

        Model construction happens on the meta device; FSDP then calls
        ``to_empty()``, which leaves persistent buffers as garbage. Rotary
        embeddings already rebuild on CPU for the same reason. Engram hash
        metadata and the configured compression lookup must be reconstructed
        from ``self.spec`` before the first forward.
        """
        moduli = build_hash_moduli(self.spec.table_size_per_ngram, self.num_hash_heads)
        offsets = [0]
        for size in moduli[:-1]:
            offsets.append(offsets[-1] + int(size))
        compression_lookup = cast(torch.Tensor, self.compression_lookup)
        device = compression_lookup.device
        self.hash_moduli = torch.tensor(moduli, dtype=torch.long, device=device)
        self.hash_offsets = torch.tensor(offsets, dtype=torch.long, device=device)
        self.hash_multipliers = torch.tensor(
            build_hash_multipliers(self.ngram_orders, int(self.spec.seed)),
            dtype=torch.long,
            device=device,
        )
        compression_lookup.copy_(self._build_compression_lookup(compression_lookup.numel(), device))

    def set_compression_lookup(self, lookup: torch.Tensor) -> None:
        compression_lookup = cast(torch.Tensor, self.compression_lookup)
        if lookup.dim() != 1 or lookup.numel() != compression_lookup.numel():
            raise ValueError("New compression lookup must preserve the vocabulary cardinality.")
        compression_lookup.copy_(lookup.to(device=compression_lookup.device, dtype=torch.long))

    def hash_ids(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        segment_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return local row IDs shaped ``[batch, time, order * head]``."""
        compression_lookup = cast(torch.Tensor, self.compression_lookup)
        hash_moduli = cast(torch.Tensor, self.hash_moduli)
        hash_multipliers = cast(torch.Tensor, self.hash_multipliers)
        return _hash_ngram_ids(
            input_ids,
            position_ids,
            compression_lookup=compression_lookup,
            pad_token_id=int(self.spec.pad_token_id),
            ngram_orders=self.ngram_orders,
            num_hash_heads=self.num_hash_heads,
            hash_moduli=hash_moduli,
            hash_multipliers=hash_multipliers,
            segment_ids=segment_ids,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        token_context: torch.Tensor,
        *,
        position_context: torch.Tensor,
        current_position_ids: torch.Tensor,
        seq_ctx: SequenceContext,
    ) -> torch.Tensor:
        """Return the Engram contribution for the current hidden states.

        ``hidden_states`` always describes the **last** ``T`` tokens of ``token_context``: the non-SP path
        sets ``target_start = T_context - T``, so a longer context (MTP / prefix cache) must end at the
        current position. Under sequence parallelism ``token_context`` is the full padded sequence instead
        and ``target_start = sp_rank * T``.

        Args:
            hidden_states (torch.Tensor): Hidden states of this rank, shaped ``[B, T, H]``.
            token_context (torch.Tensor): Tokens used for addressing, shaped ``[B, T_context]``; under
                sequence parallelism this is the full padded sequence.
            position_context (torch.Tensor): Positions aligned with ``token_context``, shaped
                ``[B, T_context]``.
            current_position_ids (torch.Tensor): Positions aligned with ``hidden_states``, shaped
                ``[B, T]``.
            seq_ctx (SequenceContext): Sequence metadata providing the SP mesh, packed boundaries and
                ``raw_input_ids``.

        Returns:
            torch.Tensor: Gated memory value plus its causal-conv contribution, shaped ``[B, T, H]``.
        """

        context = self._prepare_context(
            hidden_states,
            token_context,
            position_context,
            current_position_ids,
            seq_ctx=seq_ctx,
        )
        gated_value = self._lookup_and_gate(hidden_states, context)
        conv_output = self._convolve(gated_value, context)
        return gated_value + conv_output

    def _prepare_context(
        self,
        hidden_states: torch.Tensor,
        token_context: torch.Tensor,
        position_context: torch.Tensor,
        current_position_ids: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
    ) -> _EngramContext:
        """Validate inputs and resolve global SP addressing and packed
        segments."""
        if hidden_states.dim() != 3:
            raise ValueError("Engram hidden_states must have shape [B,T,H].")
        target_length = hidden_states.shape[1]
        sp_mesh = getattr(seq_ctx, "sequence_parallel_mesh", None)
        sp_enabled = sp_mesh is not None and sp_mesh.size() > 1
        if sp_enabled:
            if sp_mesh is None:
                raise RuntimeError("Sequence-parallel Engram addressing requires a mesh.")
            full_ids = seq_ctx.raw_input_ids
            if full_ids is None:
                raise ValueError("Engram sequence parallelism requires full input_ids.")
            token_context = full_ids
            position_context = gather_for_sequence_parallel(current_position_ids.contiguous(), dim=1, sp_mesh=sp_mesh)
            target_start = seq_ctx.sp_rank * target_length
            if token_context.shape[1] != target_length * sp_mesh.size():
                raise ValueError("Engram SP requires equally sized, padded contiguous sequence shards.")
        else:
            target_start = token_context.shape[1] - target_length
        if token_context.dim() != 2 or token_context.shape[0] != hidden_states.shape[0]:
            raise ValueError("Engram token and position context must align with the hidden-state batch.")
        _validate_position_ids(
            position_context,
            token_context.shape,
            message="Engram token and position context must align with the hidden-state batch.",
        )
        if token_context.shape[1] < target_length:
            raise ValueError("Engram token context cannot be shorter than hidden states.")
        _validate_position_ids(
            current_position_ids,
            hidden_states.shape[:2],
            message="Current Engram positions must match hidden states [B,T].",
        )

        segment_ids = _engram_segment_ids(position_context, seq_ctx)
        return _EngramContext(
            token_ids=token_context,
            position_ids=position_context,
            segment_ids=segment_ids,
            current_positions=current_position_ids,
            target_start=target_start,
            target_length=target_length,
            sp_mesh=sp_mesh if sp_enabled else None,
        )

    def _lookup_and_gate(self, hidden_states: torch.Tensor, context: _EngramContext) -> torch.Tensor:
        """Look up the current tokens and apply the normalized query/key
        gate."""
        local_ids = self.hash_ids(context.token_ids, context.position_ids, segment_ids=context.segment_ids)[
            :, context.target_start : context.target_start + context.target_length
        ]
        # Keep hash metadata in int64; FSDP mixed-precision must not soft-cast these buffers.
        hash_offsets = cast(torch.Tensor, self.hash_offsets).to(device=local_ids.device, dtype=torch.long)
        global_ids = local_ids.to(torch.long) + hash_offsets
        # Async device-side range guard (an eager `.max()` here used to sync
        # once per micro-batch); surfaces at the next synchronization if
        # hashed ids ever exceed the table.
        torch._assert_async((global_ids < self.embedding.num_embeddings).all())
        memory = self.embedding(global_ids).flatten(start_dim=-2)
        key = F.linear(memory, _local_tensor(self.key_proj.weight))
        key = F.rms_norm(
            key,
            self.key_norm.normalized_shape,
            _local_tensor(self.key_norm.weight),
            self.key_norm.eps,
        )
        value = F.linear(memory, _local_tensor(self.value_proj.weight))
        query = F.rms_norm(
            hidden_states,
            self.query_norm.normalized_shape,
            _local_tensor(self.query_norm.weight),
            self.query_norm.eps,
        )
        gate_logits = (key * query).sum(dim=-1) / math.sqrt(self.hidden_size)
        if bool(self.spec.gate_signed_sqrt):
            gate_logits = gate_logits.abs().clamp_min(1.0e-6).sqrt() * gate_logits.sign()
        gate = torch.sigmoid(gate_logits).unsqueeze(-1)
        self.last_gate = gate.detach()
        return gate * value

    def _convolve(self, gated_value: torch.Tensor, context: _EngramContext) -> torch.Tensor:
        """Apply the causal convolution, exchanging history across the
        sequence-parallel mesh."""
        if context.sp_mesh is not None:
            # Every rank participates, including rank zero which needs no left halo.
            # Autograd's reduce-scatter returns cross-rank convolution gradients to their owners.
            full_values = gather_for_sequence_parallel(gated_value, dim=1, sp_mesh=context.sp_mesh)
            context_start = max(0, context.target_start - self.short_conv.receptive_tail)
            context_end = context.target_start + context.target_length
            conv_output = self.short_conv(
                full_values[:, context_start:context_end],
                context.position_ids[:, context_start:context_end],
                segment_ids=context.segment_ids[:, context_start:context_end],
            )
            offset = context.target_start - context_start
            return conv_output[:, offset : offset + context.target_length]

        return self.short_conv(
            gated_value,
            context.current_positions,
            segment_ids=context.segment_ids[:, context.target_start : context.target_start + context.target_length],
        )


__all__ = [
    "EngramMemory",
    "EngramModelConfig",
    "EngramTableLayout",
    "NGramConfig",
    "PositionAwareCausalDepthwiseConv1d",
    "_valid_position_shift",
    "_validate_position_ids",
    "build_compression_lookup",
    "build_hash_moduli",
    "build_hash_multipliers",
    "resolve_text_position_ids",
]


def prepare_engram_fsdp(
    engram: EngramMemory,
    fsdp_config: FSDPConfig,
    mp_policy: MixedPrecisionPolicy,
    *,
    shard_fn: Callable[..., None],
    checkpoint_preserve_rng_state: bool,
) -> nn.Module:
    """Wrap Engram after dtype conversion and before the outer model's FSDP."""
    from xtuner.v1.model.utils.checkpointing import apply_activation_checkpointing

    mesh = engram.ngram_fsdp_mesh
    if mesh is None:
        raise ValueError("Independent Engram FSDP requires an ngram_fsdp mesh.")
    module: nn.Module = engram
    if fsdp_config.recompute_ratio > 0:
        module = apply_activation_checkpointing(module, preserve_rng_state=checkpoint_preserve_rng_state)
    # Parameter identities are unchanged by checkpoint wrapping; shard_fn resolves their existing parent paths.
    shard_fn(
        module=module,
        mesh=mesh,
        mp_policy=mp_policy,
        reshard_after_forward=fsdp_config.reshard_after_forward,
        offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
    )
    return module


@torch.no_grad()
def reduce_engram_gradients(engram: EngramMemory, ngram_parallel_size: int) -> None:
    """Average owner-table sums and logical replicas without matching model
    parameter names.

    The owner-table gradient is already summed over the ngram group by the lookup
    all-to-all. This divides it by ``ngram_parallel_size`` on top of FSDP2's default
    ``ReduceOp.AVG`` over the ngram_fsdp dim, so the result is the world mean; the two
    factors are coupled and must change together if the FSDP reduction op changes.
    """
    table = engram.embedding.weight
    grads_by_group: dict[dist.ProcessGroup, list[torch.Tensor]] = {}
    for parameter in engram.parameters():
        grad = parameter.grad
        if grad is None:
            continue
        local = _local_tensor(grad)
        if parameter is table and ngram_parallel_size > 1:
            local.div_(ngram_parallel_size)
            continue
        if not isinstance(grad, DTensor):
            continue
        dims = tuple(
            name
            for name, placement in zip(grad.device_mesh.mesh_dim_names, grad.placements)
            if isinstance(placement, Replicate)
        )
        if not dims:
            continue
        mesh = grad.device_mesh[dims[0]] if len(dims) == 1 else grad.device_mesh[dims]._flatten()
        local.div_(mesh.size())
        grads_by_group.setdefault(mesh.get_group(), []).append(local)
    for group, grads in grads_by_group.items():
        with dist._coalescing_manager(group=group):
            for grad in grads:
                dist.all_reduce(grad, group=group)


def adjust_engram_load_spec(engram: nn.Module | None, load_specs: dict[str, LoadSpec]) -> None:
    """Describe logical HF table rows independently of runtime parallel
    padding."""
    embedding = getattr(engram, "embedding", None)
    if (
        embedding is None
        or getattr(embedding, "padded_num_embeddings", embedding.num_embeddings) == embedding.num_embeddings
    ):
        return
    name = "engram.embedding.weight"
    if name in load_specs:
        load_specs[name] = load_specs[name].model_copy(
            update={"origin_shape": (embedding.num_embeddings, embedding.embedding_dim)}
        )


@torch.no_grad()
def initialize_engram_if_absent(engram: EngramMemory, loaded_keys: set[str]) -> None:
    """Initialize backbone-only loads; reject partially loaded Engram state
    even in non-strict mode."""
    from xtuner.v1.utils.init_weight import default_init_weights
    from xtuner.v1.utils.misc import clean_param_name

    expected = {"engram." + clean_param_name(name) for name in engram.state_dict()}
    loaded = expected & loaded_keys
    if loaded:
        if loaded != expected:
            raise RuntimeError(f"Incomplete Engram checkpoint: {sorted(expected - loaded)}")
        return
    default_init_weights(engram)
    engram.short_conv.reset_parameters()
    engram.reset_hash_buffers()
