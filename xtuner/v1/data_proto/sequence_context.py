# Copyright (c) OpenMMLab. All rights reserved.
from typing import cast

import torch
from torch.distributed._functional_collectives import all_gather_tensor_autograd
from torch.distributed.device_mesh import DeviceMesh
from typing_extensions import Self

from .utils import gather_for_sequence_parallel, pad_to_multiple_of, split_for_sequence_parallel


class DSATopKCacheState:
    """Mutable DSA cross-layer top-k cache, scoped to one microbatch.

    For example, if source layer 2 provides top-k indices to layers 2, 3, and 4,
    its original forward stores ``indices[2]``. After layer 4's no-grad
    checkpoint forward, ``checkpoint_active`` becomes true and top-k offload may
    replace that entry with ``offloaded[2]``. Backward then replays layers 4, 3,
    and 2; layer 2 removes the cache and adds 2 to ``released_sources``. If one
    physical MTP source is reused at two logical depths, both MTP counters start
    at 2 so the cache is transferred and released only after the second use in
    each phase.
    """

    indices: dict[int, torch.Tensor]  # GPU-resident top-k, keyed by source layer.
    offloaded: dict[int, str]  # OffloadManager key for each CPU-resident source.
    released_sources: set[int]  # Sources whose backward replay lifetime has ended.
    checkpoint_active: bool  # Whether checkpoint forward retained this cache for replay.
    offload_slot: int  # Stable offload slot among concurrently active microbatches.
    mtp_forward_uses_remaining: dict[int, int]  # Original-forward MTP uses left per shared source.
    mtp_replays_remaining: dict[int, int]  # Backward MTP replays left per shared source.

    def __init__(
        self,
        *,
        indices: dict[int, torch.Tensor] | None = None,
        offloaded: dict[int, str] | None = None,
        released_sources: set[int] | None = None,
        checkpoint_active: bool = False,
        offload_slot: int = 0,
        mtp_forward_uses_remaining: dict[int, int] | None = None,
        mtp_replays_remaining: dict[int, int] | None = None,
    ) -> None:
        # topk_indices format: {source_layer_idx: [seq_len, kv_group, topk]}.
        # Invalid/padded sparse slots are represented by -1.
        self.indices = {} if indices is None else indices
        self.offloaded = {} if offloaded is None else offloaded
        self.released_sources = set() if released_sources is None else released_sources
        self.checkpoint_active = checkpoint_active
        self.offload_slot = offload_slot
        self.mtp_forward_uses_remaining = {} if mtp_forward_uses_remaining is None else mtp_forward_uses_remaining
        self.mtp_replays_remaining = {} if mtp_replays_remaining is None else mtp_replays_remaining


# Avoid using dataclass decorator here to get rid of extra ops called in pytorch 2.8 and above
# The extra ops is introduced by function _apply_to_tensors in
# https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/fsdp/_fully_shard/_fsdp_state.py
# Due to dataclasses.replace is called in _apply_to_tensors that triggering SequenceContext.__init__
class SequenceContext:
    """Keyword arguments for Flash Attention with Compile.

    Attributes:
        cu_seq_lens_q (`torch.LongTensor`, *optional*)
            Gets cumulative sequence length for query state.
        cu_seq_lens_k (`torch.LongTensor`, *optional*)
            Gets cumulative sequence length for key state.
        cu_seq_lens_q_cpu (`torch.IntTensor | None`):
            CPU source of query offsets, kept for packed KDA chunk tables.
        max_length_q (`torch.Tensor | int`, *optional*):
            Maximum sequence length for query state.
        max_length_k (`torch.Tensor | int`, *optional*):
            Maximum sequence length for key state.
    """

    TEXT_MODALITY_ID = 0

    input_ids: torch.LongTensor | None  # shape (1, seq_len)
    cu_seq_lens_q: torch.IntTensor
    cu_seq_lens_k: torch.IntTensor
    cu_seq_lens_q_cpu: torch.IntTensor | None
    max_length_q: torch.Tensor
    max_length_k: torch.Tensor
    num_padding: int
    sequence_parallel_mesh: DeviceMesh | None
    block_table: torch.Tensor | None
    device: str | torch.device  # TODO: 这个地方有点乱，到处是 device
    position_ids: torch.LongTensor | None
    seq_idx: torch.IntTensor | None

    # Qwen3VL
    image_grid_thw: torch.Tensor | None
    deepstack_visual_embeds: list[torch.Tensor] | None
    visual_pos_masks: torch.Tensor | None
    # mllm model
    pixel_values: torch.FloatTensor | None
    inputs_embeds: torch.FloatTensor | None
    num_img_tokens: list[list[int]] | None

    # Glm53VL
    pixel_values_videos: torch.FloatTensor | None
    video_grid_thw: torch.Tensor | None
    mm_token_type_ids: torch.Tensor | None  # 0=text, 1=image, 2=video; same layout as input_ids

    # moe routed_experts
    rollout_routed_experts: torch.Tensor | None
    offload_rollout_routed_experts: bool
    dsa_topk_cache: DSATopKCacheState
    _rollout_routed_experts_sp_meta: tuple[int, int] | None

    # Private backing attributes for SP shard reconstruction
    _raw_input_ids: torch.LongTensor | None
    _raw_inputs_embeds: torch.FloatTensor | None
    _shard_start: int
    _shard_size: int
    # Pad-mask snapshot taken by release_rolled_future_inputs (checkpoint replay safety)
    _frozen_mask: torch.BoolTensor | None

    def __init__(
        self,
        input_ids: torch.LongTensor | None,  # shape (1, seq_len)
        cu_seq_lens_q: torch.IntTensor,
        cu_seq_lens_k: torch.IntTensor,
        max_length_q: torch.Tensor | int,
        max_length_k: torch.Tensor | int,
        num_padding: int = 0,
        sequence_parallel_mesh: DeviceMesh | None = None,
        block_table: torch.Tensor | None = None,
        device: str | torch.device = "cpu",  # TODO: 这个地方有点乱，到处是 device
        position_ids: torch.LongTensor | None = None,
        # Qwen3VL
        image_grid_thw: torch.Tensor | None = None,
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
        visual_pos_masks: torch.Tensor | None = None,
        # mllm model
        pixel_values: torch.FloatTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        num_img_tokens: list[list[int]] | None = None,
        # Glm53VL
        pixel_values_videos: torch.FloatTensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        rollout_routed_experts: torch.Tensor | None = None,
        offload_rollout_routed_experts: bool = False,
        dsa_topk_cache: DSATopKCacheState | None = None,
        rollout_routed_experts_sp_meta: tuple[int, int] | None = None,
        # SP shard metadata: private, accessed via properties below
        raw_input_ids: torch.LongTensor | None = None,
        raw_inputs_embeds: torch.FloatTensor | None = None,
        shard_start: int = 0,
        shard_size: int = 0,
        cu_seq_lens_q_cpu: torch.IntTensor | None = None,
    ):
        # Only to distinguish parameters accepted by the constructor from attributes. For example, for `max_length_q`,
        # the argument can be an int, but as an attribute it can only be a tensor
        self.input_ids = input_ids
        self.cu_seq_lens_q = cu_seq_lens_q
        self.cu_seq_lens_q_list = cu_seq_lens_q.tolist() if isinstance(cu_seq_lens_q, torch.Tensor) else cu_seq_lens_q
        self.cu_seq_lens_k = cu_seq_lens_k
        self.cu_seq_lens_k_list = cu_seq_lens_k.tolist() if isinstance(cu_seq_lens_k, torch.Tensor) else cu_seq_lens_k
        # Data collators build packed offsets on CPU; retain that source when the
        # GPU copy is made so KDA need not synchronize to read document lengths.
        self.cu_seq_lens_q_cpu = cu_seq_lens_q if cu_seq_lens_q.device.type == "cpu" else cu_seq_lens_q_cpu
        # force max_length_q and max_length_k be cpu tensors to avoid cuda synchronization
        # max_length_q and max_length_k should be unpacked to int in attention implementation
        if isinstance(max_length_q, int):
            self.max_length_q = torch.tensor(max_length_q, device="cpu")
        else:
            self.max_length_q = max_length_q
        if isinstance(max_length_k, int):
            self.max_length_k = torch.tensor(max_length_k, device="cpu")
        else:
            self.max_length_k = max_length_k
        self.num_padding = num_padding
        self.sequence_parallel_mesh = sequence_parallel_mesh
        self.block_table = block_table
        self.device = device
        self.position_ids = position_ids
        self.image_grid_thw = image_grid_thw
        self.deepstack_visual_embeds = deepstack_visual_embeds
        self.visual_pos_masks = visual_pos_masks
        self.pixel_values = pixel_values
        self.inputs_embeds = inputs_embeds
        self.num_img_tokens = num_img_tokens
        self.pixel_values_videos = pixel_values_videos
        self.video_grid_thw = video_grid_thw
        self.mm_token_type_ids = mm_token_type_ids
        self.rollout_routed_experts = rollout_routed_experts
        self.offload_rollout_routed_experts = offload_rollout_routed_experts
        self.dsa_topk_cache = DSATopKCacheState() if dsa_topk_cache is None else dsa_topk_cache
        assert rollout_routed_experts_sp_meta is None or rollout_routed_experts is not None
        self._rollout_routed_experts_sp_meta = rollout_routed_experts_sp_meta
        self._raw_input_ids = raw_input_ids
        self._raw_inputs_embeds = raw_inputs_embeds
        self._shard_start = shard_start
        self._shard_size = shard_size
        self._frozen_mask = None
        self.seq_idx = None
        # Per-(device, dtype) cached device copies of the (CPU-resident) cu maps. On NPU the
        # cu tensors deliberately stay on CPU (see ``to``), and every consumer needs a device
        # copy; a per-call ``.to(device)`` is a host-blocking pageable H2D parked behind the
        # whole queued stream, so the copy is built once per context and reused read-only.
        # Values are (pinned staging, device copy) pairs -- the staging outlives the async H2D.
        self._cu_seq_lens_q_device: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self._cu_seq_lens_k_device: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

        # `DeviceMesh.get_local_rank` is not compatible with `torch.compile`, we calculate `_sp_rank` in
        # `SequenceContext`
        if sequence_parallel_mesh is not None:
            self._sp_rank = sequence_parallel_mesh.get_local_rank()
        else:
            self._sp_rank = 0

        seq_lens_k = self.cu_seq_lens_k[1:] - self.cu_seq_lens_k[:-1]
        seq_lens_q = self.cu_seq_lens_q[1:] - self.cu_seq_lens_q[:-1]

        if position_ids is None:
            _position_ids = [torch.arange(k - q, k) for q, k in zip(seq_lens_q, seq_lens_k)]
            position_ids = torch.cat(_position_ids).unsqueeze(0).to(self.device)  # type: ignore[assignment]

            if self.sequence_parallel_mesh is not None:
                position_ids = split_for_sequence_parallel(position_ids, dim=1, sp_mesh=self.sequence_parallel_mesh)  # type: ignore

        self.position_ids = position_ids

    def cu_seq_lens_q_on(self, device: str | torch.device) -> torch.Tensor:
        """Device copy of ``cu_seq_lens_q``, cached per (device, dtype).

        On NPU the cu maps stay CPU-resident (see :meth:`to`); consumers need a device copy
        every call, and a per-call ``.to(device)`` is a host-blocking pageable H2D parked
        behind the whole queued stream. The copy is built once per context through a pinned
        staging buffer (non-blocking for the host) and shared read-only afterwards; callers
        must treat the returned tensor as immutable. The cache is dropped whenever ``to``
        reassigns the CPU tensor.

        Stream contract: the one-shot H2D is enqueued on the *current* stream at first
        call, so the copy is only guaranteed ordered for consumers running on that same
        stream (today's call sites are all on the main stream). A consumer on a side
        stream must synchronize before reading it.

        Args:
            device (str | torch.device): Target device of the returned copy. Callers on
                multi-device hosts must pass a fully-specified device (with index); the
                cache key keeps the device as given.

        Returns:
            torch.Tensor: ``cu_seq_lens_q`` on ``device``, same dtype as the CPU tensor.
        """
        return self._cu_seq_lens_device(self.cu_seq_lens_q, self._cu_seq_lens_q_device, device)

    def cu_seq_lens_k_on(self, device: str | torch.device) -> torch.Tensor:
        """Device copy of ``cu_seq_lens_k``, cached per (device, dtype).

        See :meth:`cu_seq_lens_q_on` for the caching contract.

        Args:
            device (str | torch.device): Target device of the returned copy.

        Returns:
            torch.Tensor: ``cu_seq_lens_k`` on ``device``, same dtype as the CPU tensor.
        """
        return self._cu_seq_lens_device(self.cu_seq_lens_k, self._cu_seq_lens_k_device, device)

    def _cu_seq_lens_device(
        self,
        cu: torch.Tensor,
        cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]],
        device: str | torch.device,
    ) -> torch.Tensor:
        dev = torch.device(device)
        if cu.device == dev:
            return cu
        key = (dev, cu.dtype)
        hit = cache.get(key)
        if hit is not None:
            return hit[1]
        staging = torch.empty(cu.shape, dtype=cu.dtype, device="cpu", pin_memory=True)
        staging.copy_(cu)
        copy = torch.empty(cu.shape, dtype=cu.dtype, device=dev)
        copy.copy_(staging, non_blocking=True)
        # The pinned staging must outlive the in-flight H2D; cache it next to the copy.
        cache[key] = (staging, copy)
        return copy

    @property
    def sp_rank(self):
        return self._sp_rank

    @property
    def shard_start(self) -> int:
        """Global position of this rank's first local token.

        ``split()`` keeps ``cu_seq_lens_q`` in **global** coordinates and records the local
        shard's offset here, so anything mapping local positions onto document boundaries must
        add it -- see :meth:`packed_causal_query_ranges`. ``0`` without sequence parallelism.
        """
        return self._shard_start

    def packed_causal_query_ranges(
        self,
        query_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return global ``[start, end)`` KV ranges for local packed
        queries."""
        cu_seq_lens = self.cu_seq_lens_q_on(device)
        query_positions = torch.arange(query_len, device=device) + self._shard_start
        sequence_indices = torch.searchsorted(cu_seq_lens, query_positions, right=True) - 1

        # Keep range construction tensorized because DSA indexers may run under
        # torch.compile and cannot read CUDA sequence boundaries as Python scalars.
        starts = cu_seq_lens[sequence_indices]
        ends = query_positions + 1
        return starts.to(torch.int32), ends.to(torch.int32)

    @classmethod
    def from_input_ids(
        cls,
        input_ids: tuple[torch.LongTensor, ...],
        block_table: torch.Tensor | None = None,
        sp_mesh: DeviceMesh | None = None,
        device: str = "cuda",
    ) -> Self:
        assert isinstance(input_ids, (list, tuple))
        for ids in input_ids:
            assert ids.shape[0] == 1, "input_ids must have batch size of 1"
        num_tokens = [x.numel() for x in input_ids]

        cu_seq_lens_cpu = cast(torch.IntTensor, torch.cumsum(torch.LongTensor([0] + num_tokens), dim=0).int())
        cu_seq_lens = cast(torch.IntTensor, cu_seq_lens_cpu.to(device))
        return cls(
            input_ids=cast(torch.LongTensor, torch.cat(input_ids, dim=1).to(device)),
            cu_seq_lens_k=cu_seq_lens,
            cu_seq_lens_q=cu_seq_lens,
            max_length_q=max(num_tokens),
            max_length_k=max(num_tokens),
            block_table=block_table,
            sequence_parallel_mesh=sp_mesh,
            device=device,
            cu_seq_lens_q_cpu=cu_seq_lens_cpu,
        )

    def split(self, sequence_parallel_mesh: DeviceMesh | None = None) -> Self:
        if sequence_parallel_mesh is None:
            sequence_parallel_mesh = self.sequence_parallel_mesh
        self.sequence_parallel_mesh = sequence_parallel_mesh

        if sequence_parallel_mesh is None:
            assert self._rollout_routed_experts_sp_meta is None, (
                "Pre-sharded rollout_routed_experts requires a matching sequence_parallel_mesh in split()"
            )
            return self

        multiple_of = sequence_parallel_mesh.size()
        if self.input_ids is not None:
            pad_input_ids = pad_to_multiple_of(self.input_ids, 0, multiple_of, 1)
            sp_input_ids = cast(
                torch.LongTensor, split_for_sequence_parallel(pad_input_ids, dim=1, sp_mesh=sequence_parallel_mesh)
            )
            new_padding = pad_input_ids.numel() - self.input_ids.numel()
            if new_padding > 0:
                if self.num_padding > 0:
                    new_cu_seq_lens = self.cu_seq_lens_q.clone()
                    new_cu_seq_lens[-1] += new_padding
                else:
                    # Stay on the original cu's device: the collator keeps cu on
                    # host, and downstream consumers (mtp roll, cu_list) assume
                    # host residency -- device=self.device would silently flip it.
                    new_cu_seq_lens = torch.ones(
                        self.cu_seq_lens_q.numel() + 1, dtype=torch.int32, device=self.cu_seq_lens_q.device
                    )
                    new_cu_seq_lens[: self.cu_seq_lens_q.numel()] = self.cu_seq_lens_q.clone()
                    new_cu_seq_lens[-1] = self.cu_seq_lens_q[-1] + new_padding
            else:
                new_cu_seq_lens = self.cu_seq_lens_q.clone()
            new_cu_seq_lens = cast(torch.IntTensor, new_cu_seq_lens)
            new_cu_seq_lens_cpu = self.cu_seq_lens_q_cpu
            if new_cu_seq_lens_cpu is not None and new_padding > 0:
                if self.num_padding > 0:
                    new_cu_seq_lens_cpu = cast(torch.IntTensor, new_cu_seq_lens_cpu.clone())
                    new_cu_seq_lens_cpu[-1] += new_padding
                else:
                    new_cu_seq_lens_cpu = cast(
                        torch.IntTensor, torch.cat((new_cu_seq_lens_cpu, new_cu_seq_lens_cpu[-1:] + new_padding))
                    )
            lengths = (
                new_cu_seq_lens_cpu[1:] - new_cu_seq_lens_cpu[:-1]
                if new_cu_seq_lens_cpu is not None
                else self.seq_lens_q
            )
            new_max_length = cast(int, max(lengths.max().item(), new_padding))
            num_non_padding = self.input_ids.shape[1] - self.num_padding
            start = sp_input_ids.shape[1] * sequence_parallel_mesh.get_local_rank()
            end = start + sp_input_ids.shape[1]
            sp_num_padding = max(0, min(sp_input_ids.shape[1], end - num_non_padding))
            shard_size = sp_input_ids.shape[1]

            if self.position_ids is not None:
                pad_position_ids = pad_to_multiple_of(self.position_ids, 0, multiple_of, -1)
                position_ids = cast(
                    torch.LongTensor,
                    split_for_sequence_parallel(pad_position_ids, dim=-1, sp_mesh=sequence_parallel_mesh),
                )
                self.position_ids = position_ids

            if self.mm_token_type_ids is not None:
                # Must use the same pad/split as input_ids (§8.3): modality can't be re-derived
                # from a local shard's begin/end tokens alone.
                pad_mm_token_type_ids = pad_to_multiple_of(self.mm_token_type_ids, 0, multiple_of, -1)
                self.mm_token_type_ids = cast(
                    torch.Tensor,
                    split_for_sequence_parallel(pad_mm_token_type_ids, dim=-1, sp_mesh=sequence_parallel_mesh),
                )

            sp_rollout_routed_experts = self.rollout_routed_experts
            sp_routed_meta: tuple[int, int] | None = None
            if sp_rollout_routed_experts is not None:
                assert isinstance(sp_rollout_routed_experts, torch.Tensor), (
                    f"rollout_routed_experts must be a tensor, but got {type(sp_rollout_routed_experts)}"
                )
                expected_meta = (multiple_of, sequence_parallel_mesh.get_local_rank())
                if self._rollout_routed_experts_sp_meta is not None:
                    assert self._rollout_routed_experts_sp_meta == expected_meta, (
                        f"Pre-sharded rollout_routed_experts SP meta {self._rollout_routed_experts_sp_meta} "
                        f"!= expected {expected_meta}"
                    )
                    assert sp_rollout_routed_experts.size(0) == shard_size, (
                        f"Pre-sharded rollout_routed_experts.size(0) {sp_rollout_routed_experts.size(0)} "
                        f"!= SP shard_size {shard_size}"
                    )
                    sp_routed_meta = expected_meta
                else:
                    pad_rollout_routed_experts = pad_to_multiple_of(sp_rollout_routed_experts, 0, multiple_of, 0)
                    sp_rollout_routed_experts = split_for_sequence_parallel(
                        pad_rollout_routed_experts, dim=0, sp_mesh=sequence_parallel_mesh
                    )
                    sp_routed_meta = expected_meta if multiple_of > 1 else None
            else:
                assert self._rollout_routed_experts_sp_meta is None, (
                    "Pre-sharded rollout_routed_experts metadata set without rollout_routed_experts"
                )

            sp_seq_ctx = self.__class__(
                input_ids=sp_input_ids,
                cu_seq_lens_q=new_cu_seq_lens,
                cu_seq_lens_k=new_cu_seq_lens,
                cu_seq_lens_q_cpu=new_cu_seq_lens_cpu,
                max_length_q=new_max_length,
                max_length_k=new_max_length,
                num_padding=sp_num_padding,
                position_ids=self.position_ids,
                block_table=self.block_table,
                device=sp_input_ids.device,
                sequence_parallel_mesh=sequence_parallel_mesh,
                # TODO: 没有 copy 方法比较难受,容易漏掉变量
                pixel_values=self.pixel_values,
                image_grid_thw=self.image_grid_thw,
                inputs_embeds=self.inputs_embeds,
                num_img_tokens=self.num_img_tokens,
                pixel_values_videos=self.pixel_values_videos,
                video_grid_thw=self.video_grid_thw,
                mm_token_type_ids=self.mm_token_type_ids,
                rollout_routed_experts=sp_rollout_routed_experts,
                offload_rollout_routed_experts=self.offload_rollout_routed_experts,
                rollout_routed_experts_sp_meta=sp_routed_meta,
                raw_input_ids=cast(torch.LongTensor, pad_input_ids),
                shard_start=start,
                shard_size=shard_size,
            )
            return sp_seq_ctx
        else:
            assert self._rollout_routed_experts_sp_meta is None, (
                "Pre-sharded rollout_routed_experts requires input_ids in split()"
            )
            return self

    @classmethod
    def cat(cls, sequence_context_list: list["SequenceContext"]) -> "SequenceContext":
        packed_input_ids: list[torch.Tensor] = []
        cu_seq_lens_q: list[torch.IntTensor] = []
        cu_seq_lens_k: list[torch.IntTensor] = []
        max_length_q = 0
        max_length_k = 0
        num_padding = 0
        device = []
        inputs_embeds = []

        pixel_values: list | torch.Tensor | None
        pixel_values = []

        image_grid_thw = []
        num_img_tokens = []
        position_ids = []
        rollout_routed_experts = []
        offload_rollout_routed_experts = False

        pixel_values_videos: list | torch.Tensor | None
        pixel_values_videos = []
        video_grid_thw = []
        mm_token_type_ids = []
        # 提前找到首个非空模态标记张量：pack 开头也可能是纯文本或 padding。
        # 后续补零沿用它的 dtype/device；若整个 pack 都没有模态标记，则保持原行为。
        mm_reference = next(
            (ctx.mm_token_type_ids for ctx in sequence_context_list if ctx.mm_token_type_ids is not None), None
        )

        for seq_ctx in sequence_context_list:
            assert seq_ctx.sequence_parallel_mesh is None
            assert seq_ctx._rollout_routed_experts_sp_meta is None
            if seq_ctx.input_ids is not None:
                packed_input_ids.append(seq_ctx.input_ids)
            cu_seq_lens_q.append(
                seq_ctx.cu_seq_lens_q  # type: ignore
                if len(cu_seq_lens_q) == 0
                else (seq_ctx.cu_seq_lens_q + cu_seq_lens_q[-1][-1])[1:]
            )
            cu_seq_lens_k.append(
                seq_ctx.cu_seq_lens_k  # type: ignore
                if len(cu_seq_lens_k) == 0
                else (seq_ctx.cu_seq_lens_k + cu_seq_lens_k[-1][-1])[1:]
            )
            max_length_q = max(max_length_q, seq_ctx.max_length_q)  # type: ignore[call-overload,assignment]
            max_length_k = max(max_length_k, seq_ctx.max_length_k)  # type: ignore[call-overload,assignment]
            num_padding += seq_ctx.num_padding
            device.append(torch.device(seq_ctx.device))
            if seq_ctx.inputs_embeds is not None:
                inputs_embeds.append(seq_ctx.inputs_embeds)
            if seq_ctx.pixel_values is not None:
                pixel_values.append(seq_ctx.pixel_values)
            if seq_ctx.image_grid_thw is not None:
                image_grid_thw.append(seq_ctx.image_grid_thw)
            if seq_ctx.num_img_tokens is not None:
                num_img_tokens.extend(seq_ctx.num_img_tokens)
            if seq_ctx.pixel_values_videos is not None:
                pixel_values_videos.append(seq_ctx.pixel_values_videos)
            if seq_ctx.video_grid_thw is not None:
                video_grid_thw.append(seq_ctx.video_grid_thw)
            if mm_reference is not None:
                mm_token_type_ids.append(cls._pack_mm_token_type_ids(seq_ctx, mm_reference))
            if seq_ctx.rollout_routed_experts is not None:
                rollout_routed_experts.append(seq_ctx.rollout_routed_experts)
            offload_rollout_routed_experts = offload_rollout_routed_experts or seq_ctx.offload_rollout_routed_experts
            position_ids.append(seq_ctx.position_ids)
        assert len(set(device)) == 1, f"All sequence contexts must be on the same device. Got {set(device)}"

        if pixel_values:
            if isinstance(pixel_values[0], torch.Tensor):
                pixel_values = torch.cat(pixel_values, dim=0)
        else:
            pixel_values = None

        if pixel_values_videos:
            if isinstance(pixel_values_videos[0], torch.Tensor):
                pixel_values_videos = torch.cat(pixel_values_videos, dim=0)
        else:
            pixel_values_videos = None

        return cls(
            input_ids=torch.cat(packed_input_ids, dim=1) if len(packed_input_ids) > 0 else None,  # type: ignore
            cu_seq_lens_q=torch.cat(cu_seq_lens_q, dim=0),  # type: ignore
            cu_seq_lens_k=torch.cat(cu_seq_lens_k, dim=0),  # type: ignore
            max_length_q=max_length_q,
            max_length_k=max_length_k,
            num_padding=num_padding,
            device=device[0],
            inputs_embeds=torch.cat(inputs_embeds, dim=1) if inputs_embeds else None,  # type: ignore
            pixel_values=pixel_values,  # type: ignore
            image_grid_thw=torch.cat(image_grid_thw, dim=0) if image_grid_thw else None,  # type: ignore
            num_img_tokens=num_img_tokens if num_img_tokens else None,
            pixel_values_videos=pixel_values_videos,  # type: ignore
            video_grid_thw=torch.cat(video_grid_thw, dim=0) if video_grid_thw else None,  # type: ignore
            mm_token_type_ids=torch.cat(mm_token_type_ids, dim=-1) if mm_token_type_ids else None,  # type: ignore
            position_ids=torch.cat(position_ids, dim=-1) if position_ids else None,  # type: ignore
            rollout_routed_experts=rollout_routed_experts if len(rollout_routed_experts) > 0 else None,  # type: ignore
            offload_rollout_routed_experts=offload_rollout_routed_experts,
        )

    @property
    def mask(self) -> torch.BoolTensor:
        mask: torch.BoolTensor
        # Snapshot taken by release_rolled_future_inputs: once the rolled inputs are
        # stripped the derivation below would assert, yet checkpoint replay re-runs the
        # layer forward, whose env-gated SKIP_PAD_TOKENS branch reads this property.
        if self._frozen_mask is not None:
            return self._frozen_mask
        if self.input_ids is not None:
            mask = cast(torch.BoolTensor, torch.ones_like(self.input_ids, dtype=torch.bool))
        else:
            assert self.inputs_embeds is not None, "input_ids or inputs_embeds must be provided"
            # NOTE:
            # In some distributed / optimization settings, inputs_embeds can be a tensor
            # whose .storage() has size 0 (fake / sharded view), which breaks operations
            # like torch.ones_like that rely on the underlying storage layout.
            # Here we only care about the (batch, seq_len) shape, so construct the mask
            # directly from the logical shape instead of using ones_like on the tensor.
            seq_shape = self.inputs_embeds.shape[:-1]
            mask = cast(
                torch.BoolTensor,
                torch.ones(seq_shape, dtype=torch.bool, device=self.inputs_embeds.device),
            )
        if self.num_padding > 0:
            mask[..., -self.num_padding :] = False
        return mask

    @property
    def seq_lens_q(self) -> torch.LongTensor:
        return self.cu_seq_lens_q[1:] - self.cu_seq_lens_q[:-1]  # type: ignore

    @property
    def seq_lens_k(self) -> torch.LongTensor:
        return self.cu_seq_lens_k[1:] - self.cu_seq_lens_k[:-1]  # type: ignore

    @property
    def raw_input_ids(self) -> torch.LongTensor | None:
        """Full (un-split) input_ids across all SP ranks.

        In non-SP mode, returns ``input_ids`` directly. In SP mode, returns the
        pre-stored full tensor if available; otherwise triggers an allgather and
        caches the result for subsequent calls.

        Returns:
            torch.LongTensor | None: The full input_ids tensor, or ``None`` if
                ``input_ids`` is ``None``.
        """
        if self._raw_input_ids is not None:
            return self._raw_input_ids
        if self.sequence_parallel_mesh is None or self.sequence_parallel_mesh.size() == 1:
            return self.input_ids
        assert self.input_ids is not None
        gathered = gather_for_sequence_parallel(
            self.input_ids, dim=1, sp_group=self.sequence_parallel_mesh.get_group()
        )
        self._raw_input_ids = cast(torch.LongTensor, gathered)
        return self._raw_input_ids

    @property
    def raw_inputs_embeds(self) -> torch.FloatTensor | None:
        """Full (un-split) inputs_embeds across all SP ranks.

        In non-SP mode, returns ``inputs_embeds`` directly. In SP mode, triggers
        a single allgather on first access and caches the result for subsequent
        calls, so the communication cost is paid at most once.

        Returns:
            torch.FloatTensor | None: The full inputs_embeds tensor, or ``None`` if
                ``inputs_embeds`` is ``None``.
        """
        if self._raw_inputs_embeds is not None:
            return self._raw_inputs_embeds
        if self.inputs_embeds is None:
            return None
        if self.sequence_parallel_mesh is None or self.sequence_parallel_mesh.size() == 1:
            return self.inputs_embeds
        # MTP rolls these embeddings to construct its future-token input. Unlike
        # integer input_ids, this gather must reduce-scatter gradients back to
        # their owners, including gradients crossing an SP shard boundary.
        gathered = all_gather_tensor_autograd(
            self.inputs_embeds.contiguous(), gather_dim=1, group=self.sequence_parallel_mesh
        )
        self._raw_inputs_embeds = cast(torch.FloatTensor, gathered)
        return self._raw_inputs_embeds

    def release_raw_caches(self) -> None:
        """Drop the lazily gathered full-sequence caches to free device memory.

        The full-pack gathers cached by ``raw_input_ids`` / ``raw_inputs_embeds`` are only
        consumed while MTP builds its future-token inputs. The MTP forward passes a clone of
        this context (see ``SequenceContext.copy``) into the MTP block, and reentrant activation
        checkpointing captures that clone as a non-tensor checkpoint input, which keeps it — and
        the full-pack tensor cached on it — alive until the step's autograd graph is freed. The
        MoE model calls this method once the MTP block has materialized every depth's future
        inputs, releasing the cached gathers without affecting checkpoint replay. The caches are
        re-derived on demand if the properties are accessed again.
        """
        self._raw_inputs_embeds = None
        self._raw_input_ids = None

    def release_rolled_future_inputs(self) -> None:
        """Drop the rolled future-token inputs held by a rolled context.

        ``roll_sequence_context`` returns a context whose ``input_ids`` / ``inputs_embeds``
        are views of the rolled full-sequence tensors cached in ``_raw_input_ids`` /
        ``_raw_inputs_embeds``. The MTP roll path passes that rolled context into the
        checkpointed MTP layer as a non-tensor input, so — exactly like the gathered caches
        released by :meth:`release_raw_caches` — the rolled full-sequence tensors, one set
        per MTP depth and micro-batch, stay pinned by the checkpoint saved state until the
        step's autograd graph is freed (the embedding case is a 0.5-1 GiB full-sequence
        tensor per depth, the token-ID-only case an int64 full-sequence tensor of about a
        few MiB). The MTP block calls this method once every depth's future embeddings are
        materialized and the deeper depths have consumed the roll source, releasing them
        without affecting checkpoint replay: the layer receives the shifted embeddings as
        an explicit tensor input and reads only depth-invariant metadata from the context.

        The one exception is the env-gated ``SKIP_PAD_TOKENS`` branch of the MoE decoder
        layer, which reads :attr:`mask` — a property derived from the inputs dropped here —
        during checkpoint replay (backward re-runs the layer forward). The pad-mask snapshot
        therefore gets frozen into ``_frozen_mask`` before the inputs are stripped, and
        :attr:`mask` serves that snapshot afterwards.
        """
        if self._frozen_mask is None and (self.input_ids is not None or self.inputs_embeds is not None):
            self._frozen_mask = self.mask
        self.release_raw_caches()
        self.inputs_embeds = None
        self.input_ids = None

    @property
    def raw_position_ids(self) -> torch.LongTensor | None:
        """Full (un-split) position_ids across all SP ranks.

        Returns:
            torch.LongTensor | None: The full position_ids tensor.
        """
        raise NotImplementedError("raw_position_ids is not yet implemented")

    @property
    def raw_rollout_routed_experts(self) -> torch.Tensor | None:
        """Full (un-split) rollout_routed_experts across all SP ranks.

        Returns:
            torch.Tensor | None: The full rollout_routed_experts tensor.
        """
        raise NotImplementedError("raw_rollout_routed_experts is not yet implemented")

    # TODO: 暂时没有用到，可能要删掉
    def chunk(self, num_chunks: int) -> list[Self]:
        n = self.seq_lens_q.numel()
        assert n // num_chunks
        n_per_chunk = n // num_chunks

        q_lens_chunks = torch.chunk(self.seq_lens_q, chunks=num_chunks, dim=0)
        k_lens_chunks = torch.chunk(self.seq_lens_k, chunks=num_chunks, dim=0)

        lens_per_chunk = [chunk.sum() for chunk in q_lens_chunks]
        input_ids_chunks = torch.split(self.input_ids, lens_per_chunk, dim=1)  # type: ignore

        attn_meta_list: list[Self] = []
        for i in range(num_chunks):
            if self.block_table:
                block_table = self.block_table[i * n_per_chunk : (i + 1) * n_per_chunk]
            else:
                block_table = None
            # fmt: off
            _meta = self.__class__(
                input_ids=input_ids_chunks[i],  # type: ignore
                cu_seq_lens_q=self.cu_seq_lens_q[i * n_per_chunk : (i + 1) * n_per_chunk + 1] - self.cu_seq_lens_q[i * n_per_chunk],  # type: ignore
                cu_seq_lens_k=self.cu_seq_lens_k[i * n_per_chunk : (i + 1) * n_per_chunk + 1] - self.cu_seq_lens_k[i * n_per_chunk],  # type: ignore
                max_length_q=q_lens_chunks[i].max(), # type: ignore
                max_length_k=k_lens_chunks[i].max(), # type: ignore
                block_table=block_table,
                device=self.device,
                sequence_parallel_mesh=self.sequence_parallel_mesh,
            )
            # fmt: on
            attn_meta_list.append(_meta)
        return attn_meta_list

    def set_sp_mesh(self, sp_mesh: DeviceMesh) -> Self:
        """Set the sequence parallel mesh."""
        self.sequence_parallel_mesh = sp_mesh
        self._sp_rank = sp_mesh.get_local_rank()
        return self

    def set_rollout_routed_experts(
        self,
        routed_experts: torch.Tensor | None,
        *,
        sp_meta: tuple[int, int] | None = None,
    ) -> None:
        """Update rollout_routed_experts and its SP shard metadata together."""
        assert sp_meta is None or routed_experts is not None
        self.rollout_routed_experts = routed_experts
        self._rollout_routed_experts_sp_meta = sp_meta

    def copy(self, **overrides) -> Self:
        """Create a shallow copy of the SequenceContext with optional attribute
        overrides.

        Args:
            **overrides: Keyword arguments to override specific attributes in the copy.

        Returns:
            Self: A new SequenceContext instance with copied attributes.
        """
        return self.__class__(
            input_ids=overrides.get("input_ids", self.input_ids),
            cu_seq_lens_q=overrides.get("cu_seq_lens_q", self.cu_seq_lens_q),
            cu_seq_lens_k=overrides.get("cu_seq_lens_k", self.cu_seq_lens_k),
            cu_seq_lens_q_cpu=overrides.get(
                "cu_seq_lens_q_cpu", self.cu_seq_lens_q_cpu if "cu_seq_lens_q" not in overrides else None
            ),
            max_length_q=overrides.get("max_length_q", self.max_length_q),
            max_length_k=overrides.get("max_length_k", self.max_length_k),
            num_padding=overrides.get("num_padding", self.num_padding),
            sequence_parallel_mesh=overrides.get("sequence_parallel_mesh", self.sequence_parallel_mesh),
            block_table=overrides.get("block_table", self.block_table),
            device=overrides.get("device", self.device),
            position_ids=overrides.get("position_ids", self.position_ids),
            image_grid_thw=overrides.get("image_grid_thw", self.image_grid_thw),
            deepstack_visual_embeds=overrides.get("deepstack_visual_embeds", self.deepstack_visual_embeds),
            visual_pos_masks=overrides.get("visual_pos_masks", self.visual_pos_masks),
            pixel_values=overrides.get("pixel_values", self.pixel_values),
            inputs_embeds=overrides.get("inputs_embeds", self.inputs_embeds),
            num_img_tokens=overrides.get("num_img_tokens", self.num_img_tokens),
            pixel_values_videos=overrides.get("pixel_values_videos", self.pixel_values_videos),
            video_grid_thw=overrides.get("video_grid_thw", self.video_grid_thw),
            mm_token_type_ids=overrides.get("mm_token_type_ids", self.mm_token_type_ids),
            rollout_routed_experts=overrides.get("rollout_routed_experts", self.rollout_routed_experts),
            offload_rollout_routed_experts=overrides.get(
                "offload_rollout_routed_experts", self.offload_rollout_routed_experts
            ),
            dsa_topk_cache=overrides.get("dsa_topk_cache", self.dsa_topk_cache),
            rollout_routed_experts_sp_meta=overrides.get(
                "rollout_routed_experts_sp_meta",
                self._rollout_routed_experts_sp_meta if "rollout_routed_experts" not in overrides else None,
            ),
            raw_input_ids=overrides.get("raw_input_ids", self._raw_input_ids),
            raw_inputs_embeds=overrides.get("raw_inputs_embeds", self._raw_inputs_embeds),
            shard_start=overrides.get("shard_start", self._shard_start),
            shard_size=overrides.get("shard_size", self._shard_size),
        )

    def to(self, device: torch.device | str):
        """Move all tensors in the context to the specified device.

        Args:
            device: The target device to move tensors to.

        Returns:
            Self: The context with tensors moved to the target device.
        """
        self.input_ids = self.input_ids.to(device)  # type: ignore
        # Keep shared training boundaries shared after transfer; the retained CPU
        # offsets then describe both query and key without a second GPU copy.
        shared_cu_seq_lens = self.cu_seq_lens_q is self.cu_seq_lens_k
        if device == "npu" or isinstance(device, torch.device) and device.type == "npu":
            self.cu_seq_lens_q = self.cu_seq_lens_q.cpu()  # type: ignore
            self.cu_seq_lens_k = self.cu_seq_lens_q if shared_cu_seq_lens else self.cu_seq_lens_k.cpu()  # type: ignore
        else:
            self.cu_seq_lens_q = self.cu_seq_lens_q.to(device)  # type: ignore
            self.cu_seq_lens_k = self.cu_seq_lens_q if shared_cu_seq_lens else self.cu_seq_lens_k.to(device)  # type: ignore
        if self.cu_seq_lens_q.device.type == "cpu":
            self.cu_seq_lens_q_cpu = self.cu_seq_lens_q
        # Refresh the host-side lists consumed by the KDA cu_host_list fast path so they can
        # never desync from the device tensors (cheap: cu maps are small int tensors).
        # The cu values are never mutated in place anywhere, so on paths where ``to``
        # leaves them on an accelerator this refresh would only add a blocking D2H read;
        # refresh from the host only, which is the NPU layout this project trains with.
        if self.cu_seq_lens_q is not None and self.cu_seq_lens_q.is_cpu:
            self.cu_seq_lens_q_list = self.cu_seq_lens_q.tolist()  # type: ignore[union-attr]
        if self.cu_seq_lens_k is not None and self.cu_seq_lens_k.is_cpu:
            self.cu_seq_lens_k_list = self.cu_seq_lens_k.tolist()  # type: ignore[union-attr]
        # The cached device copies of the old cu tensors are stale now; drop them.
        self._cu_seq_lens_q_device.clear()
        self._cu_seq_lens_k_device.clear()

        if self.position_ids is not None and hasattr(self.position_ids, "to"):
            self.position_ids = self.position_ids.to(device)  # type: ignore

        if self.block_table is not None and hasattr(self.block_table, "to"):
            self.block_table = self.block_table.to(device)  # type: ignore

        #################################################################################################
        # Background:
        # `Trainer.fit` performs sequence-parallel slicing of the inputs. For text-only training this is
        # straightforward — just slice `input_ids`. For VL training, however, splitting `pixel_values` is
        # model-aware, so we deliberately do not slice it inside `SequenceContext`; the model handles it
        # downstream in its forward pass.

        # Given that, although `trainer` never slices `pixel_values`, it still calls `.to(device)` on it.
        # Because `pixel_values` here is the full, un-sliced tensor, image/video-heavy batches trigger a
        # single huge H2D — empirically up to 4–5 GB per step — which hurts both peak memory and step
        # time significantly. So we intentionally skip the device move here and keep `pixel_values` on
        # CPU; the model is responsible for moving its own slice to device after the SP split.

        # TODO: hardcoding this is obviously not a great fix. Leaving it to the next person to do better.

        # if self.pixel_values is not None and hasattr(self.pixel_values, "to"):
        #     self.pixel_values = self.pixel_values.to(device)  # type: ignore
        #################################################################################################

        if self.inputs_embeds is not None and hasattr(self.inputs_embeds, "to"):
            self.inputs_embeds = self.inputs_embeds.to(device)  # type: ignore

        if self.image_grid_thw is not None and hasattr(self.image_grid_thw, "to"):
            self.image_grid_thw = self.image_grid_thw.to(device)  # type: ignore

        if self.video_grid_thw is not None and hasattr(self.video_grid_thw, "to"):
            self.video_grid_thw = self.video_grid_thw.to(device)  # type: ignore

        if self.mm_token_type_ids is not None and hasattr(self.mm_token_type_ids, "to"):
            self.mm_token_type_ids = self.mm_token_type_ids.to(device)  # type: ignore

        # pixel_values_videos intentionally stays on CPU, same rationale as pixel_values above.

        if (
            self.rollout_routed_experts is not None
            and not self.offload_rollout_routed_experts
            and hasattr(self.rollout_routed_experts, "to")
        ):
            self.rollout_routed_experts = self.rollout_routed_experts.to(device)  # type: ignore

        self.device = device

        return self

    @property
    def data(self) -> dict:
        """Export all attributes as a dictionary.

        Returns:
            dict: A dictionary containing all attributes of the SequenceContext.
        """
        return {
            "input_ids": self.input_ids,
            "cu_seq_lens_q": self.cu_seq_lens_q,
            "cu_seq_lens_k": self.cu_seq_lens_k,
            "cu_seq_lens_q_cpu": self.cu_seq_lens_q_cpu,
            "max_length_q": self.max_length_q,
            "max_length_k": self.max_length_k,
            "num_padding": self.num_padding,
            "sequence_parallel_mesh": self.sequence_parallel_mesh,
            "block_table": self.block_table,
            "device": self.device,
            "position_ids": self.position_ids,
            "image_grid_thw": self.image_grid_thw,
            "deepstack_visual_embeds": self.deepstack_visual_embeds,
            "visual_pos_masks": self.visual_pos_masks,
            "pixel_values": self.pixel_values,
            "inputs_embeds": self.inputs_embeds,
            "num_img_tokens": self.num_img_tokens,
            "pixel_values_videos": self.pixel_values_videos,
            "video_grid_thw": self.video_grid_thw,
            "mm_token_type_ids": self.mm_token_type_ids,
            "rollout_routed_experts": self.rollout_routed_experts,
            "offload_rollout_routed_experts": self.offload_rollout_routed_experts,
            "dsa_topk_cache": self.dsa_topk_cache,
            "rollout_routed_experts_sp_meta": self._rollout_routed_experts_sp_meta,
        }

    @classmethod
    def _pack_mm_token_type_ids(cls, seq_ctx: "SequenceContext", mm_reference: torch.Tensor) -> torch.Tensor:
        if seq_ctx.input_ids is not None:
            token_shape = seq_ctx.input_ids.shape
        elif seq_ctx.inputs_embeds is not None:
            token_shape = seq_ctx.inputs_embeds.shape[:-1]
        else:
            raise ValueError("Packing modality IDs requires input_ids or inputs_embeds for every sequence")

        local_mm_token_type_ids = seq_ctx.mm_token_type_ids
        if local_mm_token_type_ids is None:
            if seq_ctx.pixel_values is not None or seq_ctx.pixel_values_videos is not None:
                raise ValueError("Cannot pack a visual sequence without mm_token_type_ids")
            # 纯文本和 padding 也占 token 位置，按该段完整长度补文本模态标记。
            # 保留这些位置，才能让拼接后的模态标记与 input_ids/inputs_embeds 同长、同序。
            return mm_reference.new_full(token_shape, cls.TEXT_MODALITY_ID)
        if local_mm_token_type_ids.shape != token_shape:
            raise ValueError(
                f"mm_token_type_ids shape {local_mm_token_type_ids.shape} does not match token shape {token_shape}"
            )
        return local_mm_token_type_ids
