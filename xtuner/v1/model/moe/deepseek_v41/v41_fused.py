# Copyright (c) OpenMMLab. All rights reserved.
"""The V4.1 compressor on the fused CANN pooling kernel.

The reference's fused compressor (``torchtitan_npu.override.deepseek_v4.compressor``)
targets the V4 compressor class, so it never matches this model's own V4.1 one (override
matching is by exact class identity). The adapter subclasses the V4.1 compressor and
replaces its fp32 softmax pooling with the ``cann_ops_transformer.compressor`` kernel
call, keeping the V4.1 contract: the kernel returns pooled entries before the norm, and
the module returns ``(rotated, latent)`` as the eager forward does.

The kernel reads an ``ape`` score bias that only the V4 compressor owns as a parameter;
the V4.1 pooling has no such bias, so the adapter passes zeros, which the kernel adds
without changing the result.

Not for training: the kernel's forward matches the eager pooling to bf16, but its
backward loses the gradient as it gets small -- relative errors of 1e-2 at an incoming
gradient of 1e-6 and exact zeros below 1e-8 -- and the early source layers receive
gradients of that size. It is also slower than the eager pooling at this shape. The layer
build swaps it in only for a kernel experiment (``COMPRESSOR_FUSED=1``).
"""

import dataclasses

import torch
from torch.distributed.tensor import DTensor
from torchtitan_npu.models.deepseek_v4_1.compressor import Compressor as Compressor41
from torchtitan_npu.ops.ascendc.compressor import load_compressor
from torchtitan_npu.override.deepseek_v4.compressor.ascendc import _state_inputs
from xtuner.v1.utils.dtensor import materialize_full


class AscV41Compressor(Compressor41):
    """The V4.1 compressor whose pooling runs the fused CANN kernel.

    Args:
        config (Config): The V4.1 compressor config (rope, wkv, wgate, norm).
    """

    @dataclasses.dataclass(kw_only=True, slots=True)
    class Config(Compressor41.Config):
        pass

    def __init__(self, config: "AscV41Compressor.Config") -> None:
        super().__init__(config)
        self._compressor_fn = load_compressor()
        # The V4.1 compressor config carries no head_dim field: the wkv projection's
        # out_features is the compressed entry's head dimension.
        self.head_dim = config.wkv.out_features if config.wkv is not None else 0

    def forward(
        self,
        x_BLD: torch.Tensor,
        positions_BL: torch.Tensor,
        cmp_k: torch.Tensor | None = None,
        *,
        attention_metadata=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ratio = self.compress_ratio
        # A reusing layer holds no projections (the parent __init__ returns early for
        # it): only a source layer with the pooling weights runs the kernel.
        if attention_metadata is None or ratio <= 1 or not hasattr(self, "wkv") or x_BLD.size(1) % ratio != 0:
            return super().forward(x_BLD, positions_BL, cmp_k, attention_metadata=attention_metadata)
        cu_seqlens = attention_metadata.q.cu_seqlens
        state_block_table, state_cache, cu32, seqused = _state_inputs(
            cu_seqlens,
            x_BLD,
            ratio=ratio,
            head_dim=self.head_dim,
        )
        ape = x_BLD.new_zeros((ratio, self.wkv.out_features), dtype=torch.float32)
        # FSDP2 hands the projections back as DTensors; the kernel takes plain tensors
        # (the same mixed-input rejection the reference modules hit under EP).
        wkv_weight = self.wkv.weight
        wgate_weight = self.wgate.weight
        if isinstance(wkv_weight, DTensor):
            wkv_weight = materialize_full(wkv_weight, name="compressor.wkv.weight")
        if isinstance(wgate_weight, DTensor):
            wgate_weight = materialize_full(wgate_weight, name="compressor.wgate.weight")
        pooled = self._compressor_fn(
            x_BLD.reshape(-1, x_BLD.shape[-1]).contiguous(),
            wkv_weight,
            wgate_weight,
            state_cache,
            ape,
            cmp_ratio=ratio,
            state_block_table=state_block_table,
            cu_seqlens=cu32,
            seqused=seqused,
            coff=1,
            cache_mode=1,
        )
        # The kernel allocates whole blocks; narrow to the row's exact entry count.
        pooled = pooled.narrow(0, 0, x_BLD.size(1) // ratio).to(x_BLD.dtype)
        latent_BLD = self.norm(pooled).unsqueeze(0)
        rotated_BLD = self.rope(latent_BLD.unsqueeze(2), positions=positions_BL[..., ::ratio]).squeeze(2)
        return rotated_BLD, latent_BLD


