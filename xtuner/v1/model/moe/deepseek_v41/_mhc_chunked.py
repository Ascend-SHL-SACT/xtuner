# Copyright (c) OpenMMLab. All rights reserved.
"""Token-chunked forms of the fused mHC operators.

The CANN ``mhc_post`` operator, the backward of ``mhc_pre_sinkhorn`` and the
model-level eager ``HcPre.collapse`` all materialise a ``[rows, hc_mult, D]``
fp32 intermediate for whatever row count one call hands them -- 2.50 GiB at
rows=65536, hc_mult=4, D=2560, one ask that has exceeded the memory a training
step has free (the CANN operators are not tiled for this shape, and the eager
collapse's broadcast multiply is not either). All three are row-independent,
so feeding them token chunks shrinks the per-call ask to ``[chunk, hc_mult,
D]`` while every output row is produced by the same arithmetic: the chunked
``mhc_post`` forward and the chunked eager collapse (forward and both
gradients) are bitwise-identical to the full calls, and the chunked
``mhc_pre_sinkhorn`` forward is bitwise on every output too (verified on the
production shapes). The one place the chunking changes arithmetic is the
``hc_fn`` weight gradient of ``mhc_pre_sinkhorn``: the backward of each chunk
produces a partial weight gradient and torch accumulates the eight partials,
a different fp32 reduction order than the one full-row kernel reduction
(~1e-7 relative; the forward anchor is unaffected).

``XTUNER_HC_POST_CHUNK_ROWS`` / ``XTUNER_HC_PREMIX_CHUNK_ROWS`` /
``XTUNER_HC_COLLAPSE_CHUNK_ROWS``: the chunk size in token rows (default 0 =
the single full call; a positive value such as 8192 shrinks the workspace to
about 335 MiB per call).
"""

import os
from dataclasses import dataclass

import torch
from torchtitan.config import derive, override
from torchtitan_npu.models.deepseek_v4_1.mhc import HcPost, HcPre
from torchtitan_npu.ops.ascendc.mhc import allow_hf32
from torchtitan_npu.override.deepseek_v4_1.mhc import AscV41HcPost, AscV41HcPrePremix, asc_hc_premix


_HC_POST_CHUNK_ROWS = int(os.environ.get("XTUNER_HC_POST_CHUNK_ROWS", "0"))
_HC_PREMIX_CHUNK_ROWS = int(os.environ.get("XTUNER_HC_PREMIX_CHUNK_ROWS", "0"))
_HC_COLLAPSE_CHUNK_ROWS = int(os.environ.get("XTUNER_HC_COLLAPSE_CHUNK_ROWS", "0"))


def chunked_hc_collapse(streams: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    """``HcPre.collapse`` over token chunks: the model-level stack tail.

    The reference collapse materialises the whole ``[rows, hc_mult, D]`` fp32
    product, and its backward's multiply asks a 2.50 GiB CANN workspace at
    rows=65536 -- the same untiled ask as ``mhc_post``. The collapse is
    row-independent, so the same reference function over token chunks is
    bitwise-identical in the forward and both gradients (per-row hc-axis
    reduction order is unchanged), while every chunk's ask is
    ``[chunk, hc_mult, D]`` fp32.

    Args:
        streams (torch.Tensor): Residual branches ``[B, S, hc_mult, D]``.
        pre_mix (torch.Tensor): Collapse weights ``[B, S, hc_mult]`` (fp32).

    Returns:
        torch.Tensor: Collapsed stream ``[B, S, D]`` in ``streams.dtype``.
    """
    shape = streams.shape
    rows = shape[0] * shape[1]
    if _HC_COLLAPSE_CHUNK_ROWS <= 0 or rows <= _HC_COLLAPSE_CHUNK_ROWS:
        return HcPre.collapse(streams, pre_mix)
    out = torch.empty(shape[0], shape[1], shape[-1], device=streams.device, dtype=streams.dtype)
    for t0 in range(0, rows, _HC_COLLAPSE_CHUNK_ROWS):
        t1 = min(t0 + _HC_COLLAPSE_CHUNK_ROWS, rows)
        chunk = slice(t0, t1)
        out.view(-1, shape[-1])[chunk] = HcPre.collapse(
            streams.reshape(-1, shape[-2], shape[-1])[chunk].unsqueeze(0),
            pre_mix.reshape(-1, shape[-2])[chunk].unsqueeze(0),
        ).squeeze(0)
    return out


class ChunkedAscV41HcPost(AscV41HcPost):
    """AscV41HcPost with the operator fed token chunks.

    Docstring note: ``__init__`` comes from :class:`AscV41HcPost` unchanged;
    only the forward decomposition differs.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(AscV41HcPost.Config):
        pass

    def forward(
        self, y_BLD: torch.Tensor, residual_BLHcD: torch.Tensor, post_BLHc: torch.Tensor, comb_BLHcHc: torch.Tensor
    ) -> torch.Tensor:
        if y_BLD.ndim == 2:
            y_BLD = y_BLD.reshape(residual_BLHcD.shape[0], residual_BLHcD.shape[1], -1)
        rows = residual_BLHcD.shape[0] * residual_BLHcD.shape[1]
        if _HC_POST_CHUNK_ROWS <= 0 or rows <= _HC_POST_CHUNK_ROWS:
            return torch.ops.cann_ops_transformer.mhc_post(residual_BLHcD, comb_BLHcHc, y_BLD, post_BLHc)
        res2 = residual_BLHcD.reshape(rows, residual_BLHcD.shape[-2], residual_BLHcD.shape[-1])
        y2 = y_BLD.reshape(rows, y_BLD.shape[-1])
        comb2 = comb_BLHcHc.reshape(rows, comb_BLHcHc.shape[-2], comb_BLHcHc.shape[-1])
        post2 = post_BLHc.reshape(rows, post_BLHc.shape[-1])
        out = torch.empty_like(res2)
        for t0 in range(0, rows, _HC_POST_CHUNK_ROWS):
            t1 = min(t0 + _HC_POST_CHUNK_ROWS, rows)
            out[t0:t1] = torch.ops.cann_ops_transformer.mhc_post(res2[t0:t1], comb2[t0:t1], y2[t0:t1], post2[t0:t1])
        return out.reshape(residual_BLHcD.shape)


@override(target=HcPost.Config, exact=True, description="V4.1 AscendC mHC post, token-chunked workspace")
def asc_hc_post_chunked(cfg: HcPost.Config) -> ChunkedAscV41HcPost.Config:
    return derive(cfg, ChunkedAscV41HcPost.Config)


class ChunkedAscV41HcPrePremix(AscV41HcPrePremix):
    """AscV41HcPrePremix with the operator fed token chunks.

    Docstring note: ``__init__`` (the schema-argument probe) comes from
    :class:`AscV41HcPrePremix` unchanged; only the forward decomposition
    differs, and the chunk boundaries are invisible to the operator because
    every argument except ``x`` and ``pre_mix`` is chunk-independent.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(AscV41HcPrePremix.Config):
        pass

    def forward(
        self, x_BLHcD: torch.Tensor, pre_mix_BLHc: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = x_BLHcD.shape[0] * x_BLHcD.shape[1]
        if _HC_PREMIX_CHUNK_ROWS <= 0 or rows <= _HC_PREMIX_CHUNK_ROWS:
            return super().forward(x_BLHcD, pre_mix_BLHc)
        hc_mult = self.hc_mult
        shape = x_BLHcD.shape
        x2 = x_BLHcD.reshape(rows, hc_mult, shape[-1])
        pm2 = pre_mix_BLHc.reshape(rows, hc_mult)
        hf32 = {"enable_hf32": allow_hf32()} if self._accepts_hf32 else {}
        h_in = torch.empty(rows, shape[-1], device=x_BLHcD.device, dtype=x_BLHcD.dtype)
        h_post_buf = h_pre_buf = h_res_buf = None
        for t0 in range(0, rows, _HC_PREMIX_CHUNK_ROWS):
            t1 = min(t0 + _HC_PREMIX_CHUNK_ROWS, rows)
            h_in_c, h_post_c, h_res_c, h_pre_c, *_ = torch.ops.cann_ops_transformer.mhc_pre_sinkhorn(
                x2[t0:t1],
                self.hc_fn.float(),
                self.hc_scale.float(),
                self.hc_base.float(),
                hc_mult,
                self.sinkhorn_iters,
                self.hc_eps,
                self.norm_eps,
                True,
                pm2[t0:t1],
                **hf32,
            )
            h_in[t0:t1] = h_in_c.to(x_BLHcD.dtype)
            if h_post_buf is None:
                h_post_buf = torch.empty(rows, hc_mult, device=h_post_c.device, dtype=h_post_c.dtype)
                h_pre_buf = torch.empty(rows, hc_mult, device=h_pre_c.device, dtype=h_pre_c.dtype)
                h_res_buf = torch.empty(rows, hc_mult, hc_mult, device=h_res_c.device, dtype=h_res_c.dtype)
            assert h_post_buf is not None and h_pre_buf is not None and h_res_buf is not None
            h_post_buf[t0:t1] = h_post_c
            h_pre_buf[t0:t1] = h_pre_c
            h_res_buf[t0:t1] = h_res_c.reshape(t1 - t0, hc_mult, hc_mult)
        assert h_pre_buf is not None and h_post_buf is not None and h_res_buf is not None
        return (
            # h_in is the single-stream collapse: [B, S, D], one hc axis less than x.
            h_in.reshape(*shape[:-2], shape[-1]),
            h_pre_buf.reshape(*shape[:-2], hc_mult),
            h_post_buf.reshape(*shape[:-2], hc_mult),
            h_res_buf.reshape(*shape[:-2], hc_mult, hc_mult),
        )


@override(target=HcPre.Config, exact=True, description="V4.1 single-pass mHC premix, token-chunked workspace")
def asc_hc_premix_chunked(cfg: HcPre.Config) -> ChunkedAscV41HcPrePremix.Config:
    # The reference factory checks the branch count, the Sinkhorn iterations and the operator
    # build this kernel is made for; the chunked form runs the same kernel.
    return derive(asc_hc_premix(cfg), ChunkedAscV41HcPrePremix.Config)
