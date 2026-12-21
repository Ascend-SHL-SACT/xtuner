# Copyright (c) OpenMMLab. All rights reserved.
"""Apply the torchtitan-npu override entries to a layer's configs.

The V4.1 modules run with the overrides the reference launch scripts pass to
``--override.imports``: an entry replaces config nodes of one target class with
the config of another implementation, such as an AscendC fused operator. The
reference applies them to its whole trainer config, one tree; here the configs
of one layer are put in one tree, :class:`LayerConfigs`, and passed on their
own. An override replaces a node inside a tree, never the root, which is why
the configs are not passed one by one.
"""

from dataclasses import dataclass

from torchtitan.config.configurable import Configurable
from torchtitan.config.override import OverrideConfig, apply_overrides
from torchtitan_npu.models.deepseek_v4_1.attention import Attention
from torchtitan_npu.models.deepseek_v4_1.mhc import HcPost, HcPre
from torchtitan_npu.override.deepseek_v4_1 import mhc as _reference_mhc

from . import _mhc_chunked


#: An override entry, as ``apply_overrides`` reads it: a ``module.function`` path,
#: or that path with the keyword arguments of its factory.
OverrideEntry = str | tuple[str, dict]

#: The entry of the fused sparse attention. Its factory states the geometry its
#: kernels are built for, which the model config carries.
SPARSE_ATTENTION_ASC = "torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc"


@dataclass(kw_only=True, slots=True)
class LayerConfigs(Configurable.Config):
    """The configs of one layer that the reference implementation builds.

    Args:
        attention (Attention.Config): The layer's attention.
        hc_attn_pre (HcPre.Config): Hyper-connection of the attention site.
        hc_ffn_pre (HcPre.Config): Hyper-connection of the feed-forward site.
        hc_post (HcPost.Config): Residual write-back of both sites.
    """

    attention: Attention.Config
    hc_attn_pre: HcPre.Config
    hc_ffn_pre: HcPre.Config
    hc_post: HcPost.Config


def apply(configs: LayerConfigs, entries: list[OverrideEntry]) -> None:
    """Apply ``entries`` to a layer's config tree, in place.

    Args:
        configs (LayerConfigs): The configs of one layer.
        entries (list[OverrideEntry]): The override entries.
    """
    apply_overrides(OverrideConfig(imports=list(entries)), configs)


def entries_with_geometry(
    entries: list[OverrideEntry],
    *,
    n_heads: int,
    head_dim: int,
    index_topk: int,
    index_n_heads: int,
    index_head_dim: int,
) -> list[OverrideEntry]:
    """The entries, the fused attention's one carrying the model's geometry.

    Args:
        entries (list[OverrideEntry]): The configured entries.
        n_heads (int): Number of attention heads.
        head_dim (int): Width of one attention head.
        index_topk (int): Compressed entries each query keeps.
        index_n_heads (int): Heads of the indexer.
        index_head_dim (int): Head width of the indexer.

    Returns:
        list[OverrideEntry]: The entries, the fused attention's one carrying the geometry.
    """
    geometry = {
        "num_heads": n_heads,
        "head_dim": head_dim,
        "index_topk": index_topk,
        "index_num_heads": index_n_heads,
        "index_head_dim": index_head_dim,
    }
    return [
        (entry, geometry) if isinstance(entry, str) and entry == SPARSE_ATTENTION_ASC else entry
        for entry in entries
    ]


#: The fused hyper-connection write-backs: the reference operator and its token-chunked
#: form. Both run the CANN operator, which is built for the reference shape of four residual
#: branches. An override entry is its factory's import path.
HC_POST_ASC = tuple(
    f"{factory.__module__}.{factory.__name__}"
    for factory in (_reference_mhc.asc_hc_post, _mhc_chunked.asc_hc_post_chunked)
)
_HC_POST_HC_MULT = 4


def runnable_entries(entries: list[OverrideEntry], *, hc_mult: int) -> list[OverrideEntry]:
    """The entries whose operator runs with the model's shape.

    Args:
        entries (list[OverrideEntry]): The configured entries.
        hc_mult (int): Number of residual branches of the model.

    Returns:
        list[OverrideEntry]: The entries, without the ones built for another shape.
    """
    if hc_mult == _HC_POST_HC_MULT:
        return list(entries)
    return [entry for entry in entries if (entry if isinstance(entry, str) else entry[0]) not in HC_POST_ASC]
