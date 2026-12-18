"""GLM-5.3-Flash VL SFT config (image/video), the multimodal counterpart of sft_glm53.py.

The only structural differences from the text-only config are the three that make it a VLM:
``Glm53BaseConfig.from_hf`` (vision tower + projector + language model, instead of the text half
alone), ``Glm53VLTokenizeFnConfig`` over a ``VLMJsonlDataset``, and ``glm53_vl_sft_collator``,
which needs ``image_token_id``/``merge_unit`` bound through ``collator_kwargs`` to re-check its
placeholder<->patch-count invariant after pack-level truncation.
"""

import itertools
import json
import os

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig, MuonConfig
from xtuner.v1.datasets import Glm53VLTokenizeFnConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.datasets.mllm_tokenize_fn import OSSLoaderConfig
from xtuner.v1.float8.config import Float8Config, ScalingGranularity
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.compose.glm53 import Glm53BaseConfig
from xtuner.v1.quantization.kv import kv_quant_config_from_env
from xtuner.v1.train import TrainerConfig
from xtuner.v1.train.trainer import LoadCheckpointConfig


def _get_bool_env(name: str, default: bool = False) -> bool:
    return os.environ.get(name, "1" if default else "0").lower() in ("1", "true", "yes", "on")


def _get_dispatcher():
    dispatcher = os.environ.get("DISPATCHER", "all2all").lower()
    if dispatcher in ("", "none", "null"):
        return None
    return dispatcher


def _get_float8_config() -> Float8Config | None:
    if not _get_bool_env("FP8", False):
        return None
    return Float8Config(
        scaling_granularity_gemm=ScalingGranularity.TILEWISE,
        scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE,
    )


GLM5_3_MODEL_PATH = os.environ["GLM5_3_MODEL_PATH"]
# "vl_jsonl" (default): a single VL annotation file/dir from VL_DATA_PATH (+ VL_MEDIA_ROOT).
# "interns2": the InternS2 delivery multimodal corpus, selected through the InternS2 meta json
# (INTERNNS2_META_PATH); every entry's media lives on petrel S3 and is fetched through
# OSSLoaderConfig(conf_path=INTERNNS2_OSS_CONF), mirroring the proven InternS2 CPT wiring.
DATASET_TYPE = os.environ.get("DATASET_TYPE", "vl_jsonl")

work_dir = os.environ.get("WORK_DIR", "work_dirs/glm53_vl_sft")
ep_size = int(os.environ.get("EP_SIZE", "1"))
sp_size = int(os.environ.get("SP_SIZE", "1"))
intra_layer_micro_batch = int(os.environ.get("INTRA_LAYER_MICRO_BATCH", "1"))
global_batch_size = int(os.environ.get("GLOBAL_BATCH_SIZE", os.environ.get("WORLD_SIZE", "8")))
sample_max_length = int(os.environ.get("SAMPLE_MAX_LENGTH", "4096"))
pack_max_length = int(os.environ.get("PACK_MAX_LENGTH", "16384"))
total_step = int(os.environ.get("TOTAL_STEP", "10"))

loss_cfg = CELossConfig(
    mode=os.environ.get("LOSS_MODE", "chunk"),
    chunk_size=int(os.environ.get("LOSS_CHUNK_SIZE", "1024")),
)

model_cfg = Glm53BaseConfig.from_hf(GLM5_3_MODEL_PATH)
model_cfg.text_config.dispatcher = _get_dispatcher()
model_cfg.text_config.ep_size = ep_size
model_cfg.text_config.lm_loss_cfg = loss_cfg
model_cfg.text_config.attention.sparse_mla_backend = (
    os.environ.get("SPARSE_MLA_BACKEND", "flash_mla_cudnn").strip().lower()
)
if "INDEXER_BACKEND" in os.environ:
    model_cfg.text_config.attention.indexer_backend = os.environ["INDEXER_BACKEND"].strip().lower()
# FP8 quantizes the language tower's large projections only; the vision half stays bf16, which
# is also how the published checkpoint stores it.
model_cfg.text_config.float8_cfg = _get_float8_config()
# KV-cache-aware QAT (XTUNER_QUANT_KV): fake-quant the DSA compressed-KV latent with an
# STE backward so the weights adapt to a deployed int8 KV cache. Off by default (bit-identical).
model_cfg.text_config.attention.kv_quant_cfg = kv_quant_config_from_env()
if model_cfg.text_config.attention.kv_quant_cfg is not None and model_cfg.text_config.float8_cfg is not None:
    raise ValueError("FP8 and KV-cache-aware QAT are mutually exclusive; unset FP8 or XTUNER_QUANT_KV.")
model_cfg.vision_config.attn_impl = os.environ.get("VISION_ATTN_IMPL", "flash_attention")
model_cfg.compile_cfg = _get_bool_env("MODEL_COMPILE", False)
model_cfg.text_config.compile_cfg = _get_bool_env("MODEL_COMPILE", False)

cache_dir = os.path.join(work_dir, "jsonl_cache")

vl_tokenize_fn_cfg = Glm53VLTokenizeFnConfig(
    processor_path=GLM5_3_MODEL_PATH,
    max_length=sample_max_length,
    max_pixels=int(os.environ["VL_MAX_PIXELS"]) if "VL_MAX_PIXELS" in os.environ else None,
    min_pixels=int(os.environ["VL_MIN_PIXELS"]) if "VL_MIN_PIXELS" in os.environ else None,
    oss_loader_cfg=(
        OSSLoaderConfig(backend_kwargs={"conf_path": os.environ["INTERNNS2_OSS_CONF"]})
        if DATASET_TYPE == "interns2"
        else None
    ),
)


def _build_interns2_vl_dataset_config() -> list[dict]:
    """One DatasetConfig per InternS2 VL entry; anno dirs are shard-expanded by build_datasets.

    The meta json maps dataset name -> {annotation, media_root, sample_ratio, length,
    data_format_type, text_pretrain}. Only multimodal entries are used; video entries are
    excluded by default because GLM-5.3-Flash's video path reads local files only.
    """
    meta_path = os.environ["INTERNNS2_META_PATH"]
    max_datasets = int(os.environ.get("INTERNNS2_MAX_DATASETS", "0"))
    exclude_formats = {
        s for s in os.environ.get("INTERNNS2_EXCLUDE_FORMATS", "multimodal_video_text_dialogs_v3").split(",") if s
    }
    sort_by_length = _get_bool_env("INTERNNS2_SORT_BY_LENGTH", True)

    with open(meta_path) as f:
        meta = json.load(f)
    vl_entries = {
        name: d
        for name, d in meta.items()
        if not d.get("text_pretrain") and d.get("data_format_type", "") not in exclude_formats
    }
    if not vl_entries:
        raise ValueError(f"No multimodal VL entries found in {meta_path}")
    if sort_by_length:
        vl_entries = dict(sorted(vl_entries.items(), key=lambda kv: kv[1].get("length", 0)))
    if max_datasets > 0:
        vl_entries = dict(itertools.islice(vl_entries.items(), max_datasets))

    dataset_config: list[dict] = []
    for name, d in vl_entries.items():
        dataset_config.append(
            {
                "dataset": DatasetConfig(
                    name=name,
                    anno_path=d["annotation"],
                    class_name="VLMJsonlDataset",
                    media_root=d.get("media_root", ""),
                    sample_ratio=float(d.get("sample_ratio", 1.0)),
                    cache_dir=cache_dir,
                    cache_tag=os.environ.get("CACHE_TAG", f"interns2_vl_{sample_max_length}") + f"_{name}",
                ),
                "tokenize_fn": vl_tokenize_fn_cfg,
            }
        )
    return dataset_config


if DATASET_TYPE == "interns2":
    dataset_config = _build_interns2_vl_dataset_config()
else:
    DATA_PATH = os.environ["VL_DATA_PATH"]
    MEDIA_ROOT = os.environ.get("VL_MEDIA_ROOT", DATA_PATH)
    dataset_config = [
        {
            "dataset": DatasetConfig(
                name="glm53_vl",
                anno_path=DATA_PATH,
                class_name="VLMJsonlDataset",
                media_root=MEDIA_ROOT,
                sample_ratio=float(os.environ.get("DATASET_SAMPLE_RATIO", "1.0")),
                cache_dir=cache_dir,
                cache_tag=os.environ.get("CACHE_TAG", f"glm53_vl_{sample_max_length}"),
            ),
            "tokenize_fn": vl_tokenize_fn_cfg,
        },
    ]

dataloader_config = DataloaderConfig(
    dataset_config_list=dataset_config,
    collator="glm53_vl_sft_collator",
    collator_kwargs={
        "image_token_id": model_cfg.image_token_id,
        "merge_unit": model_cfg.vision_config.spatial_merge_size**2,
    },
    pack_level=os.environ.get("PACK_LEVEL", "soft"),
    pack_max_length=pack_max_length,
    pack_chunk_size=int(os.environ.get("PACK_CHUNK_SIZE", "10000")),
    pack_workers=int(os.environ.get("PACK_WORKERS", "4")),
    global_pack=_get_bool_env("GLOBAL_PACK", True),
    group_by_length=_get_bool_env("GROUP_BY_LENGTH", True),
    num_workers=int(os.environ.get("DATALOADER_NUM_WORKERS", "4")),
)

lr = float(os.environ.get("LR", "1e-6"))
optimizer = os.environ.get("OPTIMIZER", "adamw").lower()
if optimizer == "muon":
    optim_cfg = MuonConfig(
        lr=lr,
        clip_grad_mode="all",
        lm_head_lr=lr / (model_cfg.text_config.hidden_size**0.5),
        # MuonConfig.swap_optimizer: Muon momentum and AdamW m,v stay in pinned host memory
        # (MUON_SWAP_OPTIMIZER=1 enables it).
        swap_optimizer=_get_bool_env("MUON_SWAP_OPTIMIZER", False),
    )
elif optimizer == "adamw":
    optim_cfg = AdamWConfig(
        lr=lr,
        foreach=_get_bool_env("ADAMW_FOREACH", False),
        swap_optimizer=_get_bool_env("SWAP_OPTIMIZER", False),
    )
else:
    raise ValueError(f"Unsupported OPTIMIZER={optimizer!r}. Use adamw or muon.")
lr_cfg = LRConfig(lr_type=os.environ.get("LR_TYPE", "cosine"), warmup_ratio=float(os.environ.get("WARMUP_RATIO", "0")))
fsdp_cfg = FSDPConfig(
    cpu_offload=_get_bool_env("CPU_OFFLOAD", False),
    ep_size=ep_size,
    torch_compile=_get_bool_env("TORCH_COMPILE", False),
)

# GLM-5.3-Flash-30B ships config/tokenizer only (no weights): the default run
# random-initializes via `init_model_weights`; set LOAD_FROM to a real weight
# dir to load.
load_from = os.environ.get("LOAD_FROM") or None
# HF export knobs only apply when LOAD_FROM *looks like* an HF checkpoint dir
# (carries config.json): glm53's hf_config is None otherwise, so the trainer's
# _can_save_hf assert would fire at startup unless they stay None.
_hf_like = load_from is not None and os.path.exists(os.path.join(load_from, "config.json"))


def _hf_knob(name: str, default: str) -> int | None:
    if not _hf_like:
        return None
    return int(os.environ.get(name, default))


hf_interval = _hf_knob("HF_INTERVAL", "200")
hf_max_keep = _hf_knob("HF_MAX_KEEP", "3")

trainer = TrainerConfig(
    model_cfg=model_cfg,
    load_from=load_from,
    tokenizer_path=GLM5_3_MODEL_PATH,
    strict_load=_get_bool_env("STRICT_LOAD", False),
    optim_cfg=optim_cfg,
    dataloader_cfg=dataloader_config,
    lr_cfg=lr_cfg,
    loss_cfg=loss_cfg,
    fsdp_cfg=fsdp_cfg,
    global_batch_size=global_batch_size,
    total_step=total_step,
    intra_layer_micro_batch=intra_layer_micro_batch,
    sp_size=sp_size,
    load_checkpoint_cfg=LoadCheckpointConfig(checkpoint_path=os.environ.get("LOAD_CHECKPOINT_PATH")),
    checkpoint_interval=int(os.environ.get("CHECKPOINT_INTERVAL", "200")),
    checkpoint_maxkeep=int(os.environ.get("CHECKPOINT_MAX_KEEP", "3")),
    hf_interval=hf_interval,
    hf_max_keep=hf_max_keep,
    work_dir=work_dir,
    profile_memory=_get_bool_env("PROFILE_MEMORY", False),
    profile_time=_get_bool_env("PROFILE_TIME", False),
    profile_step=[int(x) for x in os.environ.get("PROFILE_STEP", "2,3").split(",") if x],
    debug_skip_save=_get_bool_env("DEBUG_SKIP_SAVE", False),
)
