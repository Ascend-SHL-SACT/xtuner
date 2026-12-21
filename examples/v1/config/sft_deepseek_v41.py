"""Supervised fine-tuning of DeepSeek-V4.1-Flash on text, on NPU.

The model's math is the torchtitan-npu implementation; ``DeepSeekV41Config``
states its dimensions and the operator overrides it runs with. The corpus is in
the message format and is rendered with the model's chat template.

Two settings follow from the model's compressed KV, which pools pairs of tokens:
every document of a packed row is padded to an even number of tokens, so no
pooled entry straddles two documents (``deepseek_v41_sft_collator``).
"""

import math
import os

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.datasets import OpenaiTokenizeFunctionConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model import get_model_config
from xtuner.v1.quantization.linear.config import linear_quant_config_from_env
from xtuner.v1.train import TrainerConfig
from xtuner.v1.train.trainer import LoadCheckpointConfig


TOKENIZER_PATH = os.environ["DEEPSEEK_V41_TOKENIZER_PATH"]
ALPACA_PATH = os.environ.get("ALPACA_PATH")

work_dir = os.environ.get("WORK_DIR", "work_dirs/deepseek_v41_sft")


def _get_bool_env(name: str, default: bool = False) -> bool:
    return os.environ.get(name, "1" if default else "0").lower() in ("1", "true", "yes", "on")


def _get_dispatcher():
    dispatcher = os.environ.get("DISPATCHER", "all2all").lower()
    if dispatcher in ("", "none", "null"):
        return None
    return dispatcher


ep_size = int(os.environ.get("EP_SIZE", "1"))
intra_layer_micro_batch = int(os.environ.get("INTRA_LAYER_MICRO_BATCH", "1"))
global_batch_size = int(os.environ.get("GLOBAL_BATCH_SIZE", os.environ.get("WORLD_SIZE", "16")))
sample_max_length = int(os.environ.get("SAMPLE_MAX_LENGTH", "4096"))
# An even row length: the row's padding starts on a compression block of its own.
pack_max_length = int(os.environ.get("PACK_MAX_LENGTH", "8192"))
total_step = int(os.environ.get("TOTAL_STEP", "10"))

model_cfg = get_model_config("deepseek-v41-flash-30b")
# The RoPE cache is built at model construction, so size it to the longest row the
# training packing can produce instead of the model's full context.
model_cfg.max_seq_len = max(sample_max_length, pack_max_length)
model_cfg.dispatcher = _get_dispatcher()
model_cfg.ep_size = ep_size
model_cfg.compile_cfg = False
# Sequence parallelism (SP_SIZE>1) runs the reference's context-parallel fused stack: the
# eager attention has no rank-local form, so the fused overrides are required and the
# attention tree is derived into its CP form (window halo exchange, flat-input restore).
# The doc-chunk layout cuts every document into CP_SIZE chunks, one per rank, so each
# document must be padded to CP_SIZE times the pooling ratio lcm; the collator does that.
sp_size = int(os.environ.get("SP_SIZE", "1"))
pooling_ratios = [int(ratio) for ratio in model_cfg.compress_ratios if int(ratio) > 0]
required_alignment = sp_size * (math.lcm(*pooling_ratios) if pooling_ratios else 1)
# DOC_ALIGNMENT overrides the per-document padding for paired SP comparisons: a larger
# multiple accepted by every arm keeps the two arms' tokens, labels and document
# boundaries identical while still satisfying each arm's doc-chunk alignment.
doc_alignment = int(os.environ.get("DOC_ALIGNMENT", str(required_alignment)))
if doc_alignment % required_alignment != 0:
    raise ValueError(f"DOC_ALIGNMENT={doc_alignment} must be a multiple of {required_alignment} for SP={sp_size}")
# The fused attention/indexer kernels are the default implementation at every degree: the
# eager attention has no rank-local form under sequence parallelism, and at one degree the
# fused stack trains and runs several times faster than the eager one. The V4.1 compressor
# adapter swaps the source layers' fp32 softmax pooling for the CANN kernel (applied in the
# layer build, not as an override -- the whole attention.compressor node nests children that
# other overrides claim). That kernel is not fit for training: its backward drops gradients
# below ~1e-5 in magnitude (exact zeros below ~1e-8) and it is slower than the eager pooling,
# so the adapter only builds with COMPRESSOR_FUSED=1, for kernel experiments.
# EAGER_FUSED=1 restores the eager stack for numerics comparison.
eager_fused = _get_bool_env("EAGER_FUSED", False)
model_cfg.eager_fused = eager_fused
model_cfg.context_parallel = sp_size > 1
if not eager_fused:
    model_cfg.overrides = [
        *model_cfg.overrides,
        "torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc",
        "torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc",
    ]
    # The hyper-connection pre-mix (both sites of every layer) on the fused
    # ``mhc_pre_sinkhorn`` operator, on the CANN builds whose operator takes the cross-layer
    # ``pre_mix`` operand and has a training backward; this model's hc_mult=4 /
    # sinkhorn_iters=20 are the shapes the kernel accepts (its factory checks both).
    # HCPRE_FUSED=0 keeps the eager collapse for an A/B comparison.
    if _get_bool_env("HCPRE_FUSED", True):
        # The chunked premix (xtuner-side wrapper of the same CANN operator): the
        # operator's backward materialises a [rows, hc, D] fp32 workspace (2.50 GiB
        # at the EP1 shape). Chunk rows via XTUNER_HC_PREMIX_CHUNK_ROWS (default 0 =
        # the unchunked premix).
        model_cfg.overrides = [
            *model_cfg.overrides,
            "xtuner.v1.model.moe.deepseek_v41._mhc_chunked.asc_hc_premix_chunked",
        ]
        # When torch_npu's aclnn.allow_hf32 switch is on (its default) the fused
        # hyper-connection kernel runs its mixing projection in HF32, while the eager path's
        # ``F.linear`` runs full fp32 here (torch.npu.matmul.allow_hf32 defaults to off):
        # the mixing coefficients then differ from the eager ones by ~1e-4 relative. Turn
        # the switch off so the fused kernel keeps the eager arithmetic (coefficient
        # difference ~1e-7, the collapse output bitwise the same either way); ACLNN_HF32=1
        # restores the switch. In this text model the switch's other family, convolutions,
        # does not run.
        if not _get_bool_env("ACLNN_HF32", False):
            import torch_npu

            torch_npu.npu.aclnn.allow_hf32 = False
# An Engram table hashes the tokenizer's compressed vocabulary: the map is built from the
# model's tokenizer file. Engram layers are not wired into the V4.1 layer yet, so they
# are dropped by default; ENGRAM=1 keeps the official Engram layers for experiments.
model_cfg.engram_tokenizer_path = os.path.join(TOKENIZER_PATH, "tokenizer.json")
if not _get_bool_env("ENGRAM", False):
    model_cfg.engram_layer_ids = []
    model_cfg.engram_num_embeddings = []
else:
    model_cfg.engram_layer_ids = [1, 6]
    model_cfg.engram_num_embeddings = [12001144, 12002772]
# Linear W8A8 QAT: XTUNER_QUANT_LINEAR=w8a8_dynamic quantizes every linear layer of
# the model, the attention's included, while training in bf16.
if linear_quant_config_from_env() is not None and _get_bool_env("FP8", False):
    raise ValueError("Linear QAT and FP8 are mutually exclusive; unset FP8 or XTUNER_QUANT_LINEAR.")

loss_cfg = CELossConfig(
    mode=os.environ.get("LOSS_MODE", "chunk"),
    chunk_size=int(os.environ.get("LOSS_CHUNK_SIZE", "1024")),
)
model_cfg.lm_loss_cfg = loss_cfg

if ALPACA_PATH is None:
    raise ValueError("Set ALPACA_PATH to the training corpus in the message format.")
dataset_config = [
    {
        "dataset": DatasetConfig(
            name="alpaca",
            anno_path=ALPACA_PATH,
            sample_ratio=1.0,
            cache_dir=os.path.join(work_dir, "jsonl_cache"),
            cache_tag=f"deepseek_v41_{sample_max_length}",
        ),
        "tokenize_fn": OpenaiTokenizeFunctionConfig(
            chat_template="deepseek_v41",
            max_length=sample_max_length,
        ),
    }
]

dataloader_config = DataloaderConfig(
    dataset_config_list=dataset_config,
    collator="deepseek_v41_sft_collator",
    collator_kwargs={"doc_alignment": doc_alignment},
    pack_level=os.environ.get("PACK_LEVEL", "soft"),
    pack_max_length=pack_max_length,
    pack_chunk_size=int(os.environ.get("PACK_CHUNK_SIZE", "8192")),
    pack_workers=int(os.environ.get("PACK_WORKERS", "4")),
    global_pack=_get_bool_env("GLOBAL_PACK", True),
    group_by_length=_get_bool_env("GROUP_BY_LENGTH", True),
    num_workers=int(os.environ.get("DATALOADER_NUM_WORKERS", "4")),
)

lr = float(os.environ.get("LR", "1e-4"))
# The fused AdamW kernel (``npu_apply_adam_w``) updates each parameter and its two moment states in one call;
# SWAP_OPTIMIZER=1 keeps those moments in pinned host memory instead. The two compose: fused+swap builds the
# FusedSwapAdamW hybrid (fused kernel over swapped host states), fused alone the device-resident FusedAdamW,
# swap alone the plain SwapAdamW.
swap_optimizer = _get_bool_env("SWAP_OPTIMIZER", False)
optim_cfg = AdamWConfig(
    lr=lr,
    foreach=False,
    fused=_get_bool_env("ADAMW_FUSED", True),
    swap_optimizer=swap_optimizer,
)
lr_cfg = LRConfig(lr_type=os.environ.get("LR_TYPE", "cosine"), warmup_ratio=float(os.environ.get("WARMUP_RATIO", "0")))
fsdp_cfg = FSDPConfig(
    cpu_offload=_get_bool_env("CPU_OFFLOAD", False),
    ep_size=ep_size,
    torch_compile=False,
    recompute_ratio=float(os.environ.get("RECOMPUTE_RATIO", "1.0")),
)

# The weights are random: `init_model_weights` initializes them. Set LOAD_FROM to a
# checkpoint directory to load one instead.
load_from = os.environ.get("LOAD_FROM") or None

trainer = TrainerConfig(
    model_cfg=model_cfg,
    load_from=load_from,
    tokenizer_path=TOKENIZER_PATH,
    strict_load=_get_bool_env("STRICT_LOAD", True),
    optim_cfg=optim_cfg,
    dataloader_cfg=dataloader_config,
    lr_cfg=lr_cfg,
    loss_cfg=loss_cfg,
    fsdp_cfg=fsdp_cfg,
    global_batch_size=global_batch_size,
    total_step=total_step,
    intra_layer_micro_batch=intra_layer_micro_batch,
    sp_size=sp_size,
    load_checkpoint_cfg=LoadCheckpointConfig(
        checkpoint_path=os.environ.get("LOAD_CHECKPOINT_PATH") or None,
        load_optimizer_states=_get_bool_env("LOAD_OPTIMIZER_STATES", True),
        load_optimizer_args=_get_bool_env("LOAD_OPTIMIZER_ARGS", True),
        load_dataset=_get_bool_env("LOAD_DATASET", True),
        load_scheduler=_get_bool_env("LOAD_SCHEDULER", True),
    ),
    checkpoint_interval=int(os.environ.get("CHECKPOINT_INTERVAL", "1000")),
    checkpoint_maxkeep=int(os.environ.get("CHECKPOINT_MAX_KEEP", "1")),
    work_dir=work_dir,
    debug_skip_save=_get_bool_env("DEBUG_SKIP_SAVE", False),
)
