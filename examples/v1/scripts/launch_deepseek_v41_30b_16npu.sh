#!/usr/bin/env bash
# Supervised fine-tuning of DeepSeek-V4.1-Flash (30B, random weights) on the 16-NPU box.
#
#   Tokenizer: DEEPSEEK_V41_MODEL_PATH (default ../../models/DeepSeek-V4.1-Flash-1214-30B)
#   Config   : examples/v1/config/sft_deepseek_v41.py (reads the env below)
#   Data     : Alpaca in the message format
#   Model    : torchtitan-npu's implementation, imported by the XTuner model package
#
# Every knob is an environment variable with its default here.
#   bash examples/v1/config/launch_deepseek_v41_30b_16npu.sh
#   EP_SIZE=8 bash examples/v1/config/launch_deepseek_v41_30b_16npu.sh
#   XTUNER_QUANT_LINEAR=w8a8_dynamic bash examples/v1/config/launch_deepseek_v41_30b_16npu.sh
set -uo pipefail

# ---------------------------------------------------------------------------
# 0. Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
SCRIPT_SELF="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"

cd "${REPO_ROOT}"

MINDSPEED_DIR="${MINDSPEED_DIR:-../MindSpeed}"
MODEL_PATH="${DEEPSEEK_V41_MODEL_PATH:-../../models/DeepSeek-V4.1-Flash-1214-30B}"
ALPACA_PATH="${ALPACA_PATH:-../../datasets/alpaca/alpaca_messages.jsonl}"

DEFAULT_WORK_DIR="../work_dirs/deepseek_v41_xtuner1022_30b"
WORK_DIR="${WORK_DIR:-${DEFAULT_WORK_DIR}}"
RUN_DIR_ROOT="${LOG_DIR:-log}"
mkdir -p "$WORK_DIR" "$RUN_DIR_ROOT"
# Reuse the tokenized jsonl cache from the default production work_dir when
# WORK_DIR points elsewhere; the cache is keyed by cache_tag, so it can be shared.
SHARED_JSONL_CACHE_DIR="${DEFAULT_WORK_DIR}/jsonl_cache"
if [ "$WORK_DIR/jsonl_cache" != "$SHARED_JSONL_CACHE_DIR" ] \
    && [ ! -e "$WORK_DIR/jsonl_cache" ] && [ ! -L "$WORK_DIR/jsonl_cache" ] \
    && [ -d "$SHARED_JSONL_CACHE_DIR" ]; then
    ln -s "$(cd "$SHARED_JSONL_CACHE_DIR" && pwd)" "$WORK_DIR/jsonl_cache"
fi

RUN_SEQ_FILE="${RUN_DIR_ROOT}/run_seq.txt"
# A missing, empty or unreadable counter file starts the count at 0.
LAST_RUN="$(cat "$RUN_SEQ_FILE" 2>/dev/null || true)"
[[ "${LAST_RUN:-0}" =~ ^[0-9]+$ ]] || LAST_RUN=0
THIS_RUN=$((LAST_RUN + 1))
echo "$THIS_RUN" > "$RUN_SEQ_FILE"
RUN_DIR="${RUN_DIR_ROOT}/run${THIS_RUN}"
mkdir -p "${RUN_DIR}"

# The run's exact code identity, self-described in the diff header.
_GIT_HEAD=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo "unknown")
_GIT_HEAD_DESC=$(git -C "$REPO_ROOT" log -1 --format="%h %ci %s" 2>/dev/null || echo "unknown")
_GIT_DIRTY=$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null | wc -l)
{
  echo "# local HEAD: ${_GIT_HEAD}"
  echo "# HEAD desc : ${_GIT_HEAD_DESC}"
  echo "# dirty files: ${_GIT_DIRTY} (see the diff below; untracked sources in untracked_src.tgz)"
  git -C "$REPO_ROOT" diff HEAD 2>&1
} > "${RUN_DIR}/repo.diff"
# git diff cannot see untracked files, so snapshot the untracked sources under
# xtuner/ and tests/ so the per-run code state stays reconstructible from the run dir.
mapfile -t _UNTRACKED_SRC < <(git -C "$REPO_ROOT" ls-files --others --exclude-standard -- xtuner tests)
if [ "${#_UNTRACKED_SRC[@]}" -gt 0 ]; then
  tar -C "$REPO_ROOT" -czf "${RUN_DIR}/untracked_src.tgz" "${_UNTRACKED_SRC[@]}"
fi

cp "$SCRIPT_SELF" "${RUN_DIR}/"

export ASCEND_PROCESS_LOG_PATH="${RUN_DIR}/plog"
mkdir -p "${ASCEND_PROCESS_LOG_PATH}"

# ---------------------------------------------------------------------------
# 1. CANN and driver libraries, before xtuner is imported
# ---------------------------------------------------------------------------
CANN_HOME="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}"
if [ -z "${CANN_HOME}" ]; then
  for _path_dir in ${PATH//:/ }; do
    if [ -f "${_path_dir}/../set_env.sh" ]; then
      CANN_HOME="$(cd "${_path_dir}/.." && pwd)"
      break
    fi
  done
fi
if [ -z "${CANN_HOME}" ]; then
  echo "ASCEND_HOME_PATH is not set and no CANN set_env.sh was found on PATH." >&2
  exit 1
fi
source "${CANN_HOME}/set_env.sh"
_ASCEND_ROOT="$(dirname "${CANN_HOME}")"
export LD_LIBRARY_PATH="${_ASCEND_ROOT}/driver/lib64:${_ASCEND_ROOT}/driver/lib64/driver:${_ASCEND_ROOT}/driver/lib64/common:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="${CANN_HOME}/aarch64-linux/lib64/libjemalloc.so"
# torch 2.10 keeps freed CPU tensor memory resident unless it is purged on every free.
export MIMALLOC_PURGE_DELAY="${MIMALLOC_PURGE_DELAY:-0}"

# ---------------------------------------------------------------------------
# 2. Runtime environment
# ---------------------------------------------------------------------------
# Allocator regime — fixed by user decision, do not change without approval:
# expandable_segments stays; garbage_collection_threshold and
# set_per_process_memory_fraction pool caps are both forbidden. Both were tried
# against the EP1+liger workspace starvation: GC is mutually exclusive with
# expandable_segments (startup crash) or a net regression alone; the cap has no
# threshold that separates the held pool from the working envelope and costs
# +40~124% step time when it fires. The fix route is reducing the transient
# itself (dispatcher ws==1 fast path, chunked liger backward), not reconfiguring
# the allocator.
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True,segment_size_mb:20}"
export TORCH_NPU_DEVICE_CAPABILITY="${TORCH_NPU_DEVICE_CAPABILITY:-9.0}"
# The CANN op wrappers are cached apart from the runs that build them from
# package/cot_patched: the cache is keyed by op name only, so two packages sharing one
# directory would keep rebuilding each other's wrappers.
_TMP_DIR="$(dirname "$(mktemp -u)")"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${_TMP_DIR}/torch_extensions_cann}"
mkdir -p "$TORCH_EXTENSIONS_DIR"
# MULTI_STREAM_MEMORY_REUSE=2 (the cross-stream memory-pool knob of the text runs) breaks the
# CP fused stack: the indexer's workspace allocation then lands on a stream the NPU allocator
# has not registered (EH0012 aclrtAllocatorGetByStream). The reference CP examples do
# not set it. Enable it only explicitly, and only for eager non-CP runs.
if [ -n "${MULTI_STREAM_MEMORY_REUSE:-}" ]; then export MULTI_STREAM_MEMORY_REUSE; fi
# The task queue's deferred launches corrupt the CP fused stack's forward (silent non-finite
# hidden states): the CP metadata build synchronises on the host mid-forward, which the
# queue does not order. One degree does not take that path, so only sequence-parallel runs
# are pinned to the synchronous queue here.
if [ "${SP_SIZE:-1}" -gt 1 ]; then
  export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
else
  export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
fi
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-256}"
export HCCL_CONNECT_TIMEOUT=600
export HCCL_EXEC_TIMEOUT=3600
export HCCL_IF_BASE_PORT=26000
export TORCH_COMPILE=0
export ASCEND_WORK_PATH="${ASCEND_WORK_PATH:-${_TMP_DIR}/ascend_work}"
mkdir -p "$ASCEND_WORK_PATH"

# cann_ops_transformer comes from the CANN installation itself (set_env.sh puts its
# python/site-packages on the path): its wrappers are written against that installation's
# operator libraries. The cached copy under package/cot_patched predates 9.3.0-beta.2 -- its
# compressor backward lacks the enableApe argument the 9.3.0-beta.2 library takes, and the
# name-resolved call then shifts every later argument over (SIGSEGV).
# MindSpeed holds the grouped matmul.
export PYTHONPATH="${REPO_ROOT}:${MINDSPEED_DIR}:${PYTHONPATH:-}"
export XTUNER_NPU_CPU_BIND="${XTUNER_NPU_CPU_BIND:-1}"
export XTUNER_DISABLE_NUMA=0
export TRITON_ALL_BLOCKS_PARALLEL="${TRITON_ALL_BLOCKS_PARALLEL:-1}"
# The flag above is not part of triton's cache key: always recompile, or a shared cache
# hands out binaries built without it.
export TRITON_ALWAYS_COMPILE="${TRITON_ALWAYS_COMPILE:-1}"
export XTUNER_DIST_BACKEND=hccl
export XTUNER_PREFETCH_FACTOR="${XTUNER_PREFETCH_FACTOR:-1}"
export XTUNER_TOKENIZE_WORKERS="${XTUNER_TOKENIZE_WORKERS:-4}"
export XTUNER_PACK_CACHE_DIR="${XTUNER_PACK_CACHE_DIR:-../pack_cache}"
mkdir -p "$XTUNER_PACK_CACHE_DIR"

# ---------------------------------------------------------------------------
# 3. Training settings, read by the config
# ---------------------------------------------------------------------------
export DEEPSEEK_V41_TOKENIZER_PATH="$MODEL_PATH"
export ALPACA_PATH
export WORK_DIR
# EP=2 is the anchor convention: the loss/memory anchors assume it. EP=1 changes the
# expert dispatch (no all-to-all) and shifts the forward bitwise -- never compare an
# EP=1 arm against the anchors.
export EP_SIZE="${EP_SIZE:-2}"
# The memory profile: SP=4 over a 256k packed row, full recompute, the NPU activation
# offload and swapped AdamW states. SP>1 runs the doc-chunk CP fused stack.
export SP_SIZE="${SP_SIZE:-4}"
export INTRA_LAYER_MICRO_BATCH="${INTRA_LAYER_MICRO_BATCH:-1}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-16}"
export SAMPLE_MAX_LENGTH="${SAMPLE_MAX_LENGTH:-262144}"
export PACK_MAX_LENGTH="${PACK_MAX_LENGTH:-262144}"
export TOTAL_STEP="${TOTAL_STEP:-10}"
export LR="${LR:-1e-4}"
export LOSS_MODE="${LOSS_MODE:-liger}"
export LOSS_CHUNK_SIZE="${LOSS_CHUNK_SIZE:-1024}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-1}"
# Full recompute (every layer but the last replays in backward) is the default; this
# profile depends on it. RECOMPUTE_RATIO<1 trades activation memory for step time.
export RECOMPUTE_RATIO="${RECOMPUTE_RATIO:-1.0}"
# The Engram module is ported but not wired to the V4.1 model: the model build rejects a
# config that keeps its layers, so the default must leave it off.
export ENGRAM="${ENGRAM:-0}"
# NPU activation offload (xtuner/v1/utils/activation_offload_npu.py): parks each decoder
# layer's input branch stream in pinned host memory at the no_grad checkpoint forward and
# refills it at the replay entry. On in this profile: it lowers the device peak at a
# neutral step time. The pinned buffer cache grows to about one branch stream
# (hc_mult x hidden_size per token) per layer, twice that here.
export ACT_OFFLOAD_NPU="${ACT_OFFLOAD_NPU:-1}"
export XTUNER_ACTIVATION_OFFLOAD_NPU="${ACT_OFFLOAD_NPU:-0}"
# Fused AdamW (the ``npu_apply_adam_w`` kernel updates each parameter and its two moment
# states in one call) combined with swapped states: ADAMW_FUSED=1 SWAP_OPTIMIZER=1 builds
# the FusedSwapAdamW hybrid -- the moments stay in pinned host memory (SwapAdamW's layout,
# ~6.7 GB less device memory per rank) and round-trip to the device for the fused kernel,
# replacing torch_adam's per-parameter op chain. ADAMW_FUSED=0 SWAP_OPTIMIZER=1 is the
# plain SwapAdamW (torch_adam over the swapped states); SWAP_OPTIMIZER=0 is the
# device-resident FusedAdamW.
export SWAP_OPTIMIZER="${SWAP_OPTIMIZER:-1}"
export ADAMW_FUSED="${ADAMW_FUSED:-1}"
# FSDP2 pre-forward/pre-backward unshard issued with async_op=True (train_engine.py): the
# all-gather allocations happen on the default stream, avoiding inter-stream memory
# fragmentation. Same switch the GLM-53 launch script sets.
export XTUNER_FSDP_UNSHARD_ASYNC_OP="${XTUNER_FSDP_UNSHARD_ASYNC_OP:-1}"
# Keep the loss/log scalar tensors on device through the forward and convert them to
# Python floats in the step-end logging pass (trainer.py), moving the host-device syncs
# out of the launch path. Same switch the GLM-53 launch script sets.
export XTUNER_LOSS_DEFER_ITEM="${XTUNER_LOSS_DEFER_ITEM:-1}"

# ---------------------------------------------------------------------------
# 4. Launch
# ---------------------------------------------------------------------------
MASTER_ADDR=127.0.0.1
MASTER_PORT="${MASTER_PORT:-23657}"
NNODES=1
NRANK=0
NPROC_PER_NODE="$(echo "${ASCEND_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}" | tr ',' '\n' | wc -l | tr -d ' ')"

CONFIG_FILE="examples/v1/config/sft_deepseek_v41.py"
DISTRIBUTED_ARGS="--nproc_per_node ${NPROC_PER_NODE} --nnodes ${NNODES} --node_rank ${NRANK} --master_addr ${MASTER_ADDR} --master_port ${MASTER_PORT}"
RUN_CMD="torchrun ${DISTRIBUTED_ARGS} -m xtuner.v1.train.cli.sft --config ${CONFIG_FILE}"

{
  echo "==================== DeepSeek-V4.1-Flash 30B SFT (${NPROC_PER_NODE} NPU) ===================="
  echo "run_cmd : ${RUN_CMD}"
  echo "run_dir : ${RUN_DIR}"
  echo "log     : ${RUN_DIR}/node_${NRANK}.txt"
  echo "settings: EP=${EP_SIZE} SP=${SP_SIZE} batch=${GLOBAL_BATCH_SIZE} sample=${SAMPLE_MAX_LENGTH} pack=${PACK_MAX_LENGTH} steps=${TOTAL_STEP} lr=${LR} engram=${ENGRAM} qat=${XTUNER_QUANT_LINEAR:-off}"
  echo "versions: $(python -c "import torch, torch_npu; print('torch=' + torch.__version__ + ' torch_npu=' + torch_npu.__version__)" 2>/dev/null)"
  echo "=========================================================================================="
} | tee "${RUN_DIR}/node_${NRANK}.txt"

$RUN_CMD 2>&1 | tee -a "${RUN_DIR}/node_${NRANK}.txt"
