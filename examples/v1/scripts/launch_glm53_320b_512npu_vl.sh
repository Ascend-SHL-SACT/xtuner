#!/usr/bin/bash
# Launch GLM-5.3-Flash (30B, glm5_next_text: KDA + NoPE-DSA + mHC) VL SFT on a
# multi-node NPU (Ascend) cluster (512-NPU / 32-node), KDA/GDN operators via fla_npu.
# Multi-node identity/log layout follows launch_glm52_744b_512npu.sh.
#
#   Model : /intern-delivery-shared/models/GLM-5.3-Flash
#           (full checkpoint: config/tokenizer/processor + safetensors weights)
#   Config: examples/v1/config/sft_glm53_vl.py (reads the GLM5_3_* / VL_* env below)
#   Data  : InternS2 multimodal delivery corpus (DATASET_TYPE=interns2):
#           meta json -> local annotation jsonl shards + petrel S3 media
#           (yidian_ssd via petreloss.conf; petrel_client is a local boto3 shim
#           in /opt/conda/lib/python3.11/site-packages/petrel_client/).
#
# All knobs are env-driven; run history and verification results live in the
# per-task logs dir, not in this file. The scheduler injects NODE_COUNT/NODE_RANK/
# MASTER_ADDR/MASTER_PORT (clusterx injects WORLD_SIZE/RANK/GPUS_PER_NODE instead);
# workload defaults (SAMPLE/PACK=256K, SP64, EP32, mb2);
# override on the cli for a smoke run or a real checkpoint, e.g.
#   SP_SIZE=1 SAMPLE_MAX_LENGTH=4096 PACK_MAX_LENGTH=16384 INTRA_LAYER_MICRO_BATCH=1 \
#     bash launch_glm53_320b_512npu_vl.sh
#   LOAD_FROM="<hf dir holding safetensors shards>" DEBUG_SKIP_SAVE=0 bash launch_glm53_320b_512npu_vl.sh
# LOAD_FROM needs a real weight dir: the default MODEL_PATH above ships full
# safetensors weights, but an empty LOAD_FROM still trains from random init.
set -uo pipefail

# ---------------------------------------------------------------------------
# 0. Paths
# ---------------------------------------------------------------------------
# Resolve this script's real path first: the ROOT_PATH default and the REPO_DIR
# fallback below derive the repo dir from it (and it must happen before the
# `cd "$REPO_DIR"` further down, so a relative "$0" still resolves).
SCRIPT_SELF="$(readlink -f "$0" 2>/dev/null || echo "$0")"
_SCRIPT_REPO_DIR="$(cd "$(dirname "$SCRIPT_SELF")/../../.." && pwd)"

ROOT_PATH="${ROOT_PATH:-${_SCRIPT_REPO_DIR}}"
REPO_DIR_TAG="xtuner-glm53f"
REPO_DIR="${ROOT_PATH}/xtuner/${REPO_DIR_TAG}"
if [ ! -d "$REPO_DIR" ]; then
  REPO_DIR="${_SCRIPT_REPO_DIR}"
fi
MINDSPEED_DIR="${ROOT_PATH}/xtuner/MindSpeed"
MODEL_PATH="${GLM5_3_MODEL_PATH:-${ROOT_PATH}/models/GLM-5.3-Flash}"
ALPACA_PATH="${ROOT_PATH}/datasets/alpaca/alpaca_messages.jsonl"

TORCH_EXT_SHARED="${ROOT_PATH}/xtuner/torch_extensions_cache"
PACK_CACHE="${ROOT_PATH}/xtuner/pack_cache"
mkdir -p "$TORCH_EXT_SHARED" "$PACK_CACHE"

WORK_DIR="${ROOT_PATH}/xtuner/work_dirs/glm53_${REPO_DIR_TAG}_320b_512npu"
RUN_DIR_ROOT="${ROOT_PATH}/xtuner/logs/glm53_${REPO_DIR_TAG}_320b_512npu"
mkdir -p "$WORK_DIR" "${RUN_DIR_ROOT}"

export CACHE_TAG="${CACHE_TAG:-glm53_${REPO_DIR_TAG}_30b}"

cd "$REPO_DIR"

# ---------------------------------------------------------------------------
# 0.5 Multi-node identity (resolved before the RUN_DIR block below). clusterx
# (K8s) injects WORLD_SIZE/RANK/GPUS_PER_NODE; yidian injects NODE_COUNT/
# NODE_RANK/PROC_PER_NODE. Read clusterx first, fall back to yidian, then a
# single-node default. The fallback chain keeps NRANK set on every node (reading
# only NODE_RANK left clusterx NRANK unset -> every node wrote node_0.txt).
# ---------------------------------------------------------------------------
NPROC_PER_NODE="${GPUS_PER_NODE:-${PROC_PER_NODE:-$(echo "${ASCEND_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}" | tr ',' '\n' | wc -l | tr -d ' ')}}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-23663}"
NNODES="${WORLD_SIZE:-${NODE_COUNT:-1}}"
NRANK="${RANK:-${NODE_RANK:-0}}"
export RANK="$NRANK"
export WORLD_SIZE="$NNODES"

# Unified per-task log dir (MASTER_ADDR first-dot suffix), shared across nodes;
# a run_seq counter would race across 32 nodes. plog is split per node (the 16
# ranks of one node share that node's plog dir).
TASK_NAME="${MASTER_ADDR#*.}"
[ "$TASK_NAME" = "$MASTER_ADDR" ] && TASK_NAME="${HOSTNAME:-local}"
RUN_DIR="${RUN_DIR_ROOT}/${TASK_NAME}"
mkdir -p "$RUN_DIR"

export ASCEND_PROCESS_LOG_PATH="${RUN_DIR}/plog/${NRANK}"
mkdir -p "${ASCEND_PROCESS_LOG_PATH}"

# ---------------------------------------------------------------------------
# 0.6 Host telemetry into RUN_DIR (ported from
# interns2/xtuner_huawei/hyf_test/launch_prefetch.sh): /dev/shm baseline +
# 10s shm watcher, host-memory watcher (1s, storm-hunt grade) with per-process
# RSS and process-death ("gone" PID) detection, a kernel-ring-buffer follower
# (dmesg -wT), and an exit-time shm snapshot. One watcher set per node
# (NRANK), all files under the run's shared log dir. Watchers are killed
# and a final shm snapshot taken by the EXIT/INT/TERM trap below.
# ---------------------------------------------------------------------------
SHM_BASE="${RUN_DIR}/shm_baseline_${NRANK}.log"
{
  echo "=== shm baseline @ $(date '+%F %T') NODE_RANK=${NRANK} ==="
  df -h /dev/shm
  echo "--- top20 by size (bytes, name) ---"
  ls -l /dev/shm 2>/dev/null | awk 'NR>1{print $5,$9}' | sort -rn | head -20
  echo "--- prefix histogram (count, prefix) ---"
  ls /dev/shm 2>/dev/null | sed 's/_.*//' | sort | uniq -c
  echo "--- per-prefix total KB ---"
  for pre in $(ls /dev/shm 2>/dev/null | sed 's/_.*//' | sort -u); do
    cnt=$(ls /dev/shm/${pre}* 2>/dev/null | wc -l)
    sz=$(ls -l /dev/shm/${pre}* 2>/dev/null | awk '{sum+=$5}END{print sum/1024}')
    echo "  ${pre}: ${sz}KB (${cnt} files)"
  done
} > "$SHM_BASE" 2>&1

# /dev/shm 10s watcher: catches DataLoader _share_fd_cpu_ / xtuner SharedMemory
# segments blowing up /dev/shm (ENOSPC) before the trainer's own logs show it.
SHM_LOG="${RUN_DIR}/shm_watch_${NRANK}.log"
: > "$SHM_LOG"
( while true; do
    TS=$(date '+%F %T')
    DF=$(df -h /dev/shm | awk 'NR==2{print "size="$2" used="$3" avail="$4" use%="$5}')
    FC=$(ls /dev/shm 2>/dev/null | wc -l)
    TOP3=$(ls -l /dev/shm 2>/dev/null | awk 'NR>1{print $5,$9}' | sort -rn | head -3 | awk '{printf "%dKB:%s,",$1/1024,$2}' | sed 's/,$//')
    PRE=$(ls /dev/shm 2>/dev/null | sed 's/_.*//' | sort | uniq -c | awk '{printf "%s=%s,",$2,$1}' | sed 's/,$//')
    echo "${TS} ${DF} files=${FC} | top3[${TOP3}] | prefix[${PRE}]" >> "$SHM_LOG"
    sleep 10
  done ) &
SHM_PID=$!

# Host-memory 10s watcher. Fields:
#   avail(MemAvailable)          -- host pressure headroom (->0 is pressure, not death)
#   anon(AnonPages)              -- real process footprint (heap/stack, unreclaimable)
#   reclaim(Cached+SReclaimable) -- kernel-reclaimable reserve (->0 = OOM edge)
#   mlocked                      -- whole-host pinned (mlock/pinned-alloc) accumulation
#   unreclaim(SUnreclaim)        -- non-reclaimable slab
#   procs: >800MB-RSS pids pid<ppid>(stat)=rssMB comm -- rank-level attribution
#   gone : pids present last tick, absent now -- process-death events (OOM signal,
#          stronger than avail->0; carries PID + timestamp)
# mem_watch_${NRANK}.log and node_${NRANK}.txt share wall-clock timestamps, so
# swap-optimizer/dataloader phases in the node log join onto these samples.
# Interval is 1s (storm-hunt: job-131's multi-second collective stalls need
# second-grade host telemetry; /proc/meminfo read is us-scale and the full ps
# table costs tens of ms -- <1% of one core). Override with MEM_WATCH_INTERVAL.
MEM_WATCH_INTERVAL="${MEM_WATCH_INTERVAL:-10}"
MEM_LOG="${RUN_DIR}/mem_watch_${NRANK}.log"
: > "$MEM_LOG"
( PREV=""; while true; do
    TS=$(date '+%F %T')
    MEMINFO=$(awk '/^MemAvailable/{a=$2}/^AnonPages/{ap=$2}/^Cached/{c=$2}/^SReclaimable/{sr=$2}/^Mlocked/{m=$2}/^SUnreclaim/{u=$2}END{printf "avail=%dMB anon=%dMB reclaim=%dMB mlocked=%dMB unreclaim=%dMB",a/1024,ap/1024,(c+sr)/1024,m/1024,u/1024}' /proc/meminfo)
    PROCS=$(ps -eo pid,ppid,stat,rss,comm --sort=-rss 2>/dev/null | awk 'NR>1 && $4>819200{printf "p%s<%s>(%s)=%dMB %s,",$1,$2,$3,$4/1024,$5}')
    GONE=""; [ -n "$PREV" ] && for p in $(echo "$PREV" | grep -oE 'p[0-9]+' | tr -d 'p'); do echo "$PROCS" | grep -q "p${p}<" || GONE="${GONE}p${p}, "; done
    echo "${TS} ${MEMINFO} | procs: ${PROCS%,} | gone: ${GONE%,}" >> "$MEM_LOG"
    PREV="$PROCS"
    sleep "${MEM_WATCH_INTERVAL}"
  done ) &
MEM_PID=$!

# Kernel-ring-buffer follower (storm-hunt, job-131): a freeze originator usually
# announces itself in dmesg (memory-pressure warnings, NIC/driver resets, ECC,
# hung-task). dmesg -wT is a passive read of the kernel ring buffer -- idle cost
# is zero and it only writes when the kernel logs something. Same cadence rules
# as the watchers: killed by the EXIT/INT/TERM trap.
DMESG_LOG="${RUN_DIR}/dmesg_${NRANK}.log"
: > "$DMESG_LOG"
( dmesg -wT >> "$DMESG_LOG" 2>&1 ) &
DMESG_PID=$!

# 60s periodic full-state snapshot (SIGKILL-proof autopsy). The exit-trap snapshot
# never runs when the platform watchdog SIGKILLs the pod (job-171/172: 21 minutes
# pinned at avail=0 by the monster-sample loading wave, then killed -- no exit
# snapshot, and the individual watcher logs alone don't join mem+shm+dmesg+progress
# into one timeline). Every 60s this appends one self-contained block -- shm state,
# host meminfo, top-10 RSS processes, dmesg tail, and the trainer's last step line --
# so a hard death loses at most 60s of state and the last block IS the death scene.
SNAP_LOG="${RUN_DIR}/watch_snap_${NRANK}.log"
: > "$SNAP_LOG"
( while true; do
    {
      echo "=== snap @ $(date '+%F %T') NODE_RANK=${NRANK} ==="
      df -h /dev/shm | tail -1
      ls -l /dev/shm 2>/dev/null | awk 'NR>1{print $5,$9}' | sort -rn | head -5 | awk '{printf "  shm %dKB %s\n",$1/1024,$2}'
      awk '/^MemAvailable/{a=$2}/^AnonPages/{ap=$2}/^Cached/{c=$2}END{printf "  mem avail=%dMB anon=%dMB cached=%dMB\n",a/1024,ap/1024,c/1024}' /proc/meminfo
      ps -eo pid,stat,rss,comm --sort=-rss 2>/dev/null | awk 'NR>1 && NR<=6{printf "  p%s(%s)=%dMB %s\n",$1,$2,$3/1024,$4}'
      dmesg -T 2>/dev/null | tail -3 | sed 's/^/  dmesg: /'
      [ -f "${RUN_DIR}/node_${NRANK}.txt" ] && tail -1 "${RUN_DIR}/node_${NRANK}.txt" | tr -d '\r' | cut -c1-160 | sed 's/^/  last: /'
    } >> "$SNAP_LOG" 2>&1
    sleep 60
  done ) &
SNAP_PID=$!

# Exit-time shm snapshot: last on-disk state before the process tree leaves.
# torch_* segments are reclaimed by torch's resource_tracker on exit; wnsm_/psm_*
# (xtuner SharedMemory, resource_tracker disabled in misc.py) persist -- orphan
# segments are visible here.
_shm_exit_snapshot() {
  {
    echo "=== shm @ exit $(date '+%F %T') NODE_RANK=${NRANK} ==="
    df -h /dev/shm
    echo "--- top30 by size (bytes, name) ---"
    ls -l /dev/shm 2>/dev/null | awk 'NR>1{print $5,$9}' | sort -rn | head -30
    echo "--- prefix histogram (count, prefix) ---"
    ls /dev/shm 2>/dev/null | sed 's/_.*//' | sort | uniq -c
  } > "${RUN_DIR}/shm_exit_${NRANK}.log" 2>&1
  kill $SHM_PID $MEM_PID $DMESG_PID $SNAP_PID 2>/dev/null
}
trap _shm_exit_snapshot EXIT INT TERM

if [ "$NRANK" = "0" ]; then
  cp "$SCRIPT_SELF" "${RUN_DIR}/"
  # The run's exact code identity: local commit + working-tree drift summary, written
  # as a comment header into repo.diff so every diff snapshot self-describes which
  # commit it was taken against (the 12-04 归因战役里 161 的 HEAD 无法回溯的教训).
  _GIT_HEAD=$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo "unknown")
  _GIT_HEAD_DESC=$(git -C "$REPO_DIR" log -1 --format="%h %ci %s" 2>/dev/null || echo "unknown")
  _GIT_DIRTY=$(git -C "$REPO_DIR" status --porcelain 2>/dev/null | wc -l)
  {
    echo "# local HEAD: ${_GIT_HEAD}"
    echo "# HEAD desc : ${_GIT_HEAD_DESC}"
    echo "# dirty files: ${_GIT_DIRTY} (see the diff below; untracked sources in untracked_src.tgz)"
    git -C "$REPO_DIR" diff HEAD 2>&1
  } > "${RUN_DIR}/repo.diff"
  # git diff cannot see untracked files (the KDA model dir xtuner/v1/model/moe/glm53/
  # is not committed yet), so their content is missing from repo.diff. Snapshot the
  # untracked sources under xtuner/ and tests/ so the per-run code state stays
  # reconstructible from the run dir.
  mapfile -t _UNTRACKED_SRC < <(git -C "$REPO_DIR" ls-files --others --exclude-standard -- xtuner tests)
  if [ "${#_UNTRACKED_SRC[@]}" -gt 0 ]; then
    tar -C "$REPO_DIR" -czf "${RUN_DIR}/untracked_src.tgz" "${_UNTRACKED_SRC[@]}"
  fi
fi

# ---------------------------------------------------------------------------
# 1. CANN + driver libs  (MUST be sourced before importing xtuner.v1)
# ---------------------------------------------------------------------------
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="/usr/local/Ascend/ascend-toolkit/latest/arm64-linux/lib64/libjemalloc.so"
export MIMALLOC_PURGE_DELAY="${MIMALLOC_PURGE_DELAY:-0}"

export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:-${ASCEND_OPP_PATH}/vendors/custom_transformer}"
export LD_LIBRARY_PATH="${ASCEND_OPP_PATH}/vendors/custom_transformer/op_api/lib:${LD_LIBRARY_PATH:-}"

bash "${ROOT_PATH}/xtuner/package/install_fla_npu.sh"

# transformers stack: the cluster image ships an older transformers without the
# glm5_next module -- xtuner.v1.datasets imports transformers.models.glm5_next at
# import time, so every rank dies with ModuleNotFoundError before torch even
# initializes. Install the exact stack proven on the 16-NPU box; transformers
# 5.17.0 declares tokenizers>=0.23.1,<0.24, huggingface-hub>=1.5, safetensors>=0.8,
# and an image old enough to lack glm5_next predates those floors too. Guarded like
# the fla_npu wheel: a node that already matches skips the pip round-trip.
TF_WHEEL_DIR="${TF_WHEEL_DIR:-${ROOT_PATH}/xtuner/package}"
_tf_stack=( \
  "transformers-5.17.0-py3-none-any.whl" \
    "transformers:5.17.0" \
  "tokenizers-0.23.2-cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl" \
    "tokenizers:0.23.2" \
  "huggingface_hub-1.24.0-py3-none-any.whl" \
    "huggingface_hub:1.24.0" \
  "safetensors-0.8.0-cp310-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl" \
    "safetensors:0.8.0" )
for (( _tfi=0; _tfi<${#_tf_stack[@]}; _tfi+=2 )); do
  _tf_whl="${_tf_stack[_tfi]}"; _tf_pkg="${_tf_stack[_tfi+1]%%:*}"; _tf_req="${_tf_stack[_tfi+1]##*:}"
  _tf_ver="$(python -c "import importlib.metadata as md; print(md.version('${_tf_pkg}'))" 2>/dev/null || true)"
  if [ "${_tf_ver}" != "${_tf_req}" ]; then
    echo "[transformers] ${_tf_pkg} installed=${_tf_ver:-none} != required=${_tf_req}; installing ${TF_WHEEL_DIR}/${_tf_whl}"
    python -m pip install --no-deps "${TF_WHEEL_DIR}/${_tf_whl}" \
      || { echo "FATAL: ${_tf_whl} install failed -- see the pip error above" >&2; exit 1; }
  fi
done
unset _tf_stack _tfi _tf_whl _tf_pkg _tf_req _tf_ver TF_WHEEL_DIR

FLA_NPU_PKG="$(python -c 'import fla_npu, os; print(os.path.dirname(fla_npu.__file__))')" \
  || { echo "FATAL: fla_npu is not importable in /opt/conda python" >&2; exit 1; }
export ASCEND_CUSTOM_OPP_PATH="${FLA_NPU_PKG}/opp/vendors/fla_npu_transformer:${FLA_NPU_PKG}/opp/vendors:${ASCEND_CUSTOM_OPP_PATH}"

# ---------------------------------------------------------------------------
# 2. Runtime deps. The cluster image ships tilelang + the xtuner runtime deps
#    (loguru, cyclopts, mmengine, cv2, imageio, tensorboard); the pre-launch
#    import check in section 6 aborts cleanly if any is missing on a stale image.
#    EXCEPTION: ray-2.10 on the image lacks ActorProxy -> breaks the xtuner.v1.rl
#    import chain; install ray-2.56.1 from the shared patch wheel (--no-deps; SFT
#    does not use the ray runtime).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 3. NPU / HCCL tuning  (cluster values from launch_intern_s2.sh)
# ---------------------------------------------------------------------------
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True,segment_size_mb:20"
export PYTHONFAULTHANDLER="${PYTHONFAULTHANDLER:-0}"
export TORCH_NPU_DEVICE_CAPABILITY="${TORCH_NPU_DEVICE_CAPABILITY:-9.0}"
export TORCH_SHOW_CPP_STACKTRACES="${TORCH_SHOW_CPP_STACKTRACES:-0}"
export TORCH_EXTENSIONS_DIR="/dev/shm/torch_extensions"
mkdir -p "$TORCH_EXTENSIONS_DIR"
if [ -f "$TORCH_EXT_SHARED/grouped_matmul/grouped_matmul.so" ]; then
  cp -rf "$TORCH_EXT_SHARED/grouped_matmul" "$TORCH_EXTENSIONS_DIR/" 2>/dev/null || true
fi
export MULTI_STREAM_MEMORY_REUSE="${MULTI_STREAM_MEMORY_REUSE:-2}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export HCCL_RDMA_TC=132
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-256}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1200}"
export HCCL_EXEC_TIMEOUT=3600
export HCCL_OP_RETRY_ENABLE="${HCCL_OP_RETRY_ENABLE:-L1:1,L2:1}"
export HCCL_OP_RETRY_PARAMS="${HCCL_OP_RETRY_PARAMS:-MaxCnt:3,HoldTime:5000,IntervalTime:1000}"
export HCCL_IF_BASE_PORT=28000
export TORCH_HCCL_ZERO_COPY="${TORCH_HCCL_ZERO_COPY:-0}"
export TORCH_COMPILE=0
export GLOO_SOCKET_IFNAME=eth0
export ASCEND_WORK_PATH=/tmp

# Best-effort network backlog tweaks for the 512-rank rendezvous storm (ignore if not permitted).
sysctl -w net.ipv4.tcp_max_syn_backlog=65536 2>/dev/null || true
sysctl -w net.core.somaxconn=65536 2>/dev/null || true

# ---------------------------------------------------------------------------
# 4. xtuner runtime env  (stack-level, model-agnostic)
# ---------------------------------------------------------------------------
export PYTHONPATH="${REPO_DIR}:${MINDSPEED_DIR}:${PYTHONPATH:-}"
export XTUNER_NPU_CPU_BIND="${XTUNER_NPU_CPU_BIND:-1}"
export XTUNER_DISABLE_NUMA="${XTUNER_DISABLE_NUMA:-0}"
export TRITON_ALL_BLOCKS_PARALLEL="${TRITON_ALL_BLOCKS_PARALLEL:-1}"
export TRITON_ALWAYS_COMPILE="${TRITON_ALWAYS_COMPILE:-1}"
if [ -z "${TORCH_LOGS:-}" ]; then
    unset TORCH_LOGS
fi
export MOE_AIV="${MOE_AIV:-1}"
export XTUNER_USE_FA3="${XTUNER_USE_FA3:-1}"
export XTUNER_DIST_BACKEND="${XTUNER_DIST_BACKEND:-hccl}"
export DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-1}"
export XTUNER_PREFETCH_FACTOR="${XTUNER_PREFETCH_FACTOR:-1}"
export XTUNER_TOKENIZE_WORKERS="${XTUNER_TOKENIZE_WORKERS:-8}"
export XTUNER_PACK_CACHE_DIR="$PACK_CACHE"
export XTUNER_DATASET_BLOB_GETITEM_MAX_MB="${XTUNER_DATASET_BLOB_GETITEM_MAX_MB:-64}"

# ---------------------------------------------------------------------------
# 5. GLM-5.3-Flash VL SFT config env  (consumed by sft_glm53_vl.py)
# ---------------------------------------------------------------------------
export GLM5_3_MODEL_PATH="$MODEL_PATH"
export ALPACA_PATH="$ALPACA_PATH"
export DATASET_TYPE="${DATASET_TYPE:-interns2}"
export DATASET_SAMPLE_RATIO="${DATASET_SAMPLE_RATIO:-1}"
export INTERNNS2_META_PATH="${INTERNNS2_META_PATH:-${ROOT_PATH}/interns2/verify/interns2/meta_data/interns2_cpt_20260606.json}"
export INTERNNS2_OSS_CONF="${INTERNNS2_OSS_CONF:-${ROOT_PATH}/petreloss.conf}"
export INTERNNS2_MAX_DATASETS="${INTERNNS2_MAX_DATASETS:-16}"
export WORK_DIR

export LOAD_FROM="${LOAD_FROM-}"
export DEBUG_SKIP_SAVE="${DEBUG_SKIP_SAVE-1}"
export CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-10}"

export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
export SAMPLE_MAX_LENGTH="${SAMPLE_MAX_LENGTH:-$((1024 * 512))}"
export PACK_MAX_LENGTH="${PACK_MAX_LENGTH:-$((1024 * 512))}"
export VL_MAX_PIXELS="${VL_MAX_PIXELS:-4096}"
export XTUNER_DEVICE_MESH="${XTUNER_DEVICE_MESH:-1}"
export EP_SIZE="${EP_SIZE:-32}"
export SP_SIZE="${SP_SIZE:-32}"

export LR="${LR:-1e-6}"
export LR_MIN="${LR_MIN:-1e-7}"

export XTUNER_GC_ENABLE="${XTUNER_GC_ENABLE:-1}"
export LOSS_MODE="${LOSS_MODE:-liger}"
export LOSS_CHUNK_SIZE=2048
export LOSS_REDUCTION="${LOSS_REDUCTION:-token}"
export XTUNER_LIGER_CHUNK_FWD="${XTUNER_LIGER_CHUNK_FWD:-1}"
export XTUNER_LIGER_CHUNK_FWD_LIMIT="${XTUNER_LIGER_CHUNK_FWD_LIMIT:-2048}"

export TOTAL_STEP="${TOTAL_STEP:-6}"

export DISPATCHER="${DISPATCHER:-all2all}"

export CPU_OFFLOAD="${CPU_OFFLOAD:-0}"
export RECOMPUTE_RATIO="${RECOMPUTE_RATIO:-1.0}"
export XTUNER_ACTIVATION_OFFLOAD=0
export XTUNER_ACTIVATION_OFFLOAD_NPU="${XTUNER_ACTIVATION_OFFLOAD_NPU:-1}"
export XTUNER_ACT_OFFLOAD_FIRST_LAYER="${XTUNER_ACT_OFFLOAD_FIRST_LAYER:-0}"

export XTUNER_KDA_BACKEND="${XTUNER_KDA_BACKEND:-npu}"
export XTUNER_NPU_FUSED_GATED_NORM="${XTUNER_NPU_FUSED_GATED_NORM:-1}"
export XTUNER_KDA_VARLEN="${XTUNER_KDA_VARLEN:-1}"
export XTUNER_KDA_PINNED_H2D="${XTUNER_KDA_PINNED_H2D:-0}"
export XTUNER_NPU_CONV_BWD="${XTUNER_NPU_CONV_BWD:-fla_npu}"
export XTUNER_KDA_SP_A2A_ASYNC="${XTUNER_KDA_SP_A2A_ASYNC:-1}"
export XTUNER_KDA_SP_A2A_DEFER="${XTUNER_KDA_SP_A2A_DEFER:-1}"
export XTUNER_KDA_CU_HOST_LIST="${XTUNER_KDA_CU_HOST_LIST:-1}"
export XTUNER_KDA_PARAM_CACHE="${XTUNER_KDA_PARAM_CACHE:-1}"
export XTUNER_MHC_COMBINE_BACKEND="${XTUNER_MHC_COMBINE_BACKEND:-triton}"
export XTUNER_MHC_COLLAPSE_FUSED="${XTUNER_MHC_COLLAPSE_FUSED:-1}"
export XTUNER_MHC_NORM_LINEAR_FUSED="${XTUNER_MHC_NORM_LINEAR_FUSED:-1}"
export XTUNER_MHC_SINKHORN_FUSED="${XTUNER_MHC_SINKHORN_FUSED:-1}"
export XTUNER_MHC_NORM_LINEAR_SPLIT="${XTUNER_MHC_NORM_LINEAR_SPLIT:-1}"
export XTUNER_MHC_POST_FUSED="${XTUNER_MHC_POST_FUSED:-1}"
export XTUNER_MOE_FLAT_MESH_CACHE="${XTUNER_MOE_FLAT_MESH_CACHE:-1}"
export XTUNER_MOE_META_A2A_ASYNC="${XTUNER_MOE_META_A2A_ASYNC:-1}"
export XTUNER_SPARSE_MLA_POOL_INDEX_CACHE="${XTUNER_SPARSE_MLA_POOL_INDEX_CACHE:-1}"
export XTUNER_GLM53_KPOOL_BATCHED_SCORE="${XTUNER_GLM53_KPOOL_BATCHED_SCORE:-1}"
export XTUNER_KPOOL_SCORE_ROW_CHUNK="${XTUNER_KPOOL_SCORE_ROW_CHUNK:-1024}"
export XTUNER_KPOOL_CAUSAL_CROP="${XTUNER_KPOOL_CAUSAL_CROP:-1}"
export XTUNER_KPOOL_INDEXER_BACKEND="${XTUNER_KPOOL_INDEXER_BACKEND:-aclnn_v2}"


export XTUNER_SFA_GRAD_ROW_CHUNK="${XTUNER_SFA_GRAD_ROW_CHUNK:-4096}"
export XTUNER_SFA_GRAD_OFFLOAD_MIN_KV="${XTUNER_SFA_GRAD_OFFLOAD_MIN_KV:-131072}"
export XTUNER_VIT_FUSED_NORM="${XTUNER_VIT_FUSED_NORM:-1}"
export XTUNER_VIT_FUSED_ROTARY="${XTUNER_VIT_FUSED_ROTARY:-1}"
export XTUNER_VIT_SKIP_RECOMPUTE_ATTN="${XTUNER_VIT_SKIP_RECOMPUTE_ATTN:-1}"
export XTUNER_SFA_SKIP_RECOMPUTE="${XTUNER_SFA_SKIP_RECOMPUTE:-0}"
export XTUNER_SFA_STASH_OFFLOAD="${XTUNER_SFA_STASH_OFFLOAD:-0}"

export SPARSE_MLA_BACKEND="${SPARSE_MLA_BACKEND:-torch_npu}"
export INDEXER_BACKEND="${INDEXER_BACKEND:-torch_npu}"
export XTUNER_INDEXER_BALANCE_SP="${XTUNER_INDEXER_BALANCE_SP:-1}"
export XTUNER_INDEXER_SP_WORK_RATIO="${XTUNER_INDEXER_SP_WORK_RATIO:-}"
export XTUNER_MLA_SPLIT_QUERY="${XTUNER_MLA_SPLIT_QUERY:-1}"
export XTUNER_DSA_TOPK_OFFLOAD=0
export XTUNER_DSA_TOPK_OFFLOAD_NPU="${XTUNER_DSA_TOPK_OFFLOAD_NPU:-1}"
export XTUNER_SP_MLA_OFFLOAD="${XTUNER_SP_MLA_OFFLOAD:-1}"

export SWAP_OPTIMIZER=1
export OPTIMIZER="${OPTIMIZER:-muon}"
export MUON_SWAP_OPTIMIZER="${MUON_SWAP_OPTIMIZER:-1}"
export XTUNER_MUON_REMAINDER_STRATEGY="${XTUNER_MUON_REMAINDER_STRATEGY:-pad_all2all}"

export XTUNER_SWAP_BF16_STATE="${XTUNER_SWAP_BF16_STATE:-0}"
export XTUNER_SWAP_D2H_OVERLAP=1
export XTUNER_SWAP_OVERLAP_NCHUNKS=16

export STRICT_LOAD="${STRICT_LOAD:-1}"

export XTUNER_FSDP_UNSHARD_ASYNC_OP="${XTUNER_FSDP_UNSHARD_ASYNC_OP:-1}"
export XTUNER_FSDP_BACKWARD_PREFETCH_OFFSET="${XTUNER_FSDP_BACKWARD_PREFETCH_OFFSET:-0}"
export XTUNER_FSDP_FUSE_K="${XTUNER_FSDP_FUSE_K:-1}"
export XTUNER_FSDP_GRAD_OFFLOAD="${XTUNER_FSDP_GRAD_OFFLOAD:-0}"
export XTUNER_FSDP_GRAD_OFFLOAD_BUDGET_GIB="${XTUNER_FSDP_GRAD_OFFLOAD_BUDGET_GIB:-3}"


export INTRA_LAYER_MICRO_BATCH="${INTRA_LAYER_MICRO_BATCH:-1}"
export XTUNER_MOE_FUSED_A2A_GMM="${XTUNER_MOE_FUSED_A2A_GMM:-1}"
export XTUNER_MOE_SHARED_OVERLAP="${XTUNER_MOE_SHARED_OVERLAP:-0}"
export MOE_ROUTER_COMPUTE_DTYPE="${MOE_ROUTER_COMPUTE_DTYPE:-native}"
export XTUNER_LOSS_DEFER_ITEM="${XTUNER_LOSS_DEFER_ITEM:-1}"
export XTUNER_MTP_ROLL_VECTORIZED="${XTUNER_MTP_ROLL_VECTORIZED:-1}"
export XTUNER_MTP_HALO="${XTUNER_MTP_HALO:-1}"

export XTUNER_NPU_PROFILE_V2_ENABLE=1
export PROFILE_TIME="${PROFILE_TIME:-1}"
export PROFILE_STEP="${PROFILE_STEP:-6}"
export XTUNER_PROFILE_LEVEL="${XTUNER_PROFILE_LEVEL:-level1}"
export XTUNER_PROFILE_WITH_MEMORY="${XTUNER_PROFILE_WITH_MEMORY:-1}"
export XTUNER_PROFILE_RECORD_SHAPES="${XTUNER_PROFILE_RECORD_SHAPES:-1}"
export XTUNER_PROFILE_WITH_CPU="${XTUNER_PROFILE_WITH_CPU:-1}"
export XTUNER_PROFILE_WITH_STACK="${XTUNER_PROFILE_WITH_STACK:-1}"
export XTUNER_PROFILE_DATA_SIMPLIFICATION="${XTUNER_PROFILE_DATA_SIMPLIFICATION:-1}"
export XTUNER_PROFILE_AIC_METRICS="${XTUNER_PROFILE_AIC_METRICS:-PipeUtilization}"
export XTUNER_PROFILE_ANALYSE_FLAG="${XTUNER_PROFILE_ANALYSE_FLAG:-0}"
export XTUNER_PROFILE_RANKS="${XTUNER_PROFILE_RANKS:-0,8,16,32}"

export PROFILE_MEMORY="${PROFILE_MEMORY:-0}"
export XTUNER_PROFILE_ENABLE=1
export XTUNER_PROFILE_TYPE="${XTUNER_PROFILE_TYPE:-static}"

PROFILER_CONFIG_JSON="${RUN_DIR}/profiler_config.json"
cat > "$PROFILER_CONFIG_JSON" <<'PROFILER_JSON'
{
  "async_mode": false,
  "with_modules": false,
  "with_flops": false,
  "export_memory_timeline": false,
  "metadata": {
    "framework": "xtuner",
    "model": "glm5.3-flash-30b",
    "scenario": "512npu",
    "profile": "comm-overlap-minimal"
  },
  "experimental_config": {
    "profiler_level": "Level1",
    "aic_metrics": "PipeUtilization",
    "l2_cache": false,
    "msprof_tx": false,
    "mstx": false,
    "data_simplification": true,
    "record_op_args": false,
    "op_attr": false,
    "gc_detect_threshold": 1.0,
    "export_type": ["text", "db"],
    "host_sys": [],
    "mstx_domain_include": [],
    "mstx_domain_exclude": [],
    "sys_io": false,
    "sys_interconnection": false
  }
}
PROFILER_JSON
export XTUNER_PROFILE_DYNAMIC_CONFIG_PATH="$PROFILER_CONFIG_JSON"



# ---------------------------------------------------------------------------
# 6. Launch (multi-node identity was resolved in section 0.5)
# ---------------------------------------------------------------------------

CONFIG_FILE="examples/v1/config/sft_glm53_vl.py"
DISTRIBUTED_ARGS="--nproc_per_node ${NPROC_PER_NODE} --nnodes ${NNODES} --node_rank ${NRANK} --master_addr ${MASTER_ADDR} --master_port ${MASTER_PORT}"
RUN_CMD="torchrun ${DISTRIBUTED_ARGS} -m xtuner.v1.train.cli.sft --config ${CONFIG_FILE}"

: > "${RUN_DIR}/node_${NRANK}.txt"
{
  echo "==================== LAUNCH GLM-5.3-Flash VL SFT (${NNODES}x${NPROC_PER_NODE} NPU, EP_SIZE=${EP_SIZE}, SP_SIZE=${SP_SIZE}, KDA=${XTUNER_KDA_BACKEND}, DSA=${SPARSE_MLA_BACKEND}, IDX=${INDEXER_BACKEND}) ===================="
  echo "run_cmd : ${RUN_CMD}"
  echo "work_dir: ${WORK_DIR}"
  echo "task    : ${TASK_NAME}  (run_dir: ${RUN_DIR})"
  echo "log     : ${RUN_DIR}/node_${NRANK}.txt"
  echo "telemetry: ${RUN_DIR}/watch_snap_${NRANK}.log (60s full-state snapshot, SIGKILL-proof) / mem_watch_${NRANK}.log (host mem+procs+gone, ${MEM_WATCH_INTERVAL:-1}s) / shm_watch_${NRANK}.log / shm_baseline_${NRANK}.log / shm_exit_${NRANK}.log / dmesg_${NRANK}.log (kernel ring follower)"
  echo "purpose : debug-train GLM-5.3-Flash (KDA via fla_npu, kpool-indexed NoPE DSA, mHC streams, random init)"
  echo "[lever envs] EP=${EP_SIZE} SP=${SP_SIZE} IMB=${INTRA_LAYER_MICRO_BATCH} SAMPLE_MAX_LENGTH=${SAMPLE_MAX_LENGTH} PACK_MAX_LENGTH=${PACK_MAX_LENGTH} FUSED_A2A_GMM=${XTUNER_MOE_FUSED_A2A_GMM} SHARED_OVERLAP=${XTUNER_MOE_SHARED_OVERLAP} MTP_ROLL_VECTORIZED=${XTUNER_MTP_ROLL_VECTORIZED}"
  echo "[kda envs] FUSED_GATED_NORM=${XTUNER_NPU_FUSED_GATED_NORM:-} VARLEN=${XTUNER_KDA_VARLEN:-} PINNED_H2D=${XTUNER_KDA_PINNED_H2D:-} CONV_BWD=${XTUNER_NPU_CONV_BWD:-} SP_A2A_ASYNC=${XTUNER_KDA_SP_A2A_ASYNC:-} TRITON_ALL_BLOCKS_PARALLEL=${TRITON_ALL_BLOCKS_PARALLEL:-} TRITON_ALWAYS_COMPILE=${TRITON_ALWAYS_COMPILE:-}"
  # 2026-12-05 — 环境三件套落盘：镜像名 / CANN / torch。宿主内存台阶的归因曾靠镜像轮换史
  # （torch291→torch210）钉死；每个 run 的 node_*.txt 自带这三个事实，归因不再依赖集群监控
  # 与 submit 脚本快照。版本从进程内读（python -c），镜像名优先取 SSP 注入的环境变量。
    echo "[image] $(python -c "import sys; print('python='+sys.version.split()[0])" 2>/dev/null || echo "python=unknown")"
  echo "[image] $(python -c "import torch; print('torch='+torch.__version__)" 2>/dev/null || echo "torch=unknown")"
  echo "[image] $(python -c "import torch_npu; print('torch_npu='+torch_npu.__version__)" 2>/dev/null || echo "torch_npu=unknown")"
  echo "[image] $(python -c "import os; print('cann='+(os.environ.get('ASCEND_HOME_PATH') or '/usr/local/Ascend/ascend-toolkit/latest').split('/')[-1])" 2>/dev/null || echo "cann=unknown")"
  echo "[image] $(python - <<'PYCANN' 2>/dev/null
import glob

for info in glob.glob("/usr/local/Ascend/ascend-toolkit/latest/*/ascend_toolkit_install.info"):
    for line in open(info):
        if line.startswith("version="):
            print("cann_pkg=" + line.strip().split("=", 1)[1])
            raise SystemExit
print("cann_pkg=unknown")
PYCANN
)"
  echo "============================================================================================================================"
} | tee -a "${RUN_DIR}/node_${NRANK}.txt"
if [ "${MC2_STORM90_VENDOR:-1}" = "1" ]; then
  [ -d "${MC2_STORM90_VENDOR_DIR}" ] && echo "[mc2-vendor] storm90 ACTIVE on this node" | tee -a "${RUN_DIR}/node_${NRANK}.txt" || echo "[mc2-vendor] storm90 NOT installed" | tee -a "${RUN_DIR}/node_${NRANK}.txt"
fi
echo "[profiler_config.json] full-capability config written to $PROFILER_CONFIG_JSON" \
  | tee -a "${RUN_DIR}/node_${NRANK}.txt"

python -c "import fla_npu; print('fla_npu import OK')" 2>&1 | tail -2 | tee -a "${RUN_DIR}/node_${NRANK}.txt" \
  || { echo "FATAL: fla_npu import check failed -- see the error above" | tee -a "${RUN_DIR}/node_${NRANK}.txt"; exit 1; }

python -c "import cv2,tilelang,loguru,mmengine,imageio,tensorboard,cyclopts; print('pre-launch imports OK')" 2>&1 | tee -a "${RUN_DIR}/node_${NRANK}.txt" \
  || { echo "FATAL: pre-launch import check failed -- see the error above" | tee -a "${RUN_DIR}/node_${NRANK}.txt"; exit 1; }

# Env recovery (idempotent, offline from package/glm53vl/): boto3 + petrel_client
# shim wheel + /mnt symlink; every node installs its own copies before torchrun
# (the cluster image lacks boto3/petrel_client).
bash ${ROOT_PATH}/xtuner/shell/${REPO_DIR_TAG}/restore_post_reboot_env.sh 2>&1 \
  | tee -a "${RUN_DIR}/node_${NRANK}.txt" \
  || { echo "FATAL: env recovery (restore_post_reboot_env.sh) failed -- see above" | tee -a "${RUN_DIR}/node_${NRANK}.txt"; exit 1; }

if [ "${DATASET_TYPE:-}" = "interns2" ]; then
  python - "${INTERNNS2_META_PATH}" "${INTERNNS2_OSS_CONF}" <<'VL_PRECHECK' 2>&1 | tail -3 | tee -a "${RUN_DIR}/node_${NRANK}.txt" \
    || { echo "FATAL: InternS2 VL precheck failed (petrel/S3 unreachable?) -- see above" | tee -a "${RUN_DIR}/node_${NRANK}.txt"; exit 1; }
import glob, io, json, os, sys
from PIL import Image
from xtuner.v1.utils.oss_utils import get_oss_backend
meta_path, conf_path = sys.argv[1], sys.argv[2]
meta = json.load(open(meta_path))
ds = next(d for d in meta.values() if not d.get("text_pretrain"))
client = get_oss_backend("petrel", conf_path=conf_path)
shard = sorted(glob.glob(os.path.join(ds["annotation"], "*.jsonl")))[0]
row = json.loads(next(open(shard)))
url = next(p["image"]["url"] for m in row["messages"] if isinstance(m["content"], list)
           for p in m["content"] if p.get("type") == "image")
img = Image.open(io.BytesIO(client.get(ds["media_root"] + url)))
print(f"VL precheck OK: S3 image fetched {img.size} from {ds['media_root'][:60]}...")
VL_PRECHECK
fi

# --- Fail-fast guard: torchrun static-rendezvous DNS deadlock ---
# torchrun static mode (--master-addr/--node-rank, no --rdzv-endpoint) has no rendezvous
# timeout that getaddrinfo honors: if the scheduler's headless-service DNS for MASTER_ADDR
# is not registered, every node spins on getaddrinfo forever and the job never self-exits.
# This pre-flight resolves MASTER_ADDR with a bounded retry and exits non-zero BEFORE
# torchrun so the run fails fast instead of hanging the cluster.
if [ "${XTUNER_RDZV_DNS_CHECK:-1}" = "1" ]; then
  _dns_t0=$(date +%s)
  _dns_dl=$(( _dns_t0 + ${XTUNER_RDZV_DNS_TIMEOUT:-180} ))
  _dns_ok=0
  while [ "$(date +%s)" -lt "$_dns_dl" ]; do
    if python -c "import socket,sys; socket.getaddrinfo(sys.argv[1], None)" "$MASTER_ADDR" >/dev/null 2>&1; then
      _dns_ok=1
      break
    fi
    sleep 5
  done
  if [ "$_dns_ok" -ne 1 ]; then
    echo "FATAL: [RDZV_DNS_CHECK] MASTER_ADDR=${MASTER_ADDR} did not resolve within ${XTUNER_RDZV_DNS_TIMEOUT:-180}s; aborting BEFORE torchrun to avoid the static-rendezvous getaddrinfo infinite-retry deadlock (cluster-side headless-service DNS not registered). Relaunch to recover." | tee -a "${RUN_DIR}/node_${NRANK}.txt"
    exit 1
  fi
  echo "[RDZV_DNS_CHECK] MASTER_ADDR=${MASTER_ADDR} resolved after $(( $(date +%s) - _dns_t0 ))s; proceeding to torchrun." | tee -a "${RUN_DIR}/node_${NRANK}.txt"
fi

set -o pipefail
eval ${RUN_CMD} 2>&1 | tee -a "${RUN_DIR}/node_${NRANK}.txt"

