#!/usr/bin/bash
# Launch GLM-5.3-Flash (30B, glm5_next_text: KDA + NoPE-DSA + mHC) VL SFT on the
# 16-NPU Ascend box, KDA/GDN operators via fla_npu.
#
#   Model : /intern-delivery-shared/models/GLM-5.3-Flash-30B
#           (config/tokenizer only -- no weights: random-init training)
#   Config: examples/v1/config/sft_glm53_vl.py (reads the GLM5_3_* / VL_* env below)
#   Data  : InternS2 multimodal delivery corpus (DATASET_TYPE=interns2):
#           meta json -> local annotation jsonl shards + petrel S3 media
#           (yidian_ssd via petreloss.conf; petrel_client is a local boto3 shim
#           in /opt/conda/lib/python3.11/site-packages/petrel_client/).
#
# All knobs are env-driven; run history and verification results live in the
# per-run logs dir, not in this file. VL workload defaults (SAMPLE/PACK=16K)
# follow sft_glm53_vl_tiny.sh; the text-only counterpart is
# launch_glm53_30b_16npu_128k.sh. Override on the cli, e.g.
#   INTERNNS2_MAX_DATASETS=0 LOAD_FROM="<hf dir holding safetensors shards>" \
#     bash launch_glm53_30b_16npu_128k_vl.sh
# LOAD_FROM needs a real weight dir: the default MODEL_PATH above ships
# config/tokenizer only, so the default run trains from random init.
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
MODEL_PATH="${GLM5_3_MODEL_PATH:-${ROOT_PATH}/models/GLM-5.3-Flash-30B}"
ALPACA_PATH="${ROOT_PATH}/datasets/alpaca/alpaca_messages.jsonl"

TORCH_EXT_SHARED="${ROOT_PATH}/xtuner/torch_extensions_cache"
PACK_CACHE="${ROOT_PATH}/xtuner/pack_cache"
mkdir -p "$TORCH_EXT_SHARED" "$PACK_CACHE"

WORK_DIR="${ROOT_PATH}/xtuner/work_dirs/glm53_${REPO_DIR_TAG}_30b_vl"
RUN_DIR_ROOT="${ROOT_PATH}/xtuner/logs/glm53_${REPO_DIR_TAG}_30b_vl"
mkdir -p "$WORK_DIR" "${RUN_DIR_ROOT}"

export CACHE_TAG="${CACHE_TAG:-glm53_${REPO_DIR_TAG}_30b_vl_interns2}"

cd "$REPO_DIR"

RUN_SEQ_FILE="${RUN_DIR_ROOT}/run_seq.txt"
if [[ -f "$RUN_SEQ_FILE" ]]; then
    LAST_RUN="$(<"$RUN_SEQ_FILE")"
else
    LAST_RUN=0
fi
[[ "${LAST_RUN:-0}" =~ ^[0-9]+$ ]] || LAST_RUN=0   # 防脏值/空值
THIS_RUN=$((LAST_RUN + 1))
echo "$THIS_RUN" > "$RUN_SEQ_FILE"

RUN_DIR="${RUN_DIR_ROOT}/run${THIS_RUN}"
mkdir -p "${RUN_DIR}"

export ASCEND_PROCESS_LOG_PATH="${RUN_DIR}/plog"
mkdir -p "${ASCEND_PROCESS_LOG_PATH}"

# ---------------------------------------------------------------------------
# 0.6 Host telemetry into RUN_DIR (ported from
# interns2/xtuner_huawei/hyf_test/launch_prefetch.sh): /dev/shm baseline +
# 10s watcher, host-memory watcher with per-process RSS and process-death
# ("gone" PID) detection, and an exit-time shm snapshot. One watcher pair per
# node (NRANK), all files under the run's shared log dir. Watchers are killed
# and a final shm snapshot taken by the EXIT/INT/TERM trap below.
# ---------------------------------------------------------------------------
NRANK=0   # single-box run: one node; the torchrun block below re-sets it
# Self-protection (opt-in, MEM_ABORT_GB>0): the mem_watch below terminates THIS run's
# own process group as soon as MemAvailable falls under the floor. Floor sizing comes
# from the three host-death runs: run49 (identical production config, completed 10/10)
# bottomed out at 248GB -- a floor must stay well under that or a healthy run aborts
# itself -- while run50's death path burned 399GB -> 139GB in five minutes -> 0MB in
# the next two. 200GB sits between them: no false abort for run49-like behaviour, and
# several minutes of margin to release the run's unlinked tmpfs before the node dies.
# It can only ever signal this run: the PID comes from the pid file the torchrun block
# writes, and the signal is a group TERM to that run's own setsid session. Default 0
# (disabled) -- a run meant to sample the full ramp must not be cut short.
MEM_ABORT_GB="${MEM_ABORT_GB:-0}"
MEM_ABORT_MB=$((MEM_ABORT_GB * 1024))
TRAIN_PID_FILE="${RUN_DIR}/train.pid"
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

# Host-memory 10s watcher (field set adjudicated on the run48/run50 host deaths).
#   avail+free    -- MemAvailable/MemFree; the two-phase death signature (run50: avail
#                    54->0MB while free 94->16GB within 36 s; either field alone misleads)
#   anon          -- AnonPages, the real process footprint (carries the data-pipeline
#                    sawtooth: run50 wk-class grew 12->500 GB in 8 min)
#   cached        -- Cached+SReclaimable, kernel-reclaimable reserve (->0 = OOM edge)
#   shmem         -- Shmem, /dev/shm + IPC mass (grew +8GB/20s at run50 death)
#   sunrecl       -- SUnreclaim, non-reclaimable slab
#                    (dropped vs the old watcher: mlocked stays 128MB through pinned-
#                    alloc storms -- pinned/DMA memory is invisible to meminfo buckets)
#   hugetlb       -- Hugetlb + AnonHugePages; hugepage-backed host allocations are the
#                    prime suspect for the ~840GB run50 left outside anon/cached/slab
#                    (pin_memory here draws from an NPU driver reserve, not meminfo)
#   wk=/rk=       -- RSS class sums: wk = pt_data_worker processes, rk = rank/train
#                    processes. The class trend is the smoking gun the per-proc top list
#                    hides (16 workers each growing look like noise, the sum does not).
#   top3 + gone   -- biggest 3 procs; pids present last tick, absent now (death events)
#   WARN/CRIT     -- inline markers once avail<400GB/<100GB, for grep-based patrol
# A SUMMARY line (min avail, max anon/wk/shmem over the run) is appended on exit by
# the trap below. mem_watch_${NRANK}.log and node_${NRANK}.txt share wall-clock
# timestamps, so phases in the node log join onto these samples.
MEM_LOG="${RUN_DIR}/mem_watch_${NRANK}.log"
: > "$MEM_LOG"
( PREV=""; while true; do
    TS=$(date '+%F %T')
    MEMINFO=$(awk '/^MemAvailable/{a=$2}/^MemFree/{f=$2}/^AnonPages/{ap=$2}/^Cached/{c=$2}/^SReclaimable/{sr=$2}/^Shmem:/{sh=$2}/^SUnreclaim/{u=$2}/^Hugetlb:/{h=$2}/^AnonHugePages/{ah=$2}END{printf "avail=%dMB free=%dMB anon=%dMB cached=%dMB shmem=%dMB sunrecl=%dMB hugetlb=%dMB anonhuge=%dMB",a/1024,f/1024,ap/1024,(c+sr)/1024,sh/1024,u/1024,h/1024,ah/1024}' /proc/meminfo)
    CLS=$(ps -eo rss,comm 2>/dev/null | awk '$2=="pt_data_worker"{wk+=$1}/^(python|MainThread)/{rk+=$1}END{printf "wk=%dMB rk=%dMB",wk/1024,rk/1024}')
    PROCS=$(ps -eo pid,ppid,stat,rss,comm --sort=-rss 2>/dev/null | awk 'NR>1 && $4>819200{printf "p%s<%s>(%s)=%dMB %s,",$1,$2,$3,$4/1024,$5}')
    TOP3=$(echo "${PROCS%,}" | awk -F',' 'NF>0{for(i=1;i<=3&&i<=NF;i++)printf "%s,",$i}' | sed 's/,$//')
    GONE=""; [ -n "$PREV" ] && for p in $(echo "$PREV" | grep -oE 'p[0-9]+' | tr -d 'p'); do echo "$PROCS" | grep -q "p${p}<" || GONE="${GONE}p${p}, "; done
    MARK=""; ABORT_NOW=""
    if [ -n "${MEMINFO}" ]; then
      AV_MB=$(echo "$MEMINFO" | sed -n 's/^avail=\([0-9]*\)MB.*/\1/p')
      if [ -n "$AV_MB" ] && [ "$AV_MB" -lt 102400 ]; then MARK="| CRIT(avail<100GB)"
      elif [ -n "$AV_MB" ] && [ "$AV_MB" -lt 409600 ]; then MARK="| WARN(avail<400GB)"; fi
      if [ "$MEM_ABORT_MB" -gt 0 ] && [ -n "$AV_MB" ] && [ "$AV_MB" -lt "$MEM_ABORT_MB" ]; then
        MARK="${MARK} | ABORT_SELF(avail<${MEM_ABORT_MB}MB)"; ABORT_NOW=1
      fi
    fi
    echo "${TS} ${MEMINFO} ${CLS} ${MARK} | top3: ${TOP3} | gone: ${GONE%,}" >> "$MEM_LOG"
    if [ -n "$ABORT_NOW" ]; then
      TPID=$(cat "$TRAIN_PID_FILE" 2>/dev/null)
      # Audit trail in the node log (patrol greps both files): this is the run stopping
      # itself, never an external kill, and only its own session is signalled.
      echo "${TS} ABORT_SELF: avail=${AV_MB}MB < floor ${MEM_ABORT_MB}MB -- SIGTERM to this run's own process group ${TPID:-<none>}" >> "${RUN_DIR}/node_${NRANK}.txt"
      [ -n "${TPID:-}" ] && kill -TERM -- -"${TPID}" 2>/dev/null
      break
    fi
    PREV="$PROCS"
    sleep 10
  done ) &
MEM_PID=$!

# Per-process memory anatomy, 30s sweep (run48/50 post-mortem instrumentation):
# for every process above 200MB RSS (and every pt_data_worker) record
#   rss   -- VmRSS
#   pss   -- Pss (RSS de-duplicated across processes: exposes COW-shared pages
#            inherited by workers forked from a rank -- the run50 "wk class sum"
#            double-counted exactly those)
#   priv  -- Private_Clean+Private_Dirty (true per-process footprint)
#   anon  -- Anonymous
#   shmvma/nshm -- total VMA size and count of /dev/shm mappings. xtuner's
#            SharedMemory (psm_/wsm_) and any tmpfs bank the runs saw (320-500GB
#            on run49/50, F3-independent) live here; they are unlinked, so `ls
#            /dev/shm` shows nothing while df counts them. `d` flags mappings
#            whose pathname carries "(deleted)".
# plus one sum= line per sweep (sum_pss/sum_priv/sum_shmvma across the selected
# processes). mem_watch's hugetlb= and anonhuge= cover the kernel-level blind
# spots of the same post-mortem.
PROC_LOG="${RUN_DIR}/procmap_${NRANK}.log"
: > "$PROC_LOG"
( while true; do
    python3 - "$PROC_LOG" <<'PROCMAP' >> "$PROC_LOG" 2>/dev/null
import os, sys, time

MIN_KB = 204800  # 200MB
ts = time.strftime("%H:%M:%S")
lines, sum_pss, sum_priv, sum_shm = [], 0, 0, 0
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    try:  # a process may exit between listing and reading; never lose the whole sweep
        with open(f"/proc/{pid}/status") as f:
            st = f.read()
        rss_kb, comm = 0, "?"
        for ln in st.splitlines():
            if ln.startswith("VmRSS:"):
                rss_kb = int(ln.split()[1])
            elif ln.startswith("Name:"):
                comm = ln.split()[1]
        # Scan the mappings for EVERY process, not only for the big ones: a process can
        # map a multi-GB deleted /dev/shm segment while its resident set stays small, and
        # those mappings ARE the tmpfs peak (run51: this file summed 336GB while df
        # showed 487GB, because the RSS>=200MB gate dropped the idle tokenize children).
        shm_bytes, nshm, ndel = 0, 0, 0
        with open(f"/proc/{pid}/maps") as f:
            for ln in f:
                if "/dev/shm/" not in ln and "/dev/hugepages" not in ln:
                    continue
                lo, _, hi = ln.split()[0].partition("-")
                shm_bytes += (int(hi, 16) - int(lo, 16)) // 1048576
                nshm += 1
                if "(deleted)" in ln:
                    ndel += 1
        if rss_kb < MIN_KB and not comm.startswith("pt_data_worker") and shm_bytes == 0:
            continue
        roll = {}
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for ln in f:
                key, _, rest = ln.partition(":")
                if key in ("Rss", "Pss", "Private_Clean", "Private_Dirty", "Anonymous"):
                    roll[key] = int(rest.split()[0]) // 1024
    except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError):
        continue
    pss = roll.get("Pss", 0)
    priv = roll.get("Private_Clean", 0) + roll.get("Private_Dirty", 0)
    sum_pss += pss
    sum_priv += priv
    sum_shm += shm_bytes
    lines.append(
        f"pid={pid} comm={comm} rss={roll.get('Rss', rss_kb // 1024)}MB pss={pss}MB priv={priv}MB "
        f"anon={roll.get('Anonymous', 0)}MB shmvma={shm_bytes}MB nshm={nshm} ndel={ndel}"
    )
print(f"{ts} sum: sum_pss={sum_pss}MB sum_priv={sum_priv}MB sum_shmvma={sum_shm}MB")
for ln in lines:
    print(f"{ts} {ln}")
PROCMAP
    sleep 30
  done ) &
PROC_PID=$!

# 60s periodic full-state snapshot (SIGKILL-proof autopsy; see the 512 sh for the
# job-171/172 rationale -- the exit-trap snapshot never runs when the platform
# watchdog kills the pod, and the per-watcher logs don't join mem+shm+dmesg+progress
# into one death-scene timeline).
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
  # torchrun now lives in its own setsid session, so a Ctrl-C / TERM of this script no
  # longer reaches it (before the setsid wrapper it shared the foreground process group).
  # Stop it explicitly on the way out -- but only if the recorded session leader still
  # exists AND its command line is this run's trainer: after a normal finish the pid is
  # gone (or recycled) and the guard keeps a stray signal off any other process.
  TPID=$(cat "$TRAIN_PID_FILE" 2>/dev/null)
  # Two probes: the session leader's cmdline, or any process still in that process group
  # (bash may exec the command directly, replacing the leader's argv).
  if [ -n "${TPID:-}" ] && { grep -qa 'xtuner\.v1\.train\.cli\.sft' "/proc/${TPID}/cmdline" 2>/dev/null \
      || ps -eo pgid=,args= 2>/dev/null | awk -v g="${TPID}" '$1==g && /xtuner\.v1\.train\.cli\.sft/{f=1} END{exit f?0:1}'; }; then
    echo "[launch] $(date '+%F %T') trap: SIGTERM to this run's own training group ${TPID}" >> "${RUN_DIR}/node_${NRANK}.txt"
    kill -TERM -- -"${TPID}" 2>/dev/null
  fi
  kill $SHM_PID $MEM_PID $PROC_PID 2>/dev/null $SNAP_PID
  sleep 31   # let the watchers land their final tick (procmap sweep is 30s) before summarizing
  # Run-wide memory summary: the numbers a post-mortem wants first. Empty log
  # (watcher never ticked) falls through to zeros.
  # Tokens are key=<int>MB; the field value must be stripped of the key and the unit
  # before comparison (a plain $i+0 parses "avail=392576MB" as 0 -- run51's first
  # SUMMARY line therefore read all zeros).
  awk 'BEGIN{minA=-1;maxAn=0;maxW=0;maxS=0;maxH=0;maxAH=0}{for(i=1;i<=NF;i++){if($i !~ /^[a-z]+=[0-9]+MB$/)continue;k=$i;sub(/=.*/,"",k);v=$i;sub(/^[a-z]+=/,"",v);sub(/MB$/,"",v);v+=0;if(k=="avail"){if(minA<0||v<minA)minA=v}else if(k=="anon"&&v>maxAn)maxAn=v;else if(k=="wk"&&v>maxW)maxW=v;else if(k=="shmem"&&v>maxS)maxS=v;else if(k=="hugetlb"&&v>maxH)maxH=v;else if(k=="anonhuge"&&v>maxAH)maxAH=v}}END{printf "=== mem_watch SUMMARY: min_avail=%dMB max_anon=%dMB max_wk=%dMB max_shmem=%dMB max_hugetlb=%dMB max_anonhuge=%dMB (over the whole run)\n",minA,maxAn,maxW,maxS,maxH,maxAH}' \
    "$MEM_LOG" >> "$MEM_LOG"
  # Same for the per-process anatomy: the peak sum_priv (true private footprint)
  # and sum_shmvma (tmpfs-mapped bytes) decide whether a death was real demand.
  awk 'BEGIN{maxP=0;maxS=0;maxPss=0}{for(i=1;i<=NF;i++){if($i !~ /^sum_(pss|priv|shmvma)=[0-9]+MB$/)continue;k=$i;sub(/=.*/,"",k);v=$i;sub(/^[a-z_]+=/,"",v);sub(/MB$/,"",v);v+=0;if(k=="sum_priv"&&v>maxP)maxP=v;else if(k=="sum_shmvma"&&v>maxS)maxS=v;else if(k=="sum_pss"&&v>maxPss)maxPss=v}}END{printf "=== procmap SUMMARY: max_sum_pss=%dMB max_sum_priv=%dMB max_sum_shmvma=%dMB (over the whole run)\n",maxPss,maxP,maxS}' \
    "$PROC_LOG" >> "$PROC_LOG"
}
trap _shm_exit_snapshot EXIT INT TERM

if [ "$NRANK" = "0" ]; then
  cp "$SCRIPT_SELF" "${RUN_DIR}/"
  # The run's exact code identity, self-described in the diff header (see the 512 sh).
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
export HCCL_CONNECT_TIMEOUT=600
export HCCL_EXEC_TIMEOUT=3600
export HCCL_IF_BASE_PORT=26000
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
export PYTHONPATH="${REPO_DIR}/../package/cot_patched:${REPO_DIR}:${MINDSPEED_DIR}:${PYTHONPATH:-}"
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
export XTUNER_TOKENIZE_WORKERS="${XTUNER_TOKENIZE_WORKERS:-4}"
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

export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-16}"
export SAMPLE_MAX_LENGTH="${SAMPLE_MAX_LENGTH:-$((1024 * 128))}"
export PACK_MAX_LENGTH="${PACK_MAX_LENGTH:-$((1024 * 128))}"
export VL_MAX_PIXELS="${VL_MAX_PIXELS:-4096}"
export XTUNER_DEVICE_MESH="${XTUNER_DEVICE_MESH:-1}"
export EP_SIZE="${EP_SIZE:-8}"
export SP_SIZE="${SP_SIZE:-16}"

export LR="${LR:-1e-6}"
export LR_MIN="${LR_MIN:-1e-7}"

export XTUNER_GC_ENABLE="${XTUNER_GC_ENABLE:-1}"
export LOSS_MODE="${LOSS_MODE:-liger}"
export LOSS_CHUNK_SIZE=2048
export LOSS_REDUCTION="${LOSS_REDUCTION:-token}"
export XTUNER_LIGER_CHUNK_FWD="${XTUNER_LIGER_CHUNK_FWD:-1}"
export XTUNER_LIGER_CHUNK_FWD_LIMIT="${XTUNER_LIGER_CHUNK_FWD_LIMIT:-2048}"

export TOTAL_STEP="${TOTAL_STEP:-10}"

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
export XTUNER_MHC_NORM_LINEAR_FUSED="${XTUNER_MHC_NORM_LINEAR_FUSED:-1}"
export XTUNER_MHC_SINKHORN_FUSED="${XTUNER_MHC_SINKHORN_FUSED:-1}"
export XTUNER_MHC_NORM_LINEAR_SPLIT="${XTUNER_MHC_NORM_LINEAR_SPLIT:-1}"
export XTUNER_MOE_FLAT_MESH_CACHE="${XTUNER_MOE_FLAT_MESH_CACHE:-1}"
export XTUNER_MOE_META_A2A_ASYNC="${XTUNER_MOE_META_A2A_ASYNC:-1}"
export XTUNER_SPARSE_MLA_POOL_INDEX_CACHE="${XTUNER_SPARSE_MLA_POOL_INDEX_CACHE:-1}"
export XTUNER_GLM53_KPOOL_BATCHED_SCORE="${XTUNER_GLM53_KPOOL_BATCHED_SCORE:-1}"
export XTUNER_KPOOL_SCORE_ROW_CHUNK="${XTUNER_KPOOL_SCORE_ROW_CHUNK:-1024}"
export XTUNER_KPOOL_CAUSAL_CROP="${XTUNER_KPOOL_CAUSAL_CROP:-1}"
export XTUNER_KPOOL_INDEXER_BACKEND="${XTUNER_KPOOL_INDEXER_BACKEND:-aclnn_v2}"


export XTUNER_SFA_GRAD_ROW_CHUNK="${XTUNER_SFA_GRAD_ROW_CHUNK:-0}"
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

export STRICT_LOAD="${STRICT_LOAD:-0}"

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
export PROFILE_STEP="${PROFILE_STEP:-9}"
export XTUNER_PROFILE_LEVEL="${XTUNER_PROFILE_LEVEL:-level1}"
export XTUNER_PROFILE_WITH_MEMORY="${XTUNER_PROFILE_WITH_MEMORY:-1}"
export XTUNER_PROFILE_RECORD_SHAPES="${XTUNER_PROFILE_RECORD_SHAPES:-1}"
export XTUNER_PROFILE_WITH_CPU="${XTUNER_PROFILE_WITH_CPU:-1}"
export XTUNER_PROFILE_WITH_STACK="${XTUNER_PROFILE_WITH_STACK:-1}"
export XTUNER_PROFILE_DATA_SIMPLIFICATION="${XTUNER_PROFILE_DATA_SIMPLIFICATION:-1}"
export XTUNER_PROFILE_AIC_METRICS="${XTUNER_PROFILE_AIC_METRICS:-PipeUtilization}"
export XTUNER_PROFILE_ANALYSE_FLAG="${XTUNER_PROFILE_ANALYSE_FLAG:-0}"
export XTUNER_PROFILE_RANKS="${XTUNER_PROFILE_RANKS:-0,15}"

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
    "scenario": "16npu",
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
# 6. Distributed args (single 16-NPU node) + launch
# ---------------------------------------------------------------------------
MASTER_ADDR=127.0.0.1
MASTER_PORT="${MASTER_PORT:-23653}"
NNODES=1
NRANK=0
NPROC_PER_NODE="$(echo "${ASCEND_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}" | tr ',' '\n' | wc -l | tr -d ' ')"

CONFIG_FILE="examples/v1/config/sft_glm53_vl.py"
DISTRIBUTED_ARGS="--nproc_per_node ${NPROC_PER_NODE} --nnodes ${NNODES} --node_rank ${NRANK} --master_addr ${MASTER_ADDR} --master_port ${MASTER_PORT}"
RUN_CMD="torchrun ${DISTRIBUTED_ARGS} -m xtuner.v1.train.cli.sft --config ${CONFIG_FILE}"

: > "${RUN_DIR}/node_${NRANK}.txt"
{
  echo "==================== LAUNCH GLM-5.3-Flash-30B VL SFT (16 NPU, EP_SIZE=${EP_SIZE}, SP_SIZE=${SP_SIZE}, KDA=${XTUNER_KDA_BACKEND}, DSA=${SPARSE_MLA_BACKEND}, IDX=${INDEXER_BACKEND}, BALSP=${XTUNER_INDEXER_BALANCE_SP}, WRATIO=${XTUNER_INDEXER_SP_WORK_RATIO:-auto}) ===================="
  echo "run_cmd : ${RUN_CMD}"
  echo "work_dir: ${WORK_DIR}"
  echo "run #   : ${THIS_RUN}  (run_seq: ${RUN_DIR_ROOT}/run_seq.txt)"
  echo "run_dir : ${RUN_DIR}"
  echo "log     : ${RUN_DIR}/node_${NRANK}.txt"
  echo "purpose : VL-train GLM-5.3-Flash on the InternS2 multimodal corpus (KDA via fla_npu, kpool-indexed NoPE DSA, mHC streams, random init)"
  echo "[vl data] DATASET_TYPE=${DATASET_TYPE} META=${INTERNNS2_META_PATH} OSS_CONF=${INTERNNS2_OSS_CONF} MAX_DATASETS=${INTERNNS2_MAX_DATASETS} GC_ENABLE=${XTUNER_GC_ENABLE}"
  echo "[lever envs] EP=${EP_SIZE} SP=${SP_SIZE} IMB=${INTRA_LAYER_MICRO_BATCH} SAMPLE_MAX_LENGTH=${SAMPLE_MAX_LENGTH} PACK_MAX_LENGTH=${PACK_MAX_LENGTH} VL_MAX_PIXELS=${VL_MAX_PIXELS} LOSS_MODE=${LOSS_MODE} FUSED_A2A_GMM=${XTUNER_MOE_FUSED_A2A_GMM} SHARED_OVERLAP=${XTUNER_MOE_SHARED_OVERLAP} MTP_ROLL_VECTORIZED=${XTUNER_MTP_ROLL_VECTORIZED}"
  echo "[kda envs] FUSED_GATED_NORM=${XTUNER_NPU_FUSED_GATED_NORM:-} VARLEN=${XTUNER_KDA_VARLEN:-} PINNED_H2D=${XTUNER_KDA_PINNED_H2D:-} CONV_BWD=${XTUNER_NPU_CONV_BWD:-} SP_A2A_ASYNC=${XTUNER_KDA_SP_A2A_ASYNC:-} TRITON_ALL_BLOCKS_PARALLEL=${TRITON_ALL_BLOCKS_PARALLEL:-} TRITON_ALWAYS_COMPILE=${TRITON_ALWAYS_COMPILE:-}"
  # 2026-12-05 — 环境三件套落盘：镜像名 / CANN / torch。宿主内存台阶的归因曾靠镜像轮换史
  # （torch291→torch210）钉死；每个 run 的 node_*.txt 自带这三个事实，归因不再依赖集群监控
  # 与 submit 脚本快照。版本从进程内读（python -c），镜像名读容器内的 /etc/hostname 不可行，
  # 用环境探测：IMAGE 由 SSP 注入时优先，否则从 LD_PRELOAD/常见路径推断 cann 布局。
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
echo "[profiler_config.json] full-capability config written to $PROFILER_CONFIG_JSON" \
  | tee -a "${RUN_DIR}/node_${NRANK}.txt"

python -c "import fla_npu; print('fla_npu import OK')" 2>&1 | tail -2 | tee -a "${RUN_DIR}/node_${NRANK}.txt" \
  || { echo "FATAL: fla_npu import check failed -- see the error above" | tee -a "${RUN_DIR}/node_${NRANK}.txt"; exit 1; }

python -c "import cv2,tilelang,loguru,mmengine,imageio,tensorboard,cyclopts; print('pre-launch imports OK')" 2>&1 | tee -a "${RUN_DIR}/node_${NRANK}.txt" \
  || { echo "FATAL: pre-launch import check failed -- see the error above" | tee -a "${RUN_DIR}/node_${NRANK}.txt"; exit 1; }

# VL data path precheck: petrel shim must resolve the meta json's first S3 image,
# so a broken conf/endpoint fails here instead of mid-tokenization.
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

set -o pipefail
eval ${RUN_CMD} 2>&1 | tee -a "${RUN_DIR}/node_${NRANK}.txt"

# --- msprof-analyze: analyze the collected full-set profiling data -------------------
# Ascend profiling output lands at $WORK_DIR/<timestamp>/profiling_time/step-<N>/.
# Runs AFTER training; warned-and-skipped if no trace was collected
# (PROFILE_TIME=0 or a crash before PROFILE_STEP). --force skips owner/size/permission checks.
LATEST_EXP="$(ls -1dt "${WORK_DIR}"/*/ 2>/dev/null | head -n 1)"
if [[ -z "${LATEST_EXP:-}" ]]; then
  echo "[msprof-analyze] no experiment dir under ${WORK_DIR}/*/; skipping analysis." \
    | tee -a "${RUN_DIR}/node_${NRANK}.txt"
else
  STEP_DIRS=()
  while IFS= read -r -d '' _d; do STEP_DIRS+=("$_d"); done \
    < <(find "${LATEST_EXP}profiling_time" -maxdepth 1 -type d -name 'step-*' -print0 2>/dev/null)
  if [[ ${#STEP_DIRS[@]} -eq 0 ]]; then
    echo "[msprof-analyze] no profiling_time/step-* under ${LATEST_EXP}; skipping (PROFILE_TIME=0 or crash before PROFILE_STEP)." \
      | tee -a "${RUN_DIR}/node_${NRANK}.txt"
  else
    for STEP_DIR in "${STEP_DIRS[@]}"; do
      echo "[msprof-analyze] cluster -d \"${STEP_DIR}\" -o \"${STEP_DIR}/msprof_analyze\" --force" \
        | tee -a "${RUN_DIR}/node_${NRANK}.txt"
      msprof-analyze cluster -d "${STEP_DIR}" -o "${STEP_DIR}/msprof_analyze" --force 2>&1 \
        | tee -a "${RUN_DIR}/node_${NRANK}.txt" || true
    done
  fi
fi
