#!/usr/bin/env bash
# One phase V GPU window on the shared box (the pattern of tools/q4m_cuda/run_gpu_conc.sh): the whole docker run is wrapped in `flock /tmp/q4m-gpu.lock`,
# MemAvailable must be >= 60 GiB (MIN_AVAIL_GIB; WAIT_AVAIL_MIN minutes of waiting, default 0) before it starts, a watchdog stops the container when
# MemAvailable falls below 5 GiB or after MAXMIN minutes (default 60). Never touches containers it did not create (its own is named visq-run-<pid>).
# Usage (box, from the work dir):
#   tools/q4m_vision/run_gpu_vis.sh <label> ours <command...>   # build image (v0.34), PYTHONPATH /src/$BUILD:/src/tools/q4m_ref:/src, runs as the caller
#   tools/q4m_vision/run_gpu_vis.sh <label> vllm <command...>   # the qwen4 vLLM image (the reference), its own cache dir, output chowned afterwards
set -u
cd "$(dirname "$0")/../.."
mkdir -p build/q4m/vis
ST=build/q4m_status_vis.txt
LABEL=${1:?label}
KIND=${2:?ours|vllm}
shift 2
log() { echo "$(date -Is) $*" >> "$ST"; }
memavail() { awk '/^MemAvailable:/ {printf "%d", $2/1048576}' /proc/meminfo; }
log "[$LABEL] waiting for /tmp/q4m-gpu.lock"
exec 9>/tmp/q4m-gpu.lock
[ -n "${HAVE_LOCK:-}" ] || flock 9
avail=$(memavail)
for i in $(seq 1 ${WAIT_AVAIL_MIN:-0}); do
  [ "$avail" -ge "${MIN_AVAIL_GIB:-60}" ] && break
  sleep 60
  avail=$(memavail)
done
if [ "$avail" -lt "${MIN_AVAIL_GIB:-60}" ]; then
  log "[$LABEL] ABORT: MemAvailable ${avail} GiB < ${MIN_AVAIL_GIB:-60}"
  exit 4
fi
log "[$LABEL] GPU window begin (lock held, MemAvailable ${avail} GiB): $KIND $*"
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
BUILD=${BUILD:-build/q4m_build}
NAME="visq-run-$$"
START=$(date +%s)
( while sleep 5; do
    M=$(memavail)
    if [ "$M" -lt 5 ] || [ $(( $(date +%s) - START )) -gt $(( ${MAXMIN:-60} * 60 )) ]; then
      echo "$(date -Is) [$LABEL] WATCHDOG fired (MemAvailable ${M} GiB, elapsed $(( $(date +%s) - START )) s): stopping $NAME" >> "$ST"
      docker stop -t 20 "$NAME" >/dev/null 2>&1
      break
    fi
  done ) &
WD=$!
if [ "$KIND" = vllm ]; then
  mkdir -p "$HOME/.cache/q4m-vis-vllm"
  docker run --rm --name "$NAME" --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 --entrypoint bash \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e HF_HOME=/cache/hf -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton \
    -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer -e VLLM_ENABLE_V1_MULTIPROCESSING=0 \
    -v "$MODEL":/model:ro -v "$PWD":/src -v "$HOME/.cache/q4m-vis-vllm":/cache -w /src ${DOCKER_OPTS:-} \
    vllm/vllm-openai:qwen4-arm64-cu132 -c '"$@"; rc=$?; chown -R '"$(id -u):$(id -g)"' /src/build/q4m/vis /cache 2>/dev/null; exit $rc' _ "$@"
else
  docker run --rm --name "$NAME" --gpus all --ipc=host --ulimit memlock=-1 --entrypoint bash -u "$(id -u):$(id -g)" -e HOME=/tmp \
    -e PYTHONPATH=/src/$BUILD:/src/tools/q4m_ref:/src -v "$MODEL":/model:ro -v "$PWD":/src -w /src ${DOCKER_OPTS:-} \
    "${IMG:-vllm/vllm-openai:v0.34.0-aarch64}" -c '"$@"' _ "$@"
fi
rc=$?
kill $WD 2>/dev/null
log "[$LABEL] GPU window end rc=$rc (lock released)"
exit $rc
