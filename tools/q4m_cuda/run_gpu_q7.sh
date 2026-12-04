#!/usr/bin/env bash
# One Q7 GPU step on the shared GPU: the whole docker run is wrapped in `flock /tmp/q4m-gpu.lock`; begin / end / exit code go to
# build/q4m_status_q7.txt. MemAvailable must be >= 60 GiB (override MIN_AVAIL_GIB) before the window starts. Does not touch any compose service.
# Usage (box, from ~/src/dgx-infer-q4m-srv):  tools/q4m_cuda/run_gpu_q7.sh <label> <command...>   (cwd /src in the container, model /model)
set -u
cd "$(dirname "$0")/../.."
ST=build/q4m_status_q7.txt
LABEL=${1:?label}
shift
log() { echo "$(date -Is) $*" >> "$ST"; }
log "[$LABEL] waiting for /tmp/q4m-gpu.lock"
exec 9>/tmp/q4m-gpu.lock
flock 9
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if [ "$avail" -lt "${MIN_AVAIL_GIB:-60}" ]; then log "[$LABEL] ABORT: MemAvailable ${avail} GiB < ${MIN_AVAIL_GIB:-60}"; exit 4; fi
log "[$LABEL] GPU window begin (lock held): $*"
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
GOLD=${GOLD:-$HOME/src/dgx-infer-q4m/goldens}
IMG=${IMG:-vllm/vllm-openai:v0.34.0-aarch64}
BUILD=${BUILD:-build/q4m_build}
docker run --rm --name "q4m7-run-$$" --gpus all --ipc=host --ulimit memlock=-1 --entrypoint bash -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONPATH=/src/$BUILD:/src/tools/q4m_ref -v "$MODEL":/model:ro -v "$GOLD":/goldens:ro -v "$PWD":/src -w /src "$IMG" -c '"$@"' _ "$@"
rc=$?
log "[$LABEL] GPU window end rc=$rc (lock released)"
exit $rc
