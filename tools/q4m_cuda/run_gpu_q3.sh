#!/usr/bin/env bash
# One Q3 GPU step on the SHARED GPU (the Q4 prefill agent uses it too): the whole docker run is wrapped in `flock /tmp/q4m-gpu.lock`, so
# a step starts only when nobody else holds the GPU and is never interleaved with another holder. begin / end / exit code go to
# build/q4m_status_q3.txt. The owner's compose service `dgxi` is taken down if it is up and never restarted.
# Usage (box, from ~/src/dgx-infer-q4m-q3):  tools/q4m_cuda/run_gpu_q3.sh <label> <command...>   (cwd /src in the container, model /model)
set -u
cd "$(dirname "$0")/../.."
ST=build/q4m_status_q3.txt
LABEL=${1:?label}
shift
log() { echo "$(date -Is) $*" >> "$ST"; }
if docker ps --format '{{.Names}}' | grep -qx dgxi; then
  log "[$LABEL] dgxi is up: compose down (owner instruction: stays down)"
  (cd "$HOME/src/dgx-infer" && docker compose -f docker/compose.q4m.yml down) >> "$ST" 2>&1
fi
log "[$LABEL] waiting for /tmp/q4m-gpu.lock"
exec 9>/tmp/q4m-gpu.lock
flock 9
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if [ "$avail" -lt "${MIN_AVAIL_GIB:-62}" ]; then log "[$LABEL] ABORT: MemAvailable ${avail} GiB < ${MIN_AVAIL_GIB:-62} (model 43 GiB + arena + 8 GiB margin)"; exit 4; fi
log "[$LABEL] GPU window begin (lock held): $*"
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
GOLD=${GOLD:-$HOME/src/dgx-infer-q4m/goldens}   # read-only, owned by the Q0-Q2 work; the work tree has `goldens -> /goldens`
IMG=${IMG:-vllm/vllm-openai:v0.34.0-aarch64}
BUILD=${BUILD:-build/q4m_build}
docker run --rm --name "q4m3-run-$$" --gpus all --ipc=host --ulimit memlock=-1 --entrypoint bash -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONPATH=/src/$BUILD:/src/tools/q4m_ref -v "$MODEL":/model:ro -v "$GOLD":/goldens:ro -v "$PWD":/src -w /src "$IMG" -c '"$@"' _ "$@"
rc=$?
log "[$LABEL] GPU window end rc=$rc (lock released)"
exit $rc
