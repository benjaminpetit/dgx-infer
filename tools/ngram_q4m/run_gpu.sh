#!/usr/bin/env bash
# One GPU window for the Qwen4 PLE offload gates: the whole `docker run` is wrapped in `flock /tmp/q4m-gpu.lock` (held for the window: speed measurements
# included), refuses to start below MIN_AVAIL_GIB (default 60) of MemAvailable, runs a memory watchdog that stops ONLY the container of this window (name
# q4m-ple-<pid>) below 10 GiB (unified memory exhaustion freezes the box) and logs begin / end / exit code to build/q4m_status_ple.txt.
# Does not start, stop or touch anything else. Usage (box, from ~/src/dgx-infer-q4m-ple):
#   tools/ngram_q4m/run_gpu.sh <label> <command...>      (cwd /src in the container, model /model, goldens /goldens, sidecar directory /ngram read-write)
set -u
cd "$(dirname "$0")/../.."
ST=build/q4m_status_ple.txt
LABEL=${1:?label}
shift
log() { echo "$(date -Is) $*" >> "$ST"; }
avail() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
log "[$LABEL] waiting for /tmp/q4m-gpu.lock"
exec 9>/tmp/q4m-gpu.lock
flock 9
# the owner's Qwen4 service (compose.q4m.yml, container dgxi) is taken down when this window needs the GPU, as the other windows of this project do (and is NOT
# restarted: the main session redeploys)
if docker ps --format '{{.Names}}' | grep -qx dgxi; then
  log "[$LABEL] dgxi is up: compose down (the window needs the GPU; the main session redeploys afterwards)"
  (cd "$HOME/src/dgx-infer-q4m-srv" && docker compose -f docker/compose.q4m.yml down) >> "$ST" 2>&1
  sleep 3
fi
if [ "$(avail)" -lt "${MIN_AVAIL_GIB:-60}" ]; then log "[$LABEL] ABORT: MemAvailable $(avail) GiB < ${MIN_AVAIL_GIB:-60}"; exit 4; fi
log "[$LABEL] GPU window begin (lock held, MemAvailable $(avail) GiB): $*"
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
GOLD=${GOLD:-$HOME/src/dgx-infer-q4m/goldens}
NGRAM=${NGRAM_DIR:-$HOME/dgxi-ngram-q4m}
IMG=${IMG:-vllm/vllm-openai:v0.34.0-aarch64}
BUILD=${BUILD:-build/q4m_build}
NAME="q4m-ple-$$"
( while true; do
    if [ "$(avail)" -lt 10 ]; then
      docker stop -t 2 "$NAME" >/dev/null 2>&1
      log "[$LABEL] WATCHDOG stopped $NAME (MemAvailable $(avail) GiB)"
    fi
    sleep 0.3
  done ) &
WD=$!
docker run --rm --name "$NAME" --gpus all --ipc=host --ulimit memlock=-1 --entrypoint bash -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONPATH=/src/$BUILD:/src/tools/q4m_ref:/src -v "$MODEL":/model:ro -v "$GOLD":/goldens:ro -v "$NGRAM":/ngram -v "$PWD":/src -w /src "$IMG" -c '"$@"' _ "$@"
rc=$?
kill $WD 2>/dev/null
log "[$LABEL] GPU window end rc=$rc (lock released)"
exit $rc
