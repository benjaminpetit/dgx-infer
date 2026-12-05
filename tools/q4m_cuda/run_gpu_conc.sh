#!/usr/bin/env bash
# One Q9 (concurrency) GPU window on the shared box: the whole docker run is wrapped in `flock /tmp/q4m-gpu.lock`, MemAvailable must be >= 60 GiB
# (MIN_AVAIL_GIB; WAIT_AVAIL_MIN minutes of waiting for it, default 0) before it starts, a watchdog stops the container when MemAvailable falls below
# 5 GiB or after MAXMIN minutes (default 60). Never touches containers it did not create (its own is named q4mconc-run-<pid>).
# Usage (box, from the work dir):  tools/q4m_cuda/run_gpu_conc.sh <label> <command...>
# (cwd /src in the container, model /model, PYTHONPATH /src/$BUILD:/src/tools/q4m_ref:/src)
set -u
cd "$(dirname "$0")/../.."
ST=build/q4m_status_conc.txt
LABEL=${1:?label}
shift
log() { echo "$(date -Is) $*" >> "$ST"; }
memavail() { awk '/^MemAvailable:/ {printf "%d", $2/1048576}' /proc/meminfo; }
log "[$LABEL] waiting for /tmp/q4m-gpu.lock"
exec 9>/tmp/q4m-gpu.lock
[ -n "${HAVE_LOCK:-}" ] || flock 9   # Q9b: HAVE_LOCK=1 = a wrapper (c9b_outer.sh) already holds the lock for a whole series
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
log "[$LABEL] GPU window begin (lock held, MemAvailable ${avail} GiB): $*"
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
IMG=${IMG:-vllm/vllm-openai:v0.34.0-aarch64}
BUILD=${BUILD:-build/q4m_build}
NAME="q4mconc-run-$$"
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
docker run --rm --name "$NAME" --gpus all --ipc=host --ulimit memlock=-1 --entrypoint bash -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -e PYTHONPATH=/src/$BUILD:/src/tools/q4m_ref:/src -v "$MODEL":/model:ro -v "$PWD":/src -w /src ${DOCKER_OPTS:-} "$IMG" -c '"$@"' _ "$@"
rc=$?
kill $WD 2>/dev/null
log "[$LABEL] GPU window end rc=$rc (lock released)"
exit $rc
