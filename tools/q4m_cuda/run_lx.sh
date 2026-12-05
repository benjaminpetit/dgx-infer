#!/usr/bin/env bash
# One LX (1M context) GPU window: takes the shared GPU lock (/tmp/q4m-gpu.lock, held for the whole command: speed measurements included), makes sure
# the owner's compose service `dgxi` is down (never restarted), refuses to start below LX_MIN_AVAIL_GB (default 60) of MemAvailable, runs a
# command in the v0.34 image on the GPU under a memory watchdog (unified memory exhaustion freezes the whole box: my containers are stopped
# below 10 GiB available) and logs begin / end / exit code to build/q4m_status_lx.txt. Usage (box, from ~/src/dgx-infer-q4m-lx):
#   tools/q4m_cuda/run_lx.sh <label> python3 tools/q4m_cuda/<script>.py args...
#   LX_RAW=1 tools/q4m_cuda/run_lx.sh <label> tools/ref_dump_q4m/run.sh dump ...   (RUN_ID env; the command starts its own container)
set -u
cd "$(dirname "$0")/../.."
LABEL=${1:?label}
shift
exec flock /tmp/q4m-gpu.lock bash -c '
ST=build/q4m_status_lx.txt
LABEL=$1; shift
log() { echo "$(date -Is) $*" >> "$ST"; }
avail() { awk "/MemAvailable/ {print int(\$2/1048576)}" /proc/meminfo; }
if docker ps --format "{{.Names}}" | grep -qx dgxi; then
  log "[$LABEL] dgxi is up: compose down (owner instruction: stays down)"
  (cd "$HOME/src/dgx-infer-q4m-srv" && docker compose -f docker/compose.q4m.yml down) >> "$ST" 2>&1
fi
if [ "$(avail)" -lt "${LX_MIN_AVAIL_GB:-60}" ]; then log "[$LABEL] REFUSED: MemAvailable $(avail) GiB < ${LX_MIN_AVAIL_GB:-60}"; exit 4; fi
log "[$LABEL] GPU window begin: $* (MemAvailable $(avail) GiB)"
( while true; do
    if [ "$(avail)" -lt 10 ]; then
      for c in $(docker ps --format "{{.Names}}" | grep -E "^q4m-(run|refdump)-"); do docker stop -t 2 $c; done
      log "[$LABEL] WATCHDOG stopped my containers (MemAvailable $(avail) GiB)"
    fi
    sleep 0.3
  done ) &
WD=$!
if [ "${LX_RAW:-}" = 1 ]; then "$@"; else tools/q4m_ref/run_q4m.sh "$@"; fi
rc=$?
kill $WD 2>/dev/null
log "[$LABEL] GPU window end rc=$rc"
exit $rc
' _ "$LABEL" "$@"
