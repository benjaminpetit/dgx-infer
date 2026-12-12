#!/usr/bin/env bash
# Q-phase GPU window: stop the owner's compose service `dgxi`, run one command, and ALWAYS bring dgxi back (up -d, no
# --build) and wait for HEALTHY, whatever happened. Every transition and exit code goes to build/q4m_status.txt.
# Usage (on the box, from ~/src/dgx-infer-q4m):  tools/q4m_ref/gpu_window.sh <label> <command...>
# Run it detached (nohup setsid ...): the trap then also fires on a broken ssh session.
set -u
cd "$(dirname "$0")/../.."
ST=build/q4m_status.txt
OWNER_DIR=$HOME/src/dgx-infer
COMPOSE="docker compose -f $OWNER_DIR/docker/compose.q4m.yml"
LABEL=${1:?label}
shift
ts() { date -Is; }
log() { echo "$(ts) $*" >> "$ST"; }
restore() {
  rc=$?
  log "[$LABEL] command finished rc=${CMD_RC:-unset}; dgxi left DOWN (owner instruction, no restore)"
  # leftover reference containers of ours must not hold the GPU
  for c in $(docker ps -q --filter name=q4m-); do docker stop "$c" >/dev/null 2>&1; done
}
trap restore EXIT
log "[$LABEL] dgxi DOWN begin (compose down)"
(cd "$OWNER_DIR" && $COMPOSE down) >> "$ST" 2>&1
log "[$LABEL] compose down rc=$?; GPU free, running: $*"
"$@"
CMD_RC=$?
log "[$LABEL] step rc=$CMD_RC"
exit $CMD_RC
