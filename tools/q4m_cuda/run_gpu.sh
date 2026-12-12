#!/usr/bin/env bash
# One Q2 GPU step: make sure the owner's compose service `dgxi` is down (never restarted), run a command inside the v0.34 image
# (torch 2.14 + the built _dgxi_q4m from build/q4m_build) on the GPU, and log begin / end / exit code to build/q4m_status.txt.
# Usage (box, from ~/src/dgx-infer-q4m):  tools/q4m_cuda/run_gpu.sh <label> python3 tools/q4m_cuda/<script>.py args...
set -u
cd "$(dirname "$0")/../.."
ST=build/q4m_status.txt
LABEL=${1:?label}
shift
log() { echo "$(date -Is) $*" >> "$ST"; }
if docker ps --format '{{.Names}}' | grep -qx dgxi; then
  log "[$LABEL] dgxi is up: compose down (owner instruction: stays down)"
  (cd "$HOME/src/dgx-infer" && docker compose -f docker/compose.q4m.yml down) >> "$ST" 2>&1
fi
for c in $(docker ps --format '{{.Names}}' | grep '^q4m-'); do log "[$LABEL] WAIT: another q4m container is running: $c"; exit 3; done
log "[$LABEL] GPU window begin: $*"
tools/q4m_ref/run_q4m.sh "$@"
rc=$?
log "[$LABEL] GPU window end rc=$rc"
exit $rc
