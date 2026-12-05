#!/usr/bin/env bash
# Q9b: a series of GPU windows under ONE hold of /tmp/q4m-gpu.lock. Takes the live service (dgxi, ~/src/dgx-infer-q4m-deploy) down once the lock is ours,
# runs "$@" (a script that calls tools/q4m_cuda/run_gpu_conc.sh; HAVE_LOCK=1 is inherited so it does not take the lock again), and brings the service back
# (up -d, no --build) at the end. It stops only the `dgxi` service of the deploy dir (the owner's server), never another agent's container.
set -u
cd "$(dirname "$0")/../.."
DEPLOY=$HOME/src/dgx-infer-q4m-deploy
ST=build/q4m_status_conc.txt
log() { echo "$(date -Is) [c9b outer] $*" >> "$ST"; }
exec 9>/tmp/q4m-gpu.lock
log "waiting for /tmp/q4m-gpu.lock: $*"
flock 9
export HAVE_LOCK=1
log "lock held; taking dgxi down"
(cd "$DEPLOY" && docker compose -f docker/compose.q4m.yml down) >> "$ST" 2>&1
"$@"
rc=$?
log "series rc=$rc; bringing dgxi back (up -d)"
(cd "$DEPLOY" && docker compose -f docker/compose.q4m.yml up -d) >> "$ST" 2>&1
log "done"
exit $rc
