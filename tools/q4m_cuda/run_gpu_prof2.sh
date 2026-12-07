#!/usr/bin/env bash
# One profiling GPU window on the shared GPU (docs/qwen4_profile.md). The whole docker run is wrapped in `flock /tmp/q4m-gpu.lock`, MemAvailable must be
# >= 60 GiB, a watchdog stops ONLY this window's container below 10 GiB. The container runs as root with --cap-add SYS_ADMIN (owner-approved, profiling
# only; ncu needs admin because the driver has RmProfilingAdminOnly=1) and gets the host's Nsight trees read-only at the same paths. Files created
# under /src/prof are chowned back to the invoking user at the end. Does not touch any compose service.
# usage (box, from the work dir; drafter mounted at /ckpt): tools/q4m_cuda/run_gpu_prof2.sh <label> <script-or-command...>   (cwd /src, model /model, goldens /goldens)
set -u
cd "$(dirname "$0")/../.."
ST=prof/logs/status.txt
LABEL=${1:?label}
shift
log() { echo "$(date -Is) $*" >> "$ST"; }
avail() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
log "[$LABEL] waiting for /tmp/q4m-gpu.lock"
exec 9>/tmp/q4m-gpu.lock
flock 9
if [ "$(avail)" -lt "${MIN_AVAIL_GIB:-60}" ]; then log "[$LABEL] ABORT: MemAvailable $(avail) GiB < ${MIN_AVAIL_GIB:-60}"; exit 4; fi
log "[$LABEL] GPU window begin (lock held, MemAvailable $(avail) GiB): $*"
NAME="q4m-prof-$$"
( while true; do
    if [ "$(avail)" -lt 10 ]; then docker stop -t 2 "$NAME" >/dev/null 2>&1; log "[$LABEL] WATCHDOG stopped $NAME (MemAvailable $(avail) GiB)"; fi
    sleep 0.3
  done ) &
WD=$!
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
GOLD=${GOLD:-$HOME/src/dgx-infer-q4m-q4/goldens}
IMG=${IMG:-vllm/vllm-openai:v0.34.0-aarch64}
BUILD=${BUILD:-build/q4m_build}
docker run --rm --name "$NAME" --gpus all --ipc=host --ulimit memlock=-1 --cap-add SYS_ADMIN -u 0:0 --entrypoint bash \
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/src/$BUILD:/src/tools/q4m_ref:/src -e OWNER="$(id -u):$(id -g)" \
  -v /opt/nvidia/nsight-systems:/opt/nvidia/nsight-systems:ro -v /opt/nvidia/nsight-compute:/opt/nvidia/nsight-compute:ro \
  -v $HOME/models/qwen4-dflash2:/ckpt:ro -e DGXI_SPEC_DRAFTER=dflash -e DGXI_DFLASH_DIR=/ckpt ${DOCKER_OPTS:-} -v "$MODEL":/model:ro -v "$GOLD":/goldens:ro -v "$PWD":/src -w /src "$IMG" \
  -c '"$@"; rc=$?; chown -R "$OWNER" /src/prof 2>/dev/null; exit $rc' _ "$@"
rc=$?
kill $WD 2>/dev/null
log "[$LABEL] GPU window end rc=$rc (lock released)"
exit $rc
