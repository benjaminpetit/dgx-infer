#!/usr/bin/env bash
# Start the Qwen4 vLLM reference image as a detached container (name q4m-vllm), wait for /health, run an optional
# command against it, collect the log, stop it.  Needs the GPU free (use gpu_window.sh).
# Usage: vllm_serve.sh TAG "<extra vllm args>" [client command ...]
#   TAG      run label, log -> build/q4m/vllm_<TAG>.log
#   env IMG (default vllm/vllm-openai:qwen4-arm64-cu132), MODEL, PORT (8100), EXTRA_ENV ("-e A=b -e C=d"), WAIT_S (2400)
set -u
cd "$(dirname "$0")/../.."
TAG=${1:?tag}
ARGS=${2:-}
shift 2 || true
IMG=${IMG:-vllm/vllm-openai:qwen4-arm64-cu132}
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
PORT=${PORT:-8100}
WAIT_S=${WAIT_S:-2400}
NAME=q4m-vllm
LOG=build/q4m/vllm_${TAG}.log
mkdir -p build/q4m ~/.cache/q4m-vllm
docker rm -f $NAME >/dev/null 2>&1
echo "[serve] free before: $(free -g | awk '/Mem:/ {print "used " $3 " avail " $7 " GiB"}')" | tee -a "$LOG.meta"
# shellcheck disable=SC2086
docker run -d --name $NAME --gpus all --ipc=host --network host --ulimit memlock=-1 \
  -v "$MODEL":/model:ro -v "$PWD":/src -v "$HOME/.cache/q4m-vllm":/cache -e HF_HOME=/cache/hf -e HF_HUB_OFFLINE=1 \
  -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  ${EXTRA_ENV:-} "$IMG" /model --served-model-name qwen4 --port "$PORT" --trust-remote-code ${ARGS} > build/q4m/vllm_${TAG}.cid
t0=$(date +%s)
ok=0
while [ $(( $(date +%s) - t0 )) -lt "$WAIT_S" ]; do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
  if [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" != true ]; then break; fi
  sleep 5
done
echo "[serve] ready=$ok after $(( $(date +%s) - t0 )) s; free after load: $(free -g | awk '/Mem:/ {print "used " $3 " avail " $7 " GiB"}')" | tee -a "$LOG.meta"
rc=3
if [ $ok = 1 ]; then
  if [ $# -gt 0 ]; then "$@"; rc=$?; else rc=0; fi
fi
echo "[serve] client rc=$rc" | tee -a "$LOG.meta"
docker logs $NAME > "$LOG" 2>&1
docker stop $NAME >/dev/null 2>&1
docker rm $NAME >/dev/null 2>&1
exit $rc
