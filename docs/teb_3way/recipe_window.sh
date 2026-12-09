#!/usr/bin/env bash
# Recipe-engine window (prestonlogan/Qwen4-35B-Single-DGX-Spark v1.6.0, 2020f8c): same shape as docs/tool_eval_bench/vllm_window.sh.
# Runs the recipe's own tools/serve.sh (read first; defaults from its .env.example) in the pinned image, NOT privileged, no page-cache drop.
# Local checkpoint RadixArk/Qwen4-35B-A3B-NVFP4 @7d83fac3 and drafter Dflash2 @cb9d9b21 mounted read-only; HF_HUB_OFFLINE=1.
set -u
W=$HOME/q4m-teb3; DEPLOY=$HOME/src/dgx-infer-q4m-deploy; COMPOSE="docker compose -f docker/compose.q4m.yml"
NAME=teb3-recipe; ST=$W/status.txt; MAXMIN=${MAXMIN:-240}
log() { echo "$(date -Is) $*" | tee -a "$ST"; }
memavail() { awk "/^MemAvailable:/ {printf \"%.1f\", \$2/1048576}" /proc/meminfo; }
exec 9>/tmp/q4m-gpu.lock
log "waiting for lock"; flock 9; log "lock acquired; MemAvailable $(memavail)"
WD=0
cleanup() {
  [ "$WD" != 0 ] && kill "$WD" 2>/dev/null
  docker logs $NAME > "$W/recipe.log" 2>&1
  docker stop -t 60 $NAME >/dev/null 2>&1; docker rm $NAME >/dev/null 2>&1
  log "window end; recipe stopped; MemAvailable $(memavail)"
}
trap cleanup EXIT
(cd "$DEPLOY" && $COMPOSE down >/dev/null 2>&1)
for i in $(seq 1 90); do M=$(memavail); [ "${M%.*}" -ge 60 ] && break; sleep 10; done
[ "${M%.*}" -ge 60 ] || { log "ABORT: MemAvailable $M < 60"; exit 20; }
docker rm -f $NAME >/dev/null 2>&1
log "dgxi down; engines: [$(docker ps --format "{{.Names}}" | tr "\n" " ")]; MemAvailable $(memavail)"
START=$(date +%s)
( while sleep 5; do M=$(memavail)
    if [ "${M%.*}" -lt 5 ] || [ $(( $(date +%s) - START )) -gt $(( MAXMIN * 60 )) ]; then
      echo "$(date -Is) WATCHDOG fired (MemAvailable $M)" >> "$ST"; docker stop -t 30 $NAME >/dev/null 2>&1; kill -TERM $$ 2>/dev/null; break; fi
  done ) &
WD=$!
rm -f "$W/DONE" "$W/READY"
KC=$HOME/.cache/qwen4-vllm-teb3; mkdir -p $KC/vllm $KC/flashinfer $KC/triton
docker run -d --name $NAME --gpus all --ipc=host --network host --init --ulimit memlock=-1 --ulimit stack=67108864 \
  --entrypoint bash \
  -e PYTHONUNBUFFERED=1 -e PYTHONIOENCODING=UTF-8 \
  -e MODEL_PATH=/model -e DFLASH_MODEL_PATH=/dflash -e SERVED_MODEL_NAME=Qwen4-35B-A3B -e HOST=0.0.0.0 -e PORT=8000 \
  -e GPU_MEMORY_UTILIZATION=0.60 -e MAX_MODEL_LEN=262144 -e KV_CACHE_DTYPE=auto -e INDEXER_KV_DTYPE=bf16 \
  -e ENGRAM_DISK_OFFLOAD=true -e DISABLE_FLASHINFER_AUTOTUNE=1 -e ENABLE_PREFIX_CACHING=1 -e MOE_BACKEND=marlin \
  -e HF_HUB_OFFLINE=1 -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_MARLIN_USE_ATOMIC_ADD=1 -e GDN_FP8=0 \
  -v $W/tools:/tools:ro -v $HOME/models/radixark-qwen4-35b-a3b-nvfp4:/model:ro -v $HOME/models/qwen4-dflash2:/dflash:ro \
  -v $KC/vllm:/root/.cache/vllm -v $KC/flashinfer:/root/.cache/flashinfer -v $KC/triton:/root/.triton \
  vllm/vllm-openai:qwen4-arm64-cu132@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67 /tools/serve.sh > "$W/cid" 2>&1
log "recipe started"
t0=$(date +%s); ok=0
while [ $(( $(date +%s) - t0 )) -lt 1800 ]; do
  [ "$(curl -s -o /dev/null -w "%{http_code}" -m 5 http://127.0.0.1:8000/health)" = 200 ] && { ok=1; break; }
  [ "$(docker inspect -f "{{.State.Running}}" $NAME 2>/dev/null)" != true ] && break; sleep 5
done
log "ready=$ok after $(( $(date +%s) - t0 )) s; MemAvailable $(memavail)"
[ $ok = 1 ] || exit 21
touch "$W/READY"
while [ ! -f "$W/DONE" ]; do sleep 5; done
