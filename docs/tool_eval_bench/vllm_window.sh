#!/usr/bin/env bash
# tool-eval-bench vLLM window: lock, 60 GiB floor, dgxi down, qteb-vllm up on :8000, wait for DONE flag, stop, (caller restores dgxi)
set -u
W=$HOME/q4m-teb; DEPLOY=$HOME/src/dgx-infer-q4m-deploy; COMPOSE="docker compose -f docker/compose.q4m.yml"
NAME=qteb-vllm; ST=$W/status.txt; MAXMIN=${MAXMIN:-240}
log() { echo "$(date -Is) $*" | tee -a "$ST"; }
memavail() { awk "/^MemAvailable:/ {printf \"%.1f\", \$2/1048576}" /proc/meminfo; }
exec 9>/tmp/q4m-gpu.lock
log "waiting for lock"; flock 9; log "lock acquired; MemAvailable $(memavail)"
WD=0
cleanup() {
  [ "$WD" != 0 ] && kill "$WD" 2>/dev/null
  docker logs $NAME > "$W/vllm.log" 2>&1
  docker stop -t 60 $NAME >/dev/null 2>&1; docker rm $NAME >/dev/null 2>&1
  log "window end; vllm stopped; MemAvailable $(memavail)"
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
rm -f "$W/DONE"
docker run -d --name $NAME --gpus all --ipc=host --network host --ulimit memlock=-1 \
  -v "$HOME/models/qwen4-35b-a3b-nvfp4-lil":/model:ro -v "$HOME/.cache/q4m-vllm":/cache \
  -e HF_HOME=/cache/hf -e HF_HUB_OFFLINE=1 -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton \
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4-arm64-cu132 /model --served-model-name Qwen4-35B-A3B --port 8000 --trust-remote-code \
  --quantization modelopt_mixed --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 65536 \
  --gpu-memory-utilization 0.6 --disable-flashinfer-autotune --max-num-seqs 8 --max-num-batched-tokens 8192 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":2,\"index_share_for_mtp_iteration\":true}" > "$W/cid" 2>&1
log "vllm started"
t0=$(date +%s); ok=0
while [ $(( $(date +%s) - t0 )) -lt 1500 ]; do
  [ "$(curl -s -o /dev/null -w "%{http_code}" -m 5 http://127.0.0.1:8000/health)" = 200 ] && { ok=1; break; }
  [ "$(docker inspect -f "{{.State.Running}}" $NAME 2>/dev/null)" != true ] && break; sleep 5
done
log "ready=$ok after $(( $(date +%s) - t0 )) s; MemAvailable $(memavail)"
[ $ok = 1 ] || exit 21
touch "$W/READY"
while [ ! -f "$W/DONE" ]; do sleep 5; done
