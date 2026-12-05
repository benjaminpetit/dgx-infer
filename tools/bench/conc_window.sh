#!/usr/bin/env bash
# One GPU window of the concurrency benchmark (box side). Holds /tmp/q4m-gpu.lock for the whole run, takes our dgxi service down,
# starts ONE engine (vLLM qwen4 image under the unique name qconc-vllm, or nothing for OURS = the dgxi service itself), runs
# conc_bench.py, stops the engine. A watchdog kills qconc-vllm when MemAvailable falls under 5 GiB or the window exceeds MAXMIN.
# It does NOT bring dgxi back (the caller does that once the series is done and the lock is free).
#   conc_window.sh vllm TAG "<vllm args>" [env: LEVELS TEMPS PER_SLOT MAXMIN BATCHED]
#   conc_window.sh ours TAG                [starts dgxi from the deploy dir with up -d (no --build)]
set -u
KIND=$1; TAG=$2; VARGS=${3:-}
W=${W:-$HOME/q4m-conc}
DEPLOY=$HOME/src/dgx-infer-q4m-deploy
COMPOSE="docker compose -f docker/compose.q4m.yml"
LEVELS=${LEVELS:-1,2,4,8}; TEMPS=${TEMPS:-0,0.7}; PER_SLOT=${PER_SLOT:-16}; MAXMIN=${MAXMIN:-75}
NAME=qconc-vllm
ST=$W/status.txt
mkdir -p "$W/results" "$W/logs"
log() { echo "$(date -Is) [$TAG] $*" | tee -a "$ST"; }
memavail() { awk '/^MemAvailable:/ {printf "%.1f", $2/1048576}' /proc/meminfo; }
exec 9>/tmp/q4m-gpu.lock
log "waiting for /tmp/q4m-gpu.lock"
[ -n "${HAVE_LOCK:-}" ] || flock 9   # HAVE_LOCK=1: a wrapper (flock /tmp/q4m-gpu.lock ...) already holds it for a whole series
log "lock acquired; MemAvailable $(memavail) GiB"
WD=0
cleanup() {
  [ "$WD" != 0 ] && kill "$WD" 2>/dev/null
  if [ "$KIND" = vllm ]; then
    docker logs $NAME > "$W/logs/$TAG.vllm.log" 2>&1
    docker stop -t 60 $NAME >/dev/null 2>&1; docker rm $NAME >/dev/null 2>&1
  else
    (cd "$DEPLOY" && docker logs dgxi > "$W/logs/$TAG.dgxi.log" 2>&1; $COMPOSE down >/dev/null 2>&1)
  fi
  log "window end; engine stopped; MemAvailable $(memavail) GiB"
}
trap cleanup EXIT
# floor: MemAvailable >= 60 GiB before anything is loaded (wait up to 15 min, the other agents' containers are not ours to stop)
for i in $(seq 1 90); do
  M=$(memavail); [ "${M%.*}" -ge 60 ] && break; sleep 10
done
[ "${M%.*}" -ge 60 ] || { log "ABORT: MemAvailable $M GiB < 60 after 15 min"; exit 20; }
(cd "$DEPLOY" && $COMPOSE down >/dev/null 2>&1)
docker rm -f $NAME >/dev/null 2>&1
log "dgxi down; engines running: [$(docker ps --format '{{.Names}}' | tr '\n' ' ')]; MemAvailable $(memavail) GiB"
START=$(date +%s)
( while sleep 5; do
    M=$(memavail)
    if [ "${M%.*}" -lt 5 ] || [ $(( $(date +%s) - START )) -gt $(( MAXMIN * 60 )) ]; then
      echo "$(date -Is) [$TAG] WATCHDOG fired (MemAvailable $M GiB, elapsed $(( $(date +%s) - START )) s)" >> "$ST"
      docker stop -t 30 $NAME >/dev/null 2>&1; (cd "$DEPLOY" && $COMPOSE stop -t 30 >/dev/null 2>&1)
      kill -TERM $$ 2>/dev/null; break
    fi
  done ) &
WD=$!

if [ "$KIND" = vllm ]; then
  BATCHED=${BATCHED:-8192}
  mkdir -p "$HOME/.cache/q4m-vllm"
  docker run -d --name $NAME --gpus all --ipc=host --network host --ulimit memlock=-1 \
    -v "$HOME/models/qwen4-35b-a3b-nvfp4-lil":/model:ro -v "$HOME/.cache/q4m-vllm":/cache \
    -e HF_HOME=/cache/hf -e HF_HUB_OFFLINE=1 -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton \
    -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer -e VLLM_USE_RUST_FRONTEND=1 \
    vllm/vllm-openai:qwen4-arm64-cu132 /model --served-model-name qwen4 --port 8123 --trust-remote-code \
    --quantization modelopt_mixed --enable-prefix-caching --tensor-parallel-size 1 --max-model-len 32768 \
    --gpu-memory-utilization 0.6 --disable-flashinfer-autotune --max-num-seqs 8 --max-num-batched-tokens "$BATCHED" \
    --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 $VARGS > "$W/logs/$TAG.cid" 2>&1
  URL=http://127.0.0.1:8123; MODEL=qwen4
  log "vllm started: $VARGS --max-num-batched-tokens $BATCHED"
  LIM=2400
else
  (cd "$DEPLOY" && $COMPOSE up -d) >> "$W/logs/$TAG.compose.log" 2>&1
  URL=http://127.0.0.1:8000; MODEL=Qwen4-35B-A3B
  log "dgxi started (up -d, no build)"
  LIM=1500
fi
t0=$(date +%s); ok=0
while [ $(( $(date +%s) - t0 )) -lt $LIM ]; do
  [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 $URL/health)" = 200 ] && { ok=1; break; }
  if [ "$KIND" = vllm ] && [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" != true ]; then break; fi
  sleep 5
done
log "ready=$ok after $(( $(date +%s) - t0 )) s; MemAvailable $(memavail) GiB"
[ $ok = 1 ] || exit 21
[ -f "$W/prompts.json" ] || python3 "$W/conc_bench.py" prompts --out "$W/prompts.json" --base-url $URL/v1 --model $MODEL >> "$W/logs/$TAG.bench.log" 2>&1
python3 "$W/conc_bench.py" run --base-url $URL/v1 --model $MODEL --prompts "$W/prompts.json" --levels "$LEVELS" --temps "$TEMPS" \
  --per-slot "$PER_SLOT" --label "$TAG" --out "$W/results" >> "$W/logs/$TAG.bench.log" 2>&1
log "bench rc=$?"
