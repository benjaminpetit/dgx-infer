#!/usr/bin/env bash
# S1 GPU window (box side), docs/qwen4_dflash_plan.md S1.  Style of docs/tool_eval_bench/vllm_window.sh and tools/bench/conc_window.sh.
#
# Holds /tmp/q4m-gpu.lock for the whole run, takes the owner's dgxi service down (docker compose down in the deploy dir), waits for
# MemAvailable >= 60 GiB, then for every config "TAP:K" starts ONE throwaway vLLM container (name q4s1-vllm, --rm semantics via
# explicit rm, the image is never modified) with DFlash2 as the drafter and our patch applied inside the container
# (tools/q4m_dflash/vllm_patch/apply_patch.py), runs s1_driver.py against it (11 prompts, greedy, 256 tokens), copies the container
# log and stops it.  A watchdog stops the container when MemAvailable < 5 GiB or MAXMIN is exceeded.  On EVERY exit (also aborts and
# the watchdog) dgxi is NOT restarted (owner instruction: it stays down until the drafter work is over). Opt-in: RESTORE_DGXI=1 runs
# `docker compose -f docker/compose.q4m.yml up -d` from ~/src/dgx-infer-q4m-deploy (no build) at the end.
# No other container is touched.
#
#   s1_window.sh                       default CONFIGS="block_input:3 out_mean:3 block_input:7 out_mean:7"
#   CONFIGS="block_input:3" s1_window.sh
# env: RESTORE_DGXI (default 0), W (work dir, default ~/q4m-s1; must contain src/ = the repo subset, see s1_stage.sh), MAXMIN (default 150), PROMPTS,
#      KVD (target KV dtype, default fp8 as in vllm_window.sh), EXTRA (extra vllm serve args), EAGER (default 1: --enforce-eager, required
#      for the candidate / edge dumps: a FULL CUDA graph does not run the Python hooks), N (tokens, default 256), PREFIX_CACHE (default off)
set -u
W=${W:-$HOME/q4m-s1}
DEPLOY=$HOME/src/dgx-infer-q4m-deploy; COMPOSE="docker compose -f docker/compose.q4m.yml"
NAME=q4s1-vllm; ST=$W/status.txt; MAXMIN=${MAXMIN:-150}
IMAGE=vllm/vllm-openai:qwen4-arm64-cu132
CONFIGS=${CONFIGS:-"block_input:3 out_mean:3 block_input:7 out_mean:7"}
KVD=${KVD:-fp8}; EAGER=${EAGER:-1}; N=${N:-256}; PREFIX_CACHE=${PREFIX_CACHE:-0}; EXTRA=${EXTRA:-}
PROMPTS=${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4}
SRC=$W/src
mkdir -p "$W/dumps" "$W/results" "$W/logs"
log() { echo "$(date -Is) $*" | tee -a "$ST"; }
memavail() { awk '/^MemAvailable:/ {printf "%.1f", $2/1048576}' /proc/meminfo; }
[ -f "$SRC/tools/q4m_dflash/vllm_patch/apply_patch.py" ] || { echo "stage the repo subset first (s1_stage.sh): $SRC missing" >&2; exit 2; }
[ -d "$HOME/models/qwen4-dflash2" ] || { echo "no ~/models/qwen4-dflash2" >&2; exit 2; }
exec 9>/tmp/q4m-gpu.lock
log "waiting for /tmp/q4m-gpu.lock"; flock 9; log "lock acquired; MemAvailable $(memavail) GiB; configs: $CONFIGS"
WD=0
cleanup() {
  [ "$WD" != 0 ] && kill "$WD" 2>/dev/null
  docker logs $NAME > "$W/logs/last.vllm.log" 2>&1
  docker stop -t 60 $NAME >/dev/null 2>&1; docker rm $NAME >/dev/null 2>&1
  if [ "${RESTORE_DGXI:-0}" = 1 ]; then
    (cd "$DEPLOY" && $COMPOSE up -d) >> "$W/logs/dgxi_restore.log" 2>&1
    log "window end; vllm stopped; dgxi restored with up -d (rc=$?); MemAvailable $(memavail) GiB"
  else
    log "window end; vllm stopped; dgxi left DOWN (owner instruction; RESTORE_DGXI=1 restores it with up -d); MemAvailable $(memavail) GiB"
  fi
}
trap cleanup EXIT
(cd "$DEPLOY" && $COMPOSE down >/dev/null 2>&1)
for i in $(seq 1 90); do M=$(memavail); [ "${M%.*}" -ge 60 ] && break; sleep 10; done
[ "${M%.*}" -ge 60 ] || { log "ABORT: MemAvailable $M GiB < 60 after 15 min"; exit 20; }
docker rm -f $NAME >/dev/null 2>&1
log "dgxi down; containers running: [$(docker ps --format '{{.Names}}' | tr '\n' ' ')]; MemAvailable $(memavail) GiB"
START=$(date +%s)
( while sleep 5; do M=$(memavail)
    if [ "${M%.*}" -lt 5 ] || [ $(( $(date +%s) - START )) -gt $(( MAXMIN * 60 )) ]; then
      echo "$(date -Is) WATCHDOG fired (MemAvailable $M GiB, elapsed $(( $(date +%s) - START )) s)" >> "$ST"
      docker stop -t 30 $NAME >/dev/null 2>&1; kill -TERM $$ 2>/dev/null; break; fi
  done ) &
WD=$!
mkdir -p "$HOME/.cache/q4m-vllm"
RC=0
for CFG in $CONFIGS; do
  TAP=${CFG%%:*}; K=${CFG##*:}; LABEL=tap_${TAP}_k${K}
  D=$W/dumps/$LABEL; rm -rf "$D"; mkdir -p "$D"; chmod 777 "$D"; rm -f "$W/results/$LABEL.json"
  OPT=""; [ "$EAGER" = 1 ] && OPT="--enforce-eager"; [ "$PREFIX_CACHE" = 1 ] && OPT="$OPT --enable-prefix-caching" || OPT="$OPT --no-enable-prefix-caching"
  SPEC="{\"method\":\"dflash\",\"model\":\"/dflash2\",\"num_speculative_tokens\":$K}"
  log "[$LABEL] starting vllm: tap=$TAP k=$K eager=$EAGER kv=$KVD"
  docker run -d --name $NAME --gpus all --ipc=host --network host --ulimit memlock=-1 \
    -v "$HOME/models/qwen4-35b-a3b-nvfp4-lil":/model:ro -v "$HOME/models/qwen4-dflash2":/dflash2:ro \
    -v "$SRC/tools/q4m_dflash/vllm_patch":/patch:ro -v "$D":/dump -v "$HOME/.cache/q4m-vllm":/cache \
    -e HF_HOME=/cache/hf -e HF_HUB_OFFLINE=1 -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton \
    -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer -e Q4M_DFLASH_TAP="$TAP" -e Q4M_DFLASH_DUMP_DIR=/dump \
    --entrypoint bash $IMAGE -c "umask 000 && python3 /patch/apply_patch.py --root /usr/local/lib/python3.14/dist-packages/vllm && exec vllm serve /model \
    --served-model-name Qwen4-35B-A3B --port 8000 --trust-remote-code --quantization modelopt_mixed $OPT --tensor-parallel-size 1 \
    --max-model-len 16384 --gpu-memory-utilization 0.6 --disable-flashinfer-autotune --max-num-seqs 4 --max-num-batched-tokens 8192 \
    --kv-cache-dtype $KVD --attention-config.indexer_kv_dtype $KVD --speculative-config '$SPEC' $EXTRA" > "$W/cid" 2>&1
  t0=$(date +%s); ok=0
  while [ $(( $(date +%s) - t0 )) -lt 1500 ]; do
    [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:8000/health)" = 200 ] && { ok=1; break; }
    [ "$(docker inspect -f '{{.State.Running}}' $NAME 2>/dev/null)" != true ] && break; sleep 5
  done
  log "[$LABEL] ready=$ok after $(( $(date +%s) - t0 )) s; MemAvailable $(memavail) GiB"
  if [ $ok = 1 ]; then
    python3 "$SRC/tools/q4m_dflash/s1_driver.py" --base-url http://127.0.0.1:8000 --model Qwen4-35B-A3B --dump-dir "$D" \
      --out "$W/results/$LABEL.json" --label "$LABEL" --prompts "$PROMPTS" --n "$N" --src "$SRC" >> "$W/logs/$LABEL.driver.log" 2>&1
    log "[$LABEL] driver rc=$?"
  else
    RC=21
  fi
  docker logs $NAME > "$W/logs/$LABEL.vllm.log" 2>&1
  docker stop -t 60 $NAME >/dev/null 2>&1; docker rm $NAME >/dev/null 2>&1
  log "[$LABEL] vllm stopped; MemAvailable $(memavail) GiB"
  [ $ok = 1 ] || { log "ABORT: $LABEL did not come up, see $W/logs/$LABEL.vllm.log"; break; }
  sleep 20  # let the GPU memory settle before the next launch
done
exit $RC
