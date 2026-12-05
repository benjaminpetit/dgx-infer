#!/usr/bin/env bash
# Q9b: one serving-benchmark window INSIDE the container of tools/q4m_cuda/run_gpu_conc.sh (lock, 60 GiB MemAvailable floor and watchdog are the wrapper's).
# Starts the server of THIS tree (PLE-on-disk deployment config of docker/compose.q4m.yml: 524288 context, bf16 KV, sidecar, slots 4 / slot_ctx 131072 from
# RECOMMENDED_OPTS) on the build in $SO (a directory with _dgxi_q4m*.so), runs tools/bench/conc_bench.py, stops the server.
#   DOCKER_OPTS="-v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/q4m-conc:/conc" tools/q4m_cuda/run_gpu_conc.sh LABEL \
#       env SO=/src/build/q4m_build OPTS='{"compute_chunk":4096}' LEVELS=1,2,4,8 TEMPS=0,0.7 tools/q4m_cuda/c9b_bench_window.sh LABEL
set -u
LABEL=${1:?label}
SO=${SO:-/src/build/q4m_build}
OPTS=${OPTS:-"{}"}
LEVELS=${LEVELS:-1,2,4,8}
TEMPS=${TEMPS:-0,0.7}
OUT=${OUT:-/src/build/q4m/c9b/results}
mkdir -p "$OUT" /src/build/q4m/c9b
export PYTHONPATH=$SO:/src/tools/q4m_ref:/src
LOG=/src/build/q4m/c9b/$LABEL.server.log
FULL=$(python3 -c "import json,sys; d={'arena_mib':1024}; d.update(json.loads(sys.argv[1])); print(json.dumps(d))" "$OPTS")
python3 -m server.launch_q4m --model /model --host 127.0.0.1 --port 8000 --log-requests --max-seq 524288 --kv-fmt bf16 --max-body-mib 64 \
  --opts "$FULL" --ngram-table disk --ngram-sidecar /ngram/ple_q4m.sidecar > "$LOG" 2>&1 &
SP=$!
trap 'kill -TERM $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
for i in $(seq 1 360); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:8000/health)" = 200 ] && break
  kill -0 $SP 2>/dev/null || { echo "server died"; tail -20 "$LOG"; exit 21; }
  sleep 5
done
echo "server ready after $((i * 5)) s opts=$FULL build=$SO"
python3 /conc/conc_bench.py run --base-url http://127.0.0.1:8000/v1 --model Qwen4-35B-A3B --prompts /conc/prompts.json --levels "$LEVELS" --temps "$TEMPS" \
  --per-slot 16 --label "$LABEL" --out "$OUT"
rc=$?
curl -s http://127.0.0.1:8000/dgxi/slots > /src/build/q4m/c9b/$LABEL.slots.json 2>/dev/null
exit $rc
