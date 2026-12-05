#!/usr/bin/env bash
# Q9: the concurrency benchmark against OUR server, run INSIDE the GPU container of tools/q4m_cuda/run_gpu_conc.sh (cwd /src, model /model, the vLLM
# benchmark's prompt file mounted at /prompts/prompts.json: DOCKER_OPTS="-v $HOME/q4m-conc:/prompts:ro"). Starts the q4m server on 127.0.0.1:8011 (the flags
# of docker/compose.q4m.yml; no compose service is touched), runs tools/bench/conc_bench.py at the levels / temperatures asked, stops the server.
#   TAG=conc_s4 OPTS='{"slots":4}' LEVELS=1,2,4,8 TEMPS=0,0.7 tools/q4m_cuda/run_gpu_conc.sh bench bash tools/q4m_cuda/conc_serve_window.sh
set -u
export PYTHONPATH=$PYTHONPATH:/src
TAG=${TAG:-conc}
OUT=build/q4m/conc
mkdir -p $OUT/results
BASE=http://127.0.0.1:8011
OPTS=${OPTS:-"{}"}
python3 -m server.launch_q4m --model /model --host 127.0.0.1 --port 8011 --log-requests --max-seq ${MAX_SEQ:-131072} --kv-fmt bf16 --opts "$OPTS" ${EXTRA:-} \
  > $OUT/server_$TAG.log 2>&1 &
SP=$!
ok=0
for i in $(seq 1 400); do
  if python3 - <<EOF
import urllib.request, sys
try:
    sys.exit(0 if b'"ok"' in urllib.request.urlopen("$BASE/health", timeout=3).read() else 1)
except Exception:
    sys.exit(1)
EOF
  then ok=1; break; fi
  if ! kill -0 $SP 2>/dev/null; then break; fi
  sleep 3
done
if [ $ok != 1 ]; then echo "server did not become healthy"; tail -30 $OUT/server_$TAG.log; kill $SP 2>/dev/null; exit 3; fi
echo "server healthy"; grep -E "prefix cache budget|memory after warm-up|slots" $OUT/server_$TAG.log | head
python3 tools/bench/conc_bench.py run --base-url $BASE/v1 --model Qwen4-35B-A3B --prompts /prompts/prompts.json --levels "${LEVELS:-1,2,4,8}" \
  --temps "${TEMPS:-0,0.7}" --per-slot ${PER_SLOT:-16} --label "$TAG" --out $OUT/results/
rc=$?
python3 - <<EOF > $OUT/slots_$TAG.json
import json, urllib.request
print(json.dumps({"slots": json.load(urllib.request.urlopen("$BASE/dgxi/slots", timeout=10)), "cache": json.load(urllib.request.urlopen("$BASE/dgxi/cache", timeout=10))}, indent=1))
EOF
kill -TERM $SP
wait $SP
echo "bench rc=$rc"
exit $rc
