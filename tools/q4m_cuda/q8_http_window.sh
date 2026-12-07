#!/usr/bin/env bash
# Q8 live gates, run INSIDE the GPU container of tools/q4m_cuda/run_gpu_q8.sh (cwd /src, model /model, goldens /goldens): starts the q4m server on
# 127.0.0.1:8011 (the same flags as docker/compose.q4m.yml; no compose service is touched), runs the Q7 HTTP gates (greedy == in-engine ids, reuse == cold,
# bad requests, cancel) and the live conformance tests against it, reads /dgxi/cache, stops the server.
#   tools/q4m_cuda/run_gpu_q8.sh http bash tools/q4m_cuda/q8_http_window.sh
set -u
export PYTHONPATH=$PYTHONPATH:/src  # the wrapper set /src/$BUILD:/src/tools/q4m_ref
OUT=build/q4m/q8
BASE=http://127.0.0.1:8011
python3 -m server --model /model --host 127.0.0.1 --port 8011 --log-requests --max-seq 131072 --kv-fmt bf16 > $OUT/http_server.log 2>&1 &
SP=$!
ok=0
for i in $(seq 1 180); do
  if python3 - <<EOF
import urllib.request, sys
try:
    sys.exit(0 if b'"ok"' in urllib.request.urlopen("$BASE/health", timeout=3).read() else 1)
except Exception:
    sys.exit(1)
EOF
  then ok=1; break; fi
  sleep 2
done
if [ $ok != 1 ]; then echo "server did not become healthy"; tail -30 $OUT/http_server.log; kill $SP; exit 3; fi
echo "server healthy"; grep -E "prefix cache budget|memory after warm-up" $OUT/http_server.log
rc=0
for g in greedy reuse bad; do
  python3 tools/q4m_cuda/q4m_http_gates.py $g --base $BASE --json $OUT/h_$g.json || rc=1
done
python3 tools/q4m_cuda/q4m_http_gates.py cancel --base $BASE --tokens 8000 --json $OUT/h_cancel_stream.json || rc=1
python3 tools/q4m_cuda/q4m_http_gates.py cancel --base $BASE --tokens 57000 --during-prefill --delay 3 --limit 10 --json $OUT/h_cancel_prefill.json || rc=1
python3 tools/q4m_cuda/q4m_http_gates.py long --base $BASE --tokens 60000 --n 64 --followup --json $OUT/h_long60.json || rc=1
python3 - <<EOF > $OUT/h_cache.json
import json, urllib.request
d = json.load(urllib.request.urlopen("$BASE/dgxi/cache", timeout=10))
print(json.dumps(d, indent=1))
EOF
python3 -c "import json; d=json.load(open('$OUT/h_cache.json')); print('/dgxi/cache:', {k: v for k, v in d.items() if k != 'list'}); print('entries:', [(e['rows'], e['protected'], e['live']) for e in d['list']])"
DGXI_BASE_URL=$BASE DGXI_SERVED_NAME=Qwen4-35B-A3B python3 -m pytest -q tests/conformance > $OUT/conformance_live.log 2>&1 || rc=1
tail -3 $OUT/conformance_live.log
kill -TERM $SP
wait $SP
echo "rc=$rc"
exit $rc
