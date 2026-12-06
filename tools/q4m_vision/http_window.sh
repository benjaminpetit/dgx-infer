#!/usr/bin/env bash
# Phase V: the q4m server from the mounted tree (new build) on port 8010 inside the gate container, then tools/q4m_vision/http_vqa.py against it.
#   tools/q4m_vision/run_gpu_vis.sh http ours bash tools/q4m_vision/http_window.sh
set -u
O=build/q4m/vis
python3 -m server.launch_q4m --model /model --host 127.0.0.1 --port 8010 --log-requests --max-seq 32768 --kv-fmt bf16 --max-body-mib 64 \
  --opts '{"arena_mib":1024,"slots":4,"slot_ctx":16384}' > $O/http_server.log 2>&1 &
SP=$!
ok=0
for i in $(seq 1 240); do
  if python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=3).status == 200 else 1)" 2>/dev/null; then ok=1; break; fi
  kill -0 $SP 2>/dev/null || break
  sleep 2
done
rc=3
if [ $ok = 1 ]; then
  python3 tools/q4m_vision/http_vqa.py --base http://127.0.0.1:8010 --set $O/set --vllm $O/ref_cutlass/vqa.json --out $O/http_vqa.json
  rc=$?
fi
kill -TERM $SP 2>/dev/null
wait $SP 2>/dev/null
tail -5 $O/http_server.log
exit $rc
