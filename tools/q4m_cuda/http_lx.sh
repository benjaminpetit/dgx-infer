#!/usr/bin/env bash
# LX HTTP window: starts the q4m server (server.launch_q4m, port 8123, inside the run_q4m.sh container, no published port) and runs the gate client.
# Start through run_lx.sh (lock, floor, watchdog); it runs INSIDE the container (cwd /src):
#   tools/q4m_cuda/run_lx.sh http1 bash tools/q4m_cuda/http_lx.sh <max-seq> <out.json> [server args...]
set -u
MS=${1:?max-seq}; OUT=${2:?out}; shift 2
python3 -m server.launch_q4m --model /model --host 127.0.0.1 --port 8123 --max-seq "$MS" --kv-fmt bf16 --max-body-mib 64 --log-requests "$@" > "${OUT%.json}.server.log" 2>&1 &
SP=$!
for i in $(seq 1 240); do
  python3 -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8123/health', timeout=3)" 2>/dev/null && break
  kill -0 $SP 2>/dev/null || { echo "server died"; tail -20 "${OUT%.json}.server.log"; exit 3; }
  sleep 5
done
python3 tools/q4m_cuda/q4m_lx_http.py --base http://127.0.0.1:8123 --max-seq "$MS" --json "$OUT"
rc=$?
kill -TERM $SP 2>/dev/null
wait $SP 2>/dev/null
exit $rc
