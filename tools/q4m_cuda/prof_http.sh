#!/usr/bin/env bash
# nsys of the HTTP server under one request (inside run_gpu_prof.sh): the server runs under `nsys launch`, the client warms it up with two short
# requests, then `nsys start` / one 192-token request / `nsys stop`. Falls back to profiling the whole server lifetime when the session flow fails.
. /src/tools/q4m_cuda/prof_env.sh
cd /src
mkdir -p prof/nsys prof/logs
ARGS="--model /model --host 127.0.0.1 --port 8000 --max-seq 16384 --kv-fmt bf16 --cache-gib 1 --log-requests"
SESS=httpprof
$NSYS launch --session-new=$SESS --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-graph-trace=node python3 -m server $ARGS > prof/logs/http_server.log 2>&1 &
SPID=$!
python3 tools/q4m_cuda/prof_http_client.py --port 8000 --n 192 \
  --before "$NSYS start --session=$SESS --output=/src/prof/nsys/http --force-overwrite=true" \
  --after "$NSYS stop --session=$SESS" > prof/logs/http_client.log 2>&1
echo "client rc=$?"
$NSYS shutdown --session=$SESS --kill sigterm 2>&1 | tail -2
sleep 5
kill -TERM $SPID 2>/dev/null
wait $SPID 2>/dev/null
ls -la prof/nsys | grep http
if ! ls prof/nsys/http*.nsys-rep >/dev/null 2>&1; then
  echo "session flow produced no report: falling back to a whole-lifetime profile"
  $NSYS profile -o prof/nsys/http_full --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-graph-trace=node --force-overwrite=true --kill=sigterm \
    python3 -m server $ARGS > prof/logs/http_server2.log 2>&1 &
  S2=$!
  python3 tools/q4m_cuda/prof_http_client.py --port 8000 --n 192 > prof/logs/http_client2.log 2>&1
  kill -INT $S2
  wait $S2
fi
tail -12 prof/logs/http_client.log
tail -5 prof/logs/http_server.log
