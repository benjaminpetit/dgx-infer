#!/usr/bin/env bash
# S4 serving window INSIDE the container of tools/q4m_cuda/run_gpu_conc.sh (use DOCKER_OPTS="--network host -v $HOME/dgxi-ngram-q4m:/ngram:ro
# -v $HOME/models/qwen4-dflash2:/ckpt:ro"): the deployment layout of docker/compose.q4m.yml on the build in $BUILD, on port $PORT (default 8001; the production
# port 8000 is never used), drafter $DRAFTER = mtp | dflash through the server option `--drafter`, until /src/build/q4m/s4/STOP exists. Clients run outside.
cd /src
export PYTHONPATH=/src/${BUILD:-build/v7}:/src/tools/q4m_ref:/src
LABEL=${1:?label}
PORT=${PORT:-8001}
O=/src/build/q4m/s4
mkdir -p $O
rm -f $O/STOP $O/READY
SRVO=${SRV_OPTS:-'{"arena_mib":1024}'}  # PF: SRV_OPTS overrides the engine options (e.g. compute_chunk)
python3 -m server.launch_q4m --model /model --host 0.0.0.0 --port $PORT --log-requests --max-seq ${MAXSEQ:-524288} --kv-fmt bf16 --max-body-mib 64 \
  --opts "$SRVO" --ngram-table disk --ngram-sidecar /ngram/ple_q4m.sidecar --image-max-pixels 2457600 \
  --drafter ${DRAFTER:-mtp} --dflash-dir /ckpt > $O/$LABEL.server.log 2>&1 &
SP=$!
trap 'kill -TERM $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
for i in $(seq 1 360); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:$PORT/health)" = 200 ] && break
  kill -0 $SP 2>/dev/null || { echo "server died"; tail -20 $O/$LABEL.server.log; exit 21; }
  sleep 5
done
echo "server ready after $((i * 5)) s drafter=${DRAFTER:-mtp} port=$PORT build=${BUILD:-build/v7}"
touch $O/READY
while [ ! -f $O/STOP ] && kill -0 $SP 2>/dev/null; do sleep 5; done
curl -s http://127.0.0.1:$PORT/dgxi/cache > $O/$LABEL.cache.json 2>/dev/null
echo "server window end"
