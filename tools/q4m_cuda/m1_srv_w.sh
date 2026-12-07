#!/usr/bin/env bash
# M1 serving window INSIDE the container of tools/q4m_cuda/run_gpu_conc.sh (lock, 60 GiB floor, watchdog are the wrapper's; use DOCKER_OPTS="--network host
# -v $HOME/dgxi-ngram-q4m:/ngram:ro -e DGXI_SPEC_Q=0|1"): the deployment layout of docker/compose.q4m.yml (524288 context, bf16 KV, PLE table on disk, 4 slots,
# images) on the build in $BUILD, port 8000 of the host, until /src/build/q4m/m1/STOP exists. Clients run outside (m1_recipe_host.sh).
cd /src
export PYTHONPATH=/src/${BUILD:-build/v7}:/src/tools/q4m_ref:/src
LABEL=${1:?label}
O=/src/build/q4m/m1
mkdir -p $O
rm -f $O/STOP $O/READY
python3 -m server.launch_q4m --model /model --host 0.0.0.0 --port 8000 --log-requests --max-seq 524288 --kv-fmt bf16 --max-body-mib 64 \
  --opts '{"arena_mib":1024}' --ngram-table disk --ngram-sidecar /ngram/ple_q4m.sidecar --image-max-pixels 2457600 > $O/$LABEL.server.log 2>&1 &
SP=$!
trap 'kill -TERM $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
for i in $(seq 1 360); do
  [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://127.0.0.1:8000/health)" = 200 ] && break
  kill -0 $SP 2>/dev/null || { echo "server died"; tail -20 $O/$LABEL.server.log; exit 21; }
  sleep 5
done
echo "server ready after $((i * 5)) s SPEC_Q=${DGXI_SPEC_Q:-unset} build=${BUILD:-build/v7}"
touch $O/READY
while [ ! -f $O/STOP ] && kill -0 $SP 2>/dev/null; do sleep 5; done
curl -s http://127.0.0.1:8000/dgxi/slots > $O/$LABEL.slots.json 2>/dev/null
echo "server window end"
