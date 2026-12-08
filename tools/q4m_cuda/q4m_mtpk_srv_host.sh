#!/usr/bin/env bash
# usage: q4m_mtpk_srv_host.sh LABEL DRAFTER SAMPLED(0|1) MODELDIR SALT STEP...   STEP = quick | realistic | matrix | matrixc | agent
# One server window (deployment layout of docker/compose.q4m.yml, port 8001 only, build in ~/src/dgx-infer-q4m-k/build/main) under run_gpu_conc.sh (flock
# /tmp/q4m-gpu.lock, watchdog), clients in a throwaway container of the dgxi:q4m image against the recipe bench scripts in ~/q4m-recipe-bench/bench. Extra server
# environment through SRVENV="-e A=b -e C=d" (e.g. DGXI_AUTOK_CONSTS=old). Results: ~/q4m-recipe-bench/out_k_LABEL.
set -u
cd $HOME/src/dgx-infer-q4m-k
LABEL=$1; DRAFTER=$2; SAMPLED=$3; MD=$4; SALT=$5; shift 5
O=build/q4m/s4; PORT=8001; BASE=http://127.0.0.1:$PORT
OUT=$HOME/q4m-recipe-bench/out_k_$LABEL; mkdir -p $OUT $O
rm -f $O/STOP $O/READY
SE=""; [ "$SAMPLED" = 1 ] && SE="-e DGXI_DF_SAMPLED=1"
(MODEL=$MD DOCKER_OPTS="--network host -e BUILD=build/main -e PORT=$PORT -e DRAFTER=$DRAFTER -e MAXSEQ=524288 $SE ${SRVENV:-} -v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/models/qwen4-dflash2:/ckpt:ro" BUILD=build/main MAXMIN=${MAXMIN:-44} \
  tools/q4m_cuda/run_gpu_conc.sh k_$LABEL tools/q4m_dflash/s4_srv_w.sh k$LABEL > $OUT/window.log 2>&1) &
WP=$!
until [ -f $O/READY ]; do sleep 5; kill -0 $WP 2>/dev/null || { echo "window died"; tail $OUT/window.log; exit 1; }; done
echo "$(date -Is) server ready $LABEL drafter=$DRAFTER sampled=$SAMPLED model=$MD salt=$SALT"
run() { docker run --rm --name k-bench-$LABEL --network host -v $HOME/q4m-recipe-bench/bench:/bench:ro -v $OUT:/out -v $HOME/src/dgx-infer-q4m-k:/repo:ro -w /bench --entrypoint bash dgxi:q4m -c "$1"; }
for S in "$@"; do
  echo "$(date -Is) === $S"
  case $S in
    quick) run "python3 -u bench_quick.py /out/quick.json --url $BASE" > $OUT/quick.log 2>&1 ;;
    realistic) run "python3 -u bench_realistic.py /out/realistic.json --url $BASE --reps 8" > $OUT/realistic.log 2>&1 ;;
    matrix) run "python3 -u bench_matrix.py /out/matrix.json --url $BASE --contexts 1652 14283 44954 --concurrencies --salt $SALT" > $OUT/matrix.log 2>&1 ;;
    matrixc) run "python3 -u bench_matrix.py /out/matrixc.json --url $BASE --contexts --concurrencies 4 8 --salt $SALT" > $OUT/matrixc.log 2>&1 ;;
    agentnt) run "PYTHONPATH=/bench python3 -u /repo/tools/q4m_cuda/q4m_agent_long.py /out/agentnt.json --url $BASE --repo /repo --reps ${AREPS:-3} --salt $SALT --notools" > $OUT/agentnt.log 2>&1 ;;
    agent) run "PYTHONPATH=/bench python3 -u /repo/tools/q4m_cuda/q4m_agent_long.py /out/agent.json --url $BASE --repo /repo --reps ${AREPS:-3} --salt $SALT" > $OUT/agent.log 2>&1 ;;
  esac
  echo "$(date -Is) === $S rc=$?"
done
curl -s $BASE/dgxi/cache > $OUT/cache_end.json
touch $O/STOP
wait $WP
cp $O/k$LABEL.server.log $OUT/server.log
echo "$(date -Is) window closed"
