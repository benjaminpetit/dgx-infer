#!/usr/bin/env bash
# usage: sampled_host.sh LABEL DRAFTER SAMPLED(0|1) SALT
set -u
cd $HOME/src/dgx-infer-q4m-main
LABEL=$1; DRAFTER=$2; SAMPLED=$3; SALT=$4
O=build/q4m/s4; PORT=8001; BASE=http://127.0.0.1:$PORT
OUT=$HOME/q4m-recipe-bench/out_cbs8_$LABEL; mkdir -p $OUT $O
rm -f $O/STOP $O/READY
SE=""; [ "$SAMPLED" = 1 ] && SE="-e DGXI_DF_SAMPLED=1"
(DOCKER_OPTS="--network host -e BUILD=build/main -e PORT=$PORT -e DRAFTER=$DRAFTER -e MAXSEQ=524288 $SE -v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/models/qwen4-dflash2:/ckpt:ro" BUILD=build/main MAXMIN=170 WAIT_AVAIL_MIN=30 \
  tools/q4m_cuda/run_gpu_conc.sh cbs8_$LABEL tools/q4m_dflash/s4_srv_w.sh cbs8$LABEL > $OUT/window.log 2>&1) &
WP=$!
until [ -f $O/READY ]; do sleep 5; kill -0 $WP 2>/dev/null || { echo "window died"; tail $OUT/window.log; exit 1; }; done
echo "$(date -Is) server ready $LABEL drafter=$DRAFTER sampled=$SAMPLED salt=$SALT"
run() { docker run --rm --name cbs8-bench-$LABEL --network host -v $HOME/q4m-recipe-bench/bench:/bench:ro -v $OUT:/out -w /bench --entrypoint bash dgxi:q4m -c "$1"; }
for S in realistic8; do
  echo "$(date -Is) === $S"
  case $S in
    quick) run "python3 -u bench_quick.py /out/quick.json --url $BASE" > $OUT/quick.log 2>&1 ;;
    realistic8) run "python3 -u bench_realistic.py /out/realistic.json --url $BASE --reps 8" > $OUT/realistic.log 2>&1 ;;
    matrix) run "python3 -u bench_matrix.py /out/matrix.json --url $BASE --contexts 1652 14283 44954 --concurrencies 4 --salt $SALT" > $OUT/matrix.log 2>&1 ;;
  esac
  echo "$(date -Is) === $S rc=$?"
done
curl -s $BASE/dgxi/cache > $OUT/cache_end.json
touch $O/STOP
wait $WP
cp $O/cbs8$LABEL.server.log $OUT/server.log
echo "$(date -Is) window closed"
