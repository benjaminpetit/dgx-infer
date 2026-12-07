#!/usr/bin/env bash
# M1 (docs/qwen4_results.md "M1"): serve the build in $BUILD with M1 on / off (SPECQ = 1 / 0) in one GPU window and run the recipe's frozen bench scripts UNCHANGED
# from a throwaway container (they execute model-written Python: containers only). Usage (box, work dir): BUILD=build/v7 tools/q4m_cuda/m1_recipe_host.sh LABEL SPECQ STEP...
#   STEP = quick | realistic | quality ;  after the steps the script waits for build/q4m/m1/HOLD to disappear (touch it to keep the server for other clients), then stops the window.
set -u
cd "$(dirname "$0")/../.."
LABEL=${1:?label}; SPECQ=${2:?0|1}; shift 2
O=build/q4m/m1
OUT=$HOME/q4m-recipe-bench/out_m1_$LABEL
mkdir -p $O $OUT
rm -f $O/STOP $O/READY
(DOCKER_OPTS="--network host -v $HOME/dgxi-ngram-q4m:/ngram:ro -e DGXI_SPEC_Q=$SPECQ" BUILD=${BUILD:-build/v7} MAXMIN=${MAXMIN:-240} \
  tools/q4m_cuda/run_gpu_conc.sh m1_$LABEL tools/q4m_cuda/m1_srv_w.sh $LABEL > $O/$LABEL.window.log 2>&1) &
WP=$!
until [ -f $O/READY ]; do sleep 5; kill -0 $WP 2>/dev/null || { echo "window died"; tail $O/$LABEL.window.log; exit 1; }; done
echo "$(date -Is) server ready ($LABEL, SPEC_Q=$SPECQ)"
for S in "$@"; do
  case $S in quick) CMD="bench_quick.py /out/quick.json";; realistic) CMD="bench_realistic.py /out/realistic.json";; quality) CMD="gate_quality.py /out/quality.json";; esac
  echo "$(date -Is) === $S"
  docker run --rm --name m1-recipe-bench-$LABEL --network host -v $HOME/q4m-recipe-bench/bench:/bench:ro -v $OUT:/out -w /bench --entrypoint bash dgxi:q4m \
    -c "python3 -u $CMD --url http://127.0.0.1:8000" > $OUT/$S.log 2>&1
  echo "$(date -Is) === $S rc=$?"
done
while [ -f $O/HOLD ]; do sleep 10; done
touch $O/STOP
wait $WP
echo "$(date -Is) window closed"
