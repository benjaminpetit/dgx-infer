#!/usr/bin/env bash
# S3 (copy of s2_recipe_host.sh): serve the build in $BUILD with drafter DRAFTER = mtp | dflash in one GPU window (tools/q4m_cuda/m1_srv_w.sh, the deployment layout) and run the recipe's frozen
# bench scripts UNCHANGED from a throwaway container (docs/recipe_bench.md). Usage (box, work dir): BUILD=build/v7 tools/q4m_dflash/s2_recipe_host.sh LABEL DRAFTER STEP...
#   STEP = quick | realistic | quality
set -u
cd "$(dirname "$0")/../.."
LABEL=${1:?label}; DRAFTER=${2:?mtp|dflash}; shift 2
O=build/q4m/m1   # m1_srv_w.sh keeps its READY / STOP files and logs here
OUT=$HOME/q4m-recipe-bench/out_s3_$LABEL
mkdir -p $O $OUT
rm -f $O/STOP $O/READY
(DOCKER_OPTS="--network host -v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/models/qwen4-dflash2:/ckpt:ro -e DGXI_SPEC_DRAFTER=$DRAFTER -e DGXI_DFLASH_DIR=/ckpt -e BUILD=${BUILD:-build/v7} ${EXTRA_OPTS:-}" BUILD=${BUILD:-build/v7} MAXMIN=${MAXMIN:-120} \
  tools/q4m_cuda/run_gpu_conc.sh s3_$LABEL tools/q4m_cuda/m1_srv_w.sh $LABEL > $O/$LABEL.window.log 2>&1) &
WP=$!
until [ -f $O/READY ]; do sleep 5; kill -0 $WP 2>/dev/null || { echo "window died"; tail $O/$LABEL.window.log; exit 1; }; done
echo "$(date -Is) server ready ($LABEL, drafter=$DRAFTER)"
for S in "$@"; do
  case $S in quick) CMD="bench_quick.py /out/quick.json";; realistic) CMD="bench_realistic.py /out/realistic.json";; quality) CMD="gate_quality.py /out/quality.json";; esac
  echo "$(date -Is) === $S"
  docker run --rm --name s3-recipe-bench-$LABEL --network host -v $HOME/q4m-recipe-bench/bench:/bench:ro -v $OUT:/out -w /bench --entrypoint bash dgxi:q4m \
    -c "python3 -u $CMD --url http://127.0.0.1:8000" > $OUT/$S.log 2>&1
  echo "$(date -Is) === $S rc=$?"
done
touch $O/STOP
wait $WP
echo "$(date -Is) window closed"
