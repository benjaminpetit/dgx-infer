#!/usr/bin/env bash
# S4: serve the build in $BUILD with drafter DRAFTER = mtp | dflash on port 8001 in one GPU window (tools/q4m_dflash/s4_srv_w.sh, a throwaway container named
# q4mconc-run-<pid>; port 8000 / the production service is never touched) and run the HTTP gates from the host. Usage (box, work dir):
#   [MAXSEQ=131072] BUILD=build/v7 tools/q4m_dflash/s4_http_host.sh LABEL DRAFTER STEP...
#   EXTRA_DOCKER="-e DGXI_DF_ADAPT=0" adds container env (A2: the fixed-k window).
#   STEP = greedy | reuse | bad | seq | conc | quick | realistic (A3: bench_realistic --reps $REPS, default 8)
# (DRAFTER, PORT and MAXSEQ reach the container through -e: run_gpu_conc.sh does not forward the environment)
set -u
cd "$(dirname "$0")/../.."
LABEL=${1:?label}; DRAFTER=${2:?mtp|dflash}; shift 2
O=build/q4m/s4
PORT=8001
BASE=http://127.0.0.1:$PORT
mkdir -p $O $HOME/q4m-recipe-bench/out_s4_$LABEL
rm -f $O/STOP $O/READY
(DOCKER_OPTS="--network host -e BUILD=${BUILD:-build/v8} -e PORT=$PORT -e DRAFTER=$DRAFTER -e MAXSEQ=${MAXSEQ:-524288} ${EXTRA_DOCKER:-} -v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/models/qwen4-dflash2:/ckpt:ro" BUILD=${BUILD:-build/v8} MAXMIN=${MAXMIN:-120} \
  tools/q4m_cuda/run_gpu_conc.sh s4_$LABEL tools/q4m_dflash/s4_srv_w.sh $LABEL > $O/$LABEL.window.log 2>&1) &
WP=$!
until [ -f $O/READY ]; do sleep 5; kill -0 $WP 2>/dev/null || { echo "window died"; tail $O/$LABEL.window.log; exit 1; }; done
echo "$(date -Is) server ready ($LABEL, drafter=$DRAFTER, $BASE)"
for S in "$@"; do
  echo "$(date -Is) === $S"
  case $S in
    greedy|reuse|bad) python3 tools/q4m_cuda/q4m_http_gates.py $S --base $BASE --json $O/${LABEL}_h_$S.json > $O/${LABEL}_$S.log 2>&1 ;;
    seq)   python3 tools/q4m_dflash/s4_http.py seq --base $BASE --ref $O/ref.json --json $O/${LABEL}_seq.json > $O/${LABEL}_seq.log 2>&1 ;;
    conc)  python3 tools/q4m_dflash/s4_http.py conc --base $BASE --ref $O/ref.json --json $O/${LABEL}_conc.json > $O/${LABEL}_conc.log 2>&1 ;;
    quick) docker run --rm --name s4-recipe-bench-$LABEL --network host -v $HOME/q4m-recipe-bench/bench:/bench:ro -v $HOME/q4m-recipe-bench/out_s4_$LABEL:/out -w /bench --entrypoint bash dgxi:q4m \
             -c "python3 -u bench_quick.py /out/quick.json --url $BASE" > $O/${LABEL}_quick.log 2>&1 ;;
    realistic) docker run --rm --name s4-recipe-real-$LABEL --network host -v $HOME/q4m-recipe-bench/bench:/bench:ro -v $HOME/q4m-recipe-bench/out_s4_$LABEL:/out -w /bench --entrypoint bash dgxi:q4m \
             -c "python3 -u bench_realistic.py /out/realistic.json --url $BASE --reps ${REPS:-8}" > $O/${LABEL}_realistic.log 2>&1 ;;
  esac
  echo "$(date -Is) === $S rc=$?"
done
touch $O/STOP
wait $WP
echo "$(date -Is) window closed"
