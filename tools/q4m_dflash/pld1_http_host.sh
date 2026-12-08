#!/usr/bin/env bash
# PLD1 HTTP window (docs/qwen4_results.md "PLD1"): serve the build in $BUILD in the deployment layout on :8001 (tools/q4m_dflash/s4_srv_w.sh, drafter dflash, DGXI_DF_SAMPLED=1,
# adaptive + screening at their defaults) in ONE GPU window with DGXI_PLD=$PLD (1 = greedy PLD on, 0 = off), and run steps from the host.
#   [PLD=1] [EXTRA_ENV="-e DGXI_PLD_SKIP=0"] BUILD=build/main MAXMIN=44 tools/q4m_dflash/pld1_http_host.sh LABEL STEP...
#   STEP = exact (greedy token ids of every edit task, thinking on / off: pld_exact.py dump --all) | edit (pld_edit_tasks.py greedy configs, $BUDGET_S seconds)
#        | realistic (bench_realistic --reps $REPS, default 8) | quick (bench_quick, recipe rows) | greedy | seq | conc (the S4 HTTP gates against build/q4m/s4/ref.json)
#        | hold (wait until build/q4m/s4/HOLD_DONE exists: a client elsewhere, tool-eval-bench from the Mac, drives the server)
# Results: $HOME/pld-dumps/pld1/LABEL/*.json (outside git); server log build/q4m/s4/LABEL.server.log (the "pld[live ...]" counters are in the request log lines).
set -u
cd "$(dirname "$0")/../.."
LABEL=${1:?label}; shift
PLD=${PLD:-1}
O=build/q4m/s4
PORT=8001
BASE=http://127.0.0.1:$PORT
D=$HOME/pld-dumps/pld1/$LABEL
mkdir -p $O $D $HOME/q4m-recipe-bench/out_s4_$LABEL
rm -f $O/STOP $O/READY $O/HOLD_DONE
ENVS="-e DGXI_DF_SAMPLED=1 -e DGXI_PLD=$PLD ${EXTRA_ENV:-}"
(DOCKER_OPTS="--network host -e BUILD=${BUILD:-build/main} -e PORT=$PORT -e DRAFTER=dflash -e MAXSEQ=${MAXSEQ:-524288} $ENVS -v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/models/qwen4-dflash2:/ckpt:ro" \
  BUILD=${BUILD:-build/main} MAXMIN=${MAXMIN:-44} tools/q4m_cuda/run_gpu_conc.sh pld1_$LABEL tools/q4m_dflash/s4_srv_w.sh $LABEL > $O/$LABEL.window.log 2>&1) &
WP=$!
until [ -f $O/READY ]; do sleep 5; kill -0 $WP 2>/dev/null || { echo "window died"; tail $O/$LABEL.window.log; exit 1; }; done
echo "$(date -Is) server ready ($LABEL, PLD=$PLD, $BASE)"
for S in "$@"; do
  echo "$(date -Is) === $S"
  case $S in
    exact)     python3 tools/q4m_dflash/pld_exact.py dump --all --base $BASE --repo $PWD --out $D/exact_pld$PLD.json > $O/${LABEL}_exact.log 2>&1 ;;
    realistic) docker run --rm --name pld1-recipe-real-$LABEL --network host -v $HOME/q4m-recipe-bench/bench:/bench:ro -v $HOME/q4m-recipe-bench/out_s4_$LABEL:/out -w /bench --entrypoint bash dgxi:q4m \
                 -c "python3 -u bench_realistic.py /out/realistic.json --url $BASE --reps ${REPS:-8}" > $O/${LABEL}_realistic.log 2>&1 ;;
    quick)     docker run --rm --name pld1-recipe-quick-$LABEL --network host -v $HOME/q4m-recipe-bench/bench:/bench:ro -v $HOME/q4m-recipe-bench/out_s4_$LABEL:/out -w /bench --entrypoint bash dgxi:q4m \
                 -c "python3 -u bench_quick.py /out/quick.json --url $BASE" > $O/${LABEL}_quick.log 2>&1 ;;
    edit)      python3 tools/q4m_dflash/pld_edit_tasks.py --base $BASE --repo $PWD --out $D/edit_results.json --budget-s ${BUDGET_S:-1500} --only-config ${CONFIGS:-greedy_nothink,greedy_think} > $O/${LABEL}_edit.log 2>&1 ;;
    greedy)    python3 tools/q4m_cuda/q4m_http_gates.py greedy --base $BASE --json $O/${LABEL}_h_greedy.json > $O/${LABEL}_greedy.log 2>&1 ;;
    seq)       python3 tools/q4m_dflash/s4_http.py seq --base $BASE --ref $O/ref.json --json $O/${LABEL}_seq.json > $O/${LABEL}_seq.log 2>&1 ;;
    conc)      python3 tools/q4m_dflash/s4_http.py conc --base $BASE --ref $O/ref.json --json $O/${LABEL}_conc.json > $O/${LABEL}_conc.log 2>&1 ;;
    hold)      until [ -f $O/HOLD_DONE ] || [ -f $O/STOP ] || ! kill -0 $WP 2>/dev/null; do sleep 10; done ;;
  esac
  echo "$(date -Is) === $S rc=$?"
done
touch $O/STOP
wait $WP
echo "$(date -Is) window closed"
