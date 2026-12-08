#!/usr/bin/env bash
# PLD shadow window (docs/qwen4_pld_shadow.md): serve the build in $BUILD in the deployment layout on :8001 (tools/q4m_dflash/s4_srv_w.sh, drafter dflash,
# DGXI_DF_SAMPLED=1, adaptive + screening at their defaults) in ONE GPU window with DGXI_PLD_SHADOW=$PLD (1 = shadow on, 0 = off), and run steps from the host.
#   [PLD=1] BUILD=build/main MAXMIN=44 tools/q4m_dflash/pld_http_host.sh LABEL STEP...
#   STEP = exact (greedy dump for the on / off comparison) | realistic (bench_realistic --reps $REPS, default 8) | edit (pld_edit_tasks.py, $BUDGET_S seconds, $CONFIGS)
#        | hold (wait until build/q4m/s4/HOLD_DONE exists: a client elsewhere (tool-eval-bench from the Mac) drives the server)
# Dumps (per-request .pld files, outside git) go to $HOME/pld-dumps/LABEL/<step>/ ; the server log with the [pld] lines to build/q4m/s4/LABEL.server.log.
set -u
cd "$(dirname "$0")/../.."
LABEL=${1:?label}; shift
PLD=${PLD:-1}
O=build/q4m/s4
PORT=8001
BASE=http://127.0.0.1:$PORT
D=$HOME/pld-dumps/$LABEL
mkdir -p $O $D $HOME/q4m-recipe-bench/out_s4_$LABEL
rm -f $O/STOP $O/READY $O/HOLD_DONE
ENVS="-e DGXI_DF_SAMPLED=1 -e DGXI_PLD_SHADOW=$PLD -e DGXI_PLD_MARKERS=248068,248069,248058,248059 -e DGXI_PLD_DUMP=/pld -v $D:/pld"
(DOCKER_OPTS="--network host -e BUILD=${BUILD:-build/main} -e PORT=$PORT -e DRAFTER=dflash -e MAXSEQ=${MAXSEQ:-524288} $ENVS -v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/models/qwen4-dflash2:/ckpt:ro" \
  BUILD=${BUILD:-build/main} MAXMIN=${MAXMIN:-44} tools/q4m_cuda/run_gpu_conc.sh pld_$LABEL tools/q4m_dflash/s4_srv_w.sh $LABEL > $O/$LABEL.window.log 2>&1) &
WP=$!
until [ -f $O/READY ]; do sleep 5; kill -0 $WP 2>/dev/null || { echo "window died"; tail $O/$LABEL.window.log; exit 1; }; done
echo "$(date -Is) server ready ($LABEL, PLD=$PLD, $BASE)"
mkdir -p $D/warmup; mv $D/req*.pld $D/warmup/ 2>/dev/null
for S in "$@"; do
  echo "$(date -Is) === $S"
  case $S in
    exact)     python3 tools/q4m_dflash/pld_exact.py dump --base $BASE --repo $PWD --out $D/exact_pld$PLD.json > $O/${LABEL}_exact.log 2>&1 ;;
    realistic) docker run --rm --name pld-recipe-real-$LABEL --network host -v $HOME/q4m-recipe-bench/bench:/bench:ro -v $HOME/q4m-recipe-bench/out_s4_$LABEL:/out -w /bench --entrypoint bash dgxi:q4m \
                 -c "python3 -u bench_realistic.py /out/realistic.json --url $BASE --reps ${REPS:-8}" > $O/${LABEL}_realistic.log 2>&1 ;;
    edit)      python3 tools/q4m_dflash/pld_edit_tasks.py --base $BASE --repo $PWD --out $HOME/pld-dumps/edit_results.json --budget-s ${BUDGET_S:-1500} ${CONFIGS:+--only-config $CONFIGS} > $O/${LABEL}_edit.log 2>&1 ;;
    hold)      until [ -f $O/HOLD_DONE ] || [ -f $O/STOP ] || ! kill -0 $WP 2>/dev/null; do sleep 10; done ;;
  esac
  echo "$(date -Is) === $S rc=$?"
  mkdir -p $D/$S; mv $D/req*.pld $D/$S/ 2>/dev/null
done
touch $O/STOP
wait $WP
echo "$(date -Is) window closed"
