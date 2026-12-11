#!/usr/bin/env bash
# TC1 HTTP window (docs/qwen4_tc_stage1_plan.md steps 6 / 7): copy of qb_http_host.sh with DGXI_TC_ROWS=$TC, the compose defaults (QB=1), and a
# `quality` step (recipe gate_quality.py). TC=1|0 tools/q4m_cuda/tc1_http_host.sh LABEL STEP...
# QB HTTP window (docs/qwen4_results.md "QB"; copy of pld2_http_host.sh with DGXI_QSA_ONEPASS=$ONEPASS)
# Derived from: PLD2 HTTP window: the deployment layout on :8001 (s4_srv_w.sh, drafter dflash, DGXI_DF_SAMPLED=0 so sampled requests run on the 1207 MTP,
# DGXI_PLD=$PLD for greedy DFlash, DGXI_PLD_MTP=$PLDMTP for PLD cycles inside the MTP solo cycle, optional shadow SHADOW=1) in ONE GPU window, steps run from the host.
#   [PLD=1] [PLDMTP=0|1] [SHADOW=0|1] [EXTRA_ENV="-e A=b"] BUILD=build/main MAXMIN=44 tools/q4m_dflash/pld2_http_host.sh LABEL STEP...
#   STEP = edit (pld_edit_tasks.py, $CONFIGS default sampled_nothink,sampled_think, $BUDGET_S) | realistic (bench_realistic --reps $REPS, default 8) | quick (bench_quick)
#        | agent (q4m_agent_long.py, $AREPS reps) | exact (greedy token ids of the edit tasks) | hold (wait for build/q4m/s4/HOLD_DONE) | cache (/dgxi/cache) | conc / seq (S4 HTTP gates)
# Results: $HOME/pld-dumps/pld2/LABEL/ (outside git); server log build/q4m/s4/LABEL.server.log (per-request lines with pld[...] counters).
set -u
cd "$(dirname "$0")/../.."
LABEL=${1:?label}; shift
PLD=${PLD:-1}; PLDMTP=${PLDMTP:-1}; SHADOW=${SHADOW:-0}; ONEPASS=${ONEPASS:-1}; QB=${QB:-1}; TC=${TC:-1}
O=build/q4m/s4
PORT=8001
BASE=http://127.0.0.1:$PORT
D=$HOME/pld-dumps/tc1/$LABEL
mkdir -p $O $D $HOME/q4m-recipe-bench/out_tc1_$LABEL
rm -f $O/STOP $O/READY $O/HOLD_DONE
ENVS="-e DGXI_MTP_EXP_FP4=1 -e DGXI_MTP_DENSE_FP8=1 -e DGXI_MTP_HEAD_FP8=1 -e DGXI_QSA_ONEPASS=$ONEPASS -e DGXI_QSA_ONEPASS_B=$QB -e DGXI_DF_SAMPLED=0 -e DGXI_PLD=$PLD -e DGXI_PLD_MTP=$PLDMTP -e DGXI_GRAPH_LOG=1 -e DGXI_TC_ROWS=$TC ${EXTRA_ENV:-}"
if [ "$SHADOW" = 1 ]; then ENVS="$ENVS -e DGXI_PLD_SHADOW=1 -e DGXI_PLD_MARKERS=248068,248069,248058,248059 -e DGXI_PLD_DUMP=/pld -v $D:/pld"; fi
MD=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207}
(MODEL=$MD DOCKER_OPTS="--network host -e BUILD=${BUILD:-build/main} -e PORT=$PORT -e DRAFTER=dflash -e MAXSEQ=${MAXSEQ:-524288} $ENVS -v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/models/qwen4-dflash2:/ckpt:ro" \
  BUILD=${BUILD:-build/main} MAXMIN=${MAXMIN:-44} tools/q4m_cuda/run_gpu_conc.sh tc1_$LABEL tools/q4m_dflash/s4_srv_w.sh $LABEL > $O/$LABEL.window.log 2>&1) &
WP=$!
until [ -f $O/READY ]; do sleep 5; kill -0 $WP 2>/dev/null || { echo "window died"; tail $O/$LABEL.window.log; exit 1; }; done
touch $O/READY_$LABEL  # TC1: the Mac tool-eval-bench runner waits for this label
echo "$(date -Is) server ready ($LABEL, PLD=$PLD PLDMTP=$PLDMTP SHADOW=$SHADOW, $BASE)"
mkdir -p $D/warmup; mv $D/req*.pld $D/warmup/ 2>/dev/null
RUN="docker run --rm --network host -v $HOME/q4m-recipe-bench/bench:/bench:ro -v $HOME/q4m-recipe-bench/out_tc1_$LABEL:/out -v $PWD:/repo:ro -w /bench --entrypoint bash dgxi:q4m"
for S in "$@"; do
  echo "$(date -Is) === $S"
  case $S in
    exact)     python3 tools/q4m_dflash/pld_exact.py dump --all --base $BASE --repo $PWD --out $D/exact_pld$PLD.json > $O/${LABEL}_exact.log 2>&1 ;;
    realistic) $RUN -c "python3 -u bench_realistic.py /out/realistic.json --url $BASE --reps ${REPS:-8}" > $O/${LABEL}_realistic.log 2>&1 ;;
    matrix)    $RUN -c "python3 -u bench_matrix.py /out/matrix.json --url $BASE --contexts ${CTXS:-} --concurrencies ${CONCS:-4 8} --no-verify-hash --salt ${SALT:-7}" > $O/${LABEL}_matrix.log 2>&1 ;;
    agent4)    $RUN -c "PYTHONPATH=/bench python3 -u /repo/tools/q4m_cuda/qb_agent4.py /out/agent4.json --url $BASE --repo /repo --reps ${AREPS:-3} --salt ${SALT:-qb}" > $O/${LABEL}_agent4.log 2>&1 ;;
    coderate)  $RUN -c "PYTHONPATH=/bench python3 -u /repo/tools/q4m_cuda/tc1_coderate.py /out/coderate.json --url $BASE --n ${CN:-16}" > $O/${LABEL}_coderate.log 2>&1 ;;
    quality)   $RUN -c "python3 -u gate_quality.py /out/quality.json --url $BASE" > $O/${LABEL}_quality.log 2>&1 ;;
    quick3)    for i in 1 2 3; do $RUN -c "python3 -u bench_quick.py /out/quick_$i.json --url $BASE" > $O/${LABEL}_quick$i.log 2>&1; done ;;  # TC2: three runs in one window
    quick)     $RUN -c "python3 -u bench_quick.py /out/quick.json --url $BASE" > $O/${LABEL}_quick.log 2>&1 ;;
    agent)     $RUN -c "PYTHONPATH=/bench python3 -u /repo/tools/q4m_cuda/q4m_agent_long.py /out/agent.json --url $BASE --repo /repo --reps ${AREPS:-2} --salt ${SALT:-p2}" > $O/${LABEL}_agent.log 2>&1 ;;
    edit)      python3 tools/q4m_dflash/pld_edit_tasks.py --base $BASE --repo $PWD --out $D/edit_results.json --budget-s ${BUDGET_S:-1500} --only-config ${CONFIGS:-sampled_nothink,sampled_think} > $O/${LABEL}_edit.log 2>&1 ;;
    par)       PP=""; for k in 1 2 3 4; do python3 tools/q4m_dflash/pld_edit_tasks.py --base $BASE --repo $PWD --out $D/par_$k.json --budget-s ${PBUDGET_S:-420} --only-config ${CONFIGS:-sampled_nothink,sampled_think} > $O/${LABEL}_par$k.log 2>&1 & PP="$PP $!"; done; wait $PP ;;
    seq)       python3 tools/q4m_dflash/s4_http.py seq --base $BASE --ref $O/ref.json --json $O/${LABEL}_seq.json > $O/${LABEL}_seq.log 2>&1 ;;
    conc)      python3 tools/q4m_dflash/s4_http.py conc --base $BASE --ref $O/ref.json --json $O/${LABEL}_conc.json > $O/${LABEL}_conc.log 2>&1 ;;
    cache)     curl -s $BASE/dgxi/cache > $D/cache_$S.json ;;
    hold)      until [ -f $O/HOLD_DONE ] || [ -f $O/STOP ] || ! kill -0 $WP 2>/dev/null; do sleep 10; done ;;
  esac
  echo "$(date -Is) === $S rc=$?"
  mkdir -p $D/$S; mv $D/req*.pld $D/$S/ 2>/dev/null
done
rm -f $O/READY_$LABEL
touch $O/STOP
wait $WP
cp $O/$LABEL.server.log $D/server.log 2>/dev/null
echo "$(date -Is) window closed"
