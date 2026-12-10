#!/usr/bin/env bash
# BR HTTP window (docs/qwen4_results.md "BR"): the deployment layout on :8001 (s4_srv_w.sh, drafter dflash, DGXI_DF_SAMPLED=0, PLD1 + PLD2 on, QS / QB / DQ flags of docker/compose.q4m.yml)
# in ONE GPU window, steps run from the host. The batched row allocator is switched between steps through DGXI_BATCH_ROWS_FILE (mode file $CTL/mode: 0 off, 1 policy, 2 stress seam),
# so one server process serves both arms of an A/B (warm graphs, same state); PAT = the arm order of a step, e.g. 0110 = off, on, on, off.
#   [PAT=0110] [BR0=0] BUILD=build/qb4 MAXMIN=38 tools/q4m_cuda/br_http_host.sh LABEL STEP...
#   STEP = agentC (br_http.py agent --c C) | editC (br_http.py edit --c C, $BUDGET_S) | matrix (bench_matrix --concurrencies 2 4 --conc-reps $MREPS) | seq / conc (S4 HTTP gates, mode $GM)
#        | mode<m> (set the mode) | cache | stats (/dgxi/slots)
# Results: $HOME/pld-dumps/br/LABEL/ ; server log build/q4m/s4/LABEL.server.log
set -u
cd "$(dirname "$0")/../.."
LABEL=${1:?label}; shift
PAT=${PAT:-0110}
O=build/q4m/s4
PORT=8001
BASE=http://127.0.0.1:$PORT
D=$HOME/pld-dumps/br/$LABEL
CTL=$HOME/br-ctl/$LABEL
mkdir -p $O $D $CTL
echo -n "${BR0:-0}" > $CTL/mode
rm -f $O/STOP $O/READY $O/HOLD_DONE
ENVS="-e DGXI_DF_SAMPLED=0 -e DGXI_PLD=1 -e DGXI_PLD_MTP=1 -e DGXI_MTP_EXP_FP4=1 -e DGXI_MTP_DENSE_FP8=1 -e DGXI_MTP_HEAD_FP8=1 -e DGXI_QSA_ONEPASS=1 -e DGXI_QSA_ONEPASS_B=1 -e DGXI_GRAPH_LOG=1 -e DGXI_BATCH_ROWS=${BR0:-0} -e DGXI_BATCH_ROWS_FILE=/brctl/mode -v $CTL:/brctl ${EXTRA_ENV:-}"
MD=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207}
(MODEL=$MD DOCKER_OPTS="--network host -e BUILD=${BUILD:-build/qb4} -e PORT=$PORT -e DRAFTER=dflash -e MAXSEQ=${MAXSEQ:-524288} $ENVS -v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/models/qwen4-dflash2:/ckpt:ro" \
  BUILD=${BUILD:-build/qb4} MAXMIN=${MAXMIN:-38} tools/q4m_cuda/run_gpu_conc.sh br_$LABEL tools/q4m_dflash/s4_srv_w.sh $LABEL > $O/$LABEL.window.log 2>&1) &
WP=$!
until [ -f $O/READY ]; do sleep 5; kill -0 $WP 2>/dev/null || { echo "window died"; tail $O/$LABEL.window.log; exit 1; }; done
echo "$(date -Is) server ready ($LABEL, $BASE)"
export PYTHONPATH=$HOME/q4m-recipe-bench/bench
slots() { curl -s $BASE/dgxi/slots > $D/slots_$1.json; }
for S in "$@"; do
  echo "$(date -Is) === $S"
  case $S in
    agent*) C=${S#agent}
      for i in $(seq 0 $((${#PAT} - 1))); do
        m=${PAT:$i:1}; echo -n $m > $CTL/mode; sleep 1; echo "--- $S pass $i mode $m"; slots ${S}_p${i}_pre
        python3 -u tools/q4m_cuda/br_http.py agent --base $BASE --repo $PWD --c $C --rounds ${ROUNDS:-2} --salt ${S}p$i --out $D/${S}_p${i}_m$m.json 2>&1 | grep -v "^\[agent c.\] w"
        slots ${S}_p${i}_post
      done ;;
    edit*) C=${S#edit}
      for i in $(seq 0 $((${#PAT} - 1))); do
        m=${PAT:$i:1}; echo -n $m > $CTL/mode; sleep 1; echo "--- $S pass $i mode $m"; slots ${S}_p${i}_pre
        python3 -u tools/q4m_cuda/br_http.py edit --base $BASE --repo $PWD --c $C --budget-s ${BUDGET_S:-200} --offset $((i * 3)) --out $D/${S}_p${i}_m$m.json 2>&1 | grep -v "^\[edit c.\] w"
        slots ${S}_p${i}_post
      done ;;
    matrix)
      for i in $(seq 0 $((${#PAT} - 1))); do
        m=${PAT:$i:1}; echo -n $m > $CTL/mode; sleep 1; echo "--- matrix pass $i mode $m"; slots mx_p${i}_pre
        python3 -u $HOME/q4m-recipe-bench/bench/bench_matrix.py $D/matrix_p${i}_m$m.json --url $BASE --contexts --concurrencies 2 4 --conc-reps ${MREPS:-3} --salt $((100 + i)) --no-verify-hash 2>&1 | grep "matrix\]"
        slots mx_p${i}_post
      done ;;
    mode*) echo -n ${S#mode} > $CTL/mode ;;
    seq*) m=${S#seq}; m=${m:-1}; echo -n $m > $CTL/mode; sleep 1; python3 tools/q4m_dflash/s4_http.py seq --base $BASE --ref $O/ref.json --json $O/${LABEL}_${S}.json > $O/${LABEL}_${S}.log 2>&1; tail -3 $O/${LABEL}_${S}.log ;;
    conc*) m=${S#conc}; m=${m:-1}; echo -n $m > $CTL/mode; sleep 1; python3 tools/q4m_dflash/s4_http.py conc --base $BASE --ref $O/ref.json --json $O/${LABEL}_${S}.json > $O/${LABEL}_${S}.log 2>&1; tail -3 $O/${LABEL}_${S}.log ;;
    cache) curl -s $BASE/dgxi/cache > $D/cache.json ;;
    stats) slots $S ;;
  esac
  echo "$(date -Is) === $S done"
done
slots final
touch $O/STOP
wait $WP
cp $O/$LABEL.server.log $D/server.log 2>/dev/null
echo "$(date -Is) window closed"
