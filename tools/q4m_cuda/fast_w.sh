#!/usr/bin/env bash
# Speed hunt (docs/qwen4_results.md "Speed hunt"): one GPU window inside tools/q4m_cuda/run_gpu_conc.sh (lock, 60 GiB floor, watchdog are the wrapper's).
#   BUILD=build/X DOCKER_OPTS="-e SOREL=build/X -v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/q4m-conc:/conc" tools/q4m_cuda/run_gpu_conc.sh LABEL tools/q4m_cuda/fast_w.sh TAG STEP...
#   bench  MTP tok/s (q4m_spec_bench.py, 6 prompts, K = $KS, tau = $TAUS, draft vocab = $DVS, order file = $DVO)
#   conc   conc_bench N = $LEVELS on the server of this tree (deployment config; OPTS = extra engine opts)
#   g3     generate_spec == generate_fast (q4m_spec_gates.py greedy)   rows  verify rows == T = 1
#   greedy / serve / g6   Q9 per-sequence == solo gates (engine / Runner level; g6 = short-select == long-select graphs)   stage0  batched cycle ms, lanes on / off
cd /src
TAG=$1; shift
D=tools/q4m_cuda
O=build/q4m/fast
mkdir -p $O
# the serve gates run the shipping configuration: ordered draft vocabulary 32768 (the server's default when server/draft_order_q4m.bin exists)
SOPT=${SERVE_OPTS:-'{"draft_order":"/src/server/draft_order_q4m.bin","draft_vocab":32768}'}
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    bench)  python3 $D/q4m_spec_bench.py --model /model --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k} --k ${KS:-1,2,3,0} --tau ${TAUS:-0} --dv ${DVS:-65536} \
              ${DVO:+--dv-order $DVO} --reps ${REPS:-3} --save-ids --out $O/${TAG}_bench.json ;;
    conc)   SO=/src/$SOREL OPTS="${OPTS:-{\}}" LEVELS=${LEVELS:-1,2,4,8} TEMPS=${TEMPS:-0} OUT=/src/$O/results $D/c9b_bench_window.sh fast_$TAG ;;
    g3)     DGXI_DV_ORDER=${DVO:-} python3 $D/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --mode greedy --max-seq 6144 --n 160 --k ${GK:-1,2,3,4,5,6,7,0} \
              --dv ${GDV:-65536,0} --out $O/${TAG}_g3.json ;;
    gen)    DGXI_DV_ORDER=${DVO:-} python3 $D/q4m_gen_corpus.py --model /model --out $O/gen_corpus.json ;;
    samp)   DGXI_DV_ORDER=${DVO:-} python3 $D/q4m_spec_samp.py --model /model --mode sampler,accept,seed,gpen,vmask --out $O/${TAG}_samp.json ;;
    rows)   python3 $D/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --mode rows --out $O/${TAG}_rows.json ;;
    greedy) DGXI_DV_ORDER=${DVO:-} python3 $D/q4m_conc_engine.py greedy --model /model --json $O/${TAG}_greedy.json ;;
    serve)  python3 $D/q4m_conc_serve.py --model /model --cc 4096 --extra-opts "$SOPT" --out $O/${TAG}_serve.json ;;
    g6)     python3 $D/q4m_conc_serve.py --model /model --max-seq 98304 --slot-ctx 98304 --cc 4096 --sections G6 --extra-opts "$SOPT" --out $O/${TAG}_g6.json ;;
    stage0) for LN in 1 0; do for PR in strata128,bench128,chat1,code2 strata8k,l8k; do
              echo "--- stage0 lanes=$LN prompts=$PR"
              DGXI_LANES=$LN DGXI_DV_ORDER=${DVO:-} python3 $D/q4m_conc_engine.py stage0 --model /model --prompts $PR --json $O/${TAG}_stage0_l${LN}_${PR%%,*}.json
            done; done ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
