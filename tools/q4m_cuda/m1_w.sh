#!/usr/bin/env bash
# M1 (docs/qwen4_results.md "M1"): one GPU window inside tools/q4m_cuda/run_gpu_conc.sh (lock, 60 GiB floor, watchdog are the wrapper's).
#   BUILD=build/v5 tools/q4m_cuda/run_gpu_conc.sh LABEL tools/q4m_cuda/m1_w.sh TAG STEP...
#   synth   production kernels on synthetic rows (q random / q == p / disjoint / draft vocabulary / parameters), K = 1..7
#   seed    seed reproducibility with M1 on, temperature 0 == generate_fast
#   e2e     spec M1 vs non-spec first tokens (E2E_ONLY = comma list of plan indices, N = $N)
#   extra   all-parameters prompt (penalties) K = 3 and auto
#   greedy  greedy dump of this build ($BUILD) to $O/${TAG}_greedy_$(basename $BUILD).json;  greedymain = the same with MAINBUILD (default build/main)
#   sbench  sampled tok/s, M1 on / off in one process
cd /src
TAG=$1; shift
D=tools/q4m_cuda
O=build/q4m/m1
mkdir -p $O
DVO=/src/server/draft_order_q4m.bin
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    synth)  python3 $D/q4m_m1_gates.py --model /model --mode synth --n-synth ${NS:-400000} --out $O/${TAG}_synth.json ;;
    seed)   python3 $D/q4m_m1_gates.py --model /model --mode seed --dv-order $DVO --out $O/${TAG}_seed.json ;;
    e2e)    python3 $D/q4m_m1_gates.py --model /model --mode e2e --n ${N:-3000} --e2e-only "${E2E_ONLY:-}" --dv-order $DVO --out $O/${TAG}_e2e${E2E_ONLY:+_}${E2E_ONLY//,/}.json ;;
    extra)  python3 $D/q4m_m1_gates.py --model /model --mode extra --n-extra ${N:-1500} --dv-order $DVO --out $O/${TAG}_extra.json ;;
    greedy) python3 $D/q4m_m1_gates.py --model /model --mode greedy --prompts ${PROMPTS:-chat1,code2,strata128,strata8k} --k ${KS:-1,2,3,0} --max-seq 9728 --dv-order $DVO \
              --greedy-out $O/${TAG}_greedy_new.json ;;
    greedymain) PYTHONPATH=/src/${MAINBUILD:-build/main}:/src/tools/q4m_ref:/src python3 $D/q4m_m1_gates.py --model /model --mode greedy --prompts ${PROMPTS:-chat1,code2,strata128,strata8k} \
              --k ${KS:-1,2,3,0} --max-seq 9728 --dv-order $DVO --greedy-out $O/${TAG}_greedy_main.json ;;
    sampdump) python3 $D/q4m_m1_gates.py --model /model --mode sampdump --prompts ${PROMPTS:-chat1,code2,strata128} --k ${KS:-1,3,0} --max-seq 9728 --dv-order $DVO \
              --greedy-out $O/${TAG}_samp_new.json ;;
    sampdumpmain) PYTHONPATH=/src/${MAINBUILD:-build/main}:/src/tools/q4m_ref:/src python3 $D/q4m_m1_gates.py --model /model --mode sampdump --prompts ${PROMPTS:-chat1,code2,strata128} \
              --k ${KS:-1,3,0} --max-seq 9728 --dv-order $DVO --greedy-out $O/${TAG}_samp_main.json ;;
    sbench) python3 $D/q4m_m1_gates.py --model /model --mode sbench --prompts ${PROMPTS:-strata128,chat1,code2,strata8k} --k ${KS:-0,1,2} --reps ${REPS:-5} --max-seq 9728 \
              --dv-order $DVO --out $O/${TAG}_sbench.json ;;
    gbench) python3 $D/q4m_spec_bench.py --model /model --prompts strata128,strata8k --k 0,2 --dv 32768 --dv-order $DVO --reps ${REPS:-5} --max-seq 9728 --out $O/${TAG}_gbench_new.json ;;
    gbenchmain) PYTHONPATH=/src/${MAINBUILD:-build/main}:/src/tools/q4m_ref:/src python3 $D/q4m_spec_bench.py --model /model --prompts strata128,strata8k --k 0,2 --dv 32768 --dv-order $DVO \
              --reps ${REPS:-5} --max-seq 9728 --out $O/${TAG}_gbench_main.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
