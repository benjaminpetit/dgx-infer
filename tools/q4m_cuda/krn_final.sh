#!/usr/bin/env bash
# Final windows of the multi-row verify kernel work (docs/qwen4_results.md "Q10"), on the merged build build/q4m_fin, one lock window per step.
# "before" for the serving benchmark = build/main_so (main without these kernels, same merge). usage (box, ~/src/dgx-infer-q4m-krn):
#   tools/q4m_cuda/krn_final.sh perf|gates|conc|bench|spec
cd "$(dirname "$0")/../.."
export WAIT_AVAIL_MIN=${WAIT_AVAIL_MIN:-30}
export DOCKER_OPTS="-v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/q4m-conc:/conc"
FB=build/q4m_fin
O=build/q4m/krn
mkdir -p $O prof/logs
G=tools/q4m_cuda/run_gpu_conc.sh
DISK='{"ngram_mode":2,"ngram_sidecar":"/ngram/ple_q4m.sidecar"}'
for step in "$@"; do
  case $step in
    perf)  BUILD=$FB tools/q4m_cuda/run_gpu_prof.sh krn_fin_perf tools/q4m_cuda/krn_w.sh fin stage nsys > prof/logs/fin_perf.log 2>&1 ;;
    gates) BUILD=$FB tools/q4m_cuda/krn_gates.sh fin rows greedy samp_a band ;;
    conc)  BUILD=$FB $G krn_serve_disk python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/serve_disk.json --cc 4096 --sections G1,G2,G3,G4,G5 --extra-opts "$DISK" > $O/serve_disk.log 2>&1
           BUILD=$FB $G krn_serve_res python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/serve_res.json --cc 4096 --sections G1,G2,G3,G4 > $O/serve_res.log 2>&1
           BUILD=$FB $G krn_conc_greedy python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --trials 14 --seed 5 --json $O/greedy.json > $O/greedy.log 2>&1
           BUILD=$FB $G krn_conc_stage0 python3 tools/q4m_cuda/q4m_conc_engine.py stage0 --model /model --json $O/stage0.json > $O/stage0.log 2>&1 ;;
    bench) for cfg in "after|/src/$FB" "before|/src/build/main_so"; do
             IFS='|' read -r L SO <<< "$cfg"
             BUILD=$FB $G krn_bench_$L env SO=$SO OPTS='{}' LEVELS=1,2,4,8 TEMPS=0 tools/q4m_cuda/c9b_bench_window.sh krn_$L > $O/bench_$L.log 2>&1
           done ;;
    spec)  BUILD=$FB tools/q4m_cuda/run_gpu_prof.sh krn_fin_spec tools/q4m_cuda/krn_w.sh fin ncu bench > prof/logs/fin_spec.log 2>&1
           BUILD=build/q4m_base tools/q4m_cuda/run_gpu_prof.sh krn_base_spec tools/q4m_cuda/krn_w.sh base ncu bench > prof/logs/base_spec.log 2>&1 ;;
  esac
done
echo "$(date -Is) [krn_final] $* done" >> prof/logs/status.txt
