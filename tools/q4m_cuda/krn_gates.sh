#!/usr/bin/env bash
# Gate runs of the multi-row verify kernel work (docs/qwen4_results.md "Q9"): the Q5 gate scripts on the build in $BUILD, one GPU window per step
# (run_gpu_prof.sh: flock /tmp/q4m-gpu.lock, MemAvailable floor 60 GiB, watchdog). usage (box, from ~/src/dgx-infer-q4m-krn):
#   BUILD=build/q4m_new tools/q4m_cuda/krn_gates.sh TAG STEP...      STEP: rows greedy samp_a samp_e2e band
cd "$(dirname "$0")/../.."
TAG=$1; shift
O=prof/gates_$TAG
mkdir -p $O prof/logs
R=tools/q4m_cuda/run_gpu_prof.sh
D=tools/q4m_cuda
G=/goldens/q4m/cutlass_a
M="python3 $D/q4m_spec_gates.py --model /model --golden $G"
for step in "$@"; do
  case $step in
    rows)     $R krn_${TAG}_rows_bf16 $M --mode rows --out $O/rows_bf16.json > $O/rows_bf16.log 2>&1
              $R krn_${TAG}_rows_fp8 $M --mode rows --kv-fp8 --out $O/rows_fp8.json > $O/rows_fp8.log 2>&1 ;;
    greedy)   $R krn_${TAG}_greedy_bf16 $M --mode mtp,greedy --max-seq 6144 --n 160 --out $O/greedy_bf16.json > $O/greedy_bf16.log 2>&1
              $R krn_${TAG}_greedy_fp8 $M --mode greedy --kv-fp8 --k 1,3,7,0 --max-seq 6144 --n 160 --out $O/greedy_fp8.json > $O/greedy_fp8.log 2>&1 ;;
    samp_a)   $R krn_${TAG}_samp_a python3 $D/q4m_spec_samp.py --model /model --mode sampler,accept,seed,gpen,vmask --out $O/samp_a.json > $O/samp_a.log 2>&1 ;;
    samp_e2e) $R krn_${TAG}_samp_e2e python3 $D/q4m_spec_samp.py --model /model --mode e2e,extra --n 4000 --n-extra 1500 --out $O/samp_e2e.json > $O/samp_e2e.log 2>&1 ;;
    band)     $R krn_${TAG}_band python3 $D/q4m_fast_gates.py --model /model --golden /goldens/q4m/cutlass_a --vllm cutlass=/goldens/q4m/tf_cutlass.json,auto=/goldens/q4m/tf_auto.json \
                --lprompts p0,p1,p2,p4 --max-seq 33200 --mode e2e --out $O/fast_bf16_e2e.json > $O/fast_bf16_e2e.log 2>&1 ;;
  esac
done
echo "$(date -Is) [krn] $TAG $* done" >> prof/logs/status.txt
