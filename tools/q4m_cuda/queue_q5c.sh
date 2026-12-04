#!/usr/bin/env bash
# Q5 sampling gates, benches and vLLM acceptance counters (box, from ~/src/dgx-infer-q4m-q5), one GPU window per step. usage: queue_q5c.sh <step>...
cd "$(dirname "$0")/../.."
O=build/q4m/q5
mkdir -p $O
R=tools/q4m_cuda/run_gpu_q5.sh
D=tools/q4m_cuda
G=/goldens/q4m/cutlass_a
M="python3 $D/q4m_spec_gates.py --model /model --golden $G"
for step in "$@"; do
  case $step in
    rows)    $R q5_rows_bf16 $M --mode rows --out $O/rows_bf16.json > $O/rows_bf16.log 2>&1
             $R q5_rows_fp8 $M --mode rows --kv-fp8 --out $O/rows_fp8.json > $O/rows_fp8.log 2>&1 ;;
    greedy)  $R q5_greedy_bf16 $M --mode mtp,greedy --max-seq 6144 --n 160 --out $O/greedy_bf16.json > $O/greedy_bf16.log 2>&1
             $R q5_greedy_fp8 $M --mode greedy --kv-fp8 --k 1,3,7,0 --max-seq 6144 --n 160 --out $O/greedy_fp8.json > $O/greedy_fp8.log 2>&1 ;;
    samp_a)  $R q5_samp_a python3 $D/q4m_spec_samp.py --model /model --mode sampler,accept,seed,gpen,vmask --out $O/samp_a.json > $O/samp_a.log 2>&1 ;;
    samp_e2e) $R q5_samp_e2e python3 $D/q4m_spec_samp.py --model /model --mode e2e,extra --n 4000 --n-extra 1500 --out $O/samp_e2e.json > $O/samp_e2e.log 2>&1 ;;
    bench_main) $R q5_bench_main python3 $D/q4m_spec_bench.py --model /model --prompts strata128,bench128,chat1,code2,strata8k,l8k --k 1,2,3,4,0 --dv 65536 --reps 3 \
                  --out $O/bench_main.json > $O/bench_main.log 2>&1 ;;
    bench_dv)   $R q5_bench_dv python3 $D/q4m_spec_bench.py --model /model --prompts strata128,code2,strata8k --k 2,0 --dv 0,32768,131072 --reps 3 \
                  --out $O/bench_dv.json > $O/bench_dv.log 2>&1 ;;
    bench_fp8)  $R q5_bench_fp8 python3 $D/q4m_spec_bench.py --model /model --prompts strata128,code2 --k 2,0 --dv 65536 --reps 3 --kv-fp8 \
                  --out $O/bench_fp8.json > $O/bench_fp8.log 2>&1 ;;
    bench_a1)   $R q5_bench_a1 python3 $D/q4m_spec_bench.py --model /model --prompts p0,p1,p2,p3,p4,strata128,bench128,chat1,code2,strata8k,l8k --k 1 --dv 0,65536 --reps 1 \
                  --out $O/bench_a1.json > $O/bench_a1.log 2>&1 ;;
    bench_tau)  $R q5_bench_tau python3 $D/q4m_spec_bench.py --model /model --prompts strata128,code2,strata8k --k 3,4 --tau 0,0.3,0.45 --dv 65536 --reps 3 \
                  --out $O/bench_tau.json > $O/bench_tau.log 2>&1 ;;
    prof)    $R q5_prof128 python3 $D/q4m_spec_profile.py --model /model --T 2,3,4,8 --out $O/prof128.json > $O/prof128.log 2>&1
             $R q5_prof8k python3 $D/q4m_spec_profile.py --model /model --T 2,3,4,8 --ctx 8192 --out $O/prof8k.json > $O/prof8k.log 2>&1 ;;
    vllm1)   $D/vllm_alpha_q5.sh k1 1 true > $O/vllm_k1.out 2>&1 ;;
    vllm3t)  $D/vllm_alpha_q5.sh k3_idx 3 true > $O/vllm_k3t.out 2>&1 ;;
    vllm3f)  $D/vllm_alpha_q5.sh k3_noidx 3 false > $O/vllm_k3f.out 2>&1 ;;
  esac
done
echo "$(date -Is) [q5] queue_q5c $* done" >> build/q4m_status_q5.txt
