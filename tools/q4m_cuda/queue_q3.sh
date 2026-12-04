#!/usr/bin/env bash
# Q3 gate / measurement queue (box, from ~/src/dgx-infer-q4m-q3): one GPU window per step, each under flock /tmp/q4m-gpu.lock via
# run_gpu_q3.sh, begin / end / exit code in build/q4m_status_q3.txt. usage: queue_q3.sh <step>...   steps: fast_bf16 fast_fp8 gdn_rows bench
cd "$(dirname "$0")/../.."
O=build/q4m/q3
mkdir -p $O
R=tools/q4m_cuda/run_gpu_q3.sh
G=goldens/q4m
for step in "$@"; do
  case $step in
    fast_bf16)  # per-stage gates, parity (graph / PDL), end-to-end noise band with the fast decode steps, bf16 KV
      $R q3_fast_bf16 python3 tools/q4m_cuda/q4m_fast_gates.py --model /model --golden $G/cutlass_a --vllm cutlass=$G/tf_cutlass.json,auto=$G/tf_auto.json \
        --lprompts p0,p1,p2,p4 --max-seq 33200 --synth-pos 2100,8192,32768 --mode layers,synth,parity,e2e --out $O/fast_bf16.json > $O/fast_bf16.log 2>&1 ;;
    fast_fp8)   # the same with the FP8 KV cache (checkpoint k / v scales, Q e4m3)
      $R q3_fast_fp8 python3 tools/q4m_cuda/q4m_fast_gates.py --model /model --golden $G/fp8kv_cutlass --vllm cutlass=$G/tf8_cutlass.json,auto=$G/tf8_auto.json \
        --lprompts p0,p1,p2,p4 --max-seq 33200 --synth-pos 2100,8192,32768 --mode layers,synth,parity,e2e --kv-fp8 --out $O/fast_fp8.json > $O/fast_fp8.log 2>&1 ;;
    gdn_rows)   # Q2 gate rows with the new GDN recurrence kernel behind the reference layer path (E3 / E4 re-measurement)
      $R q3_gdn_rows bash -c "python3 tools/q4m_cuda/q4m_cuda_gates.py --model /model --goldens $G/cutlass_a --out $O/gates_gdnfast_a.json --tf p0,p1,p2 --gdn-fast > $O/gates_gdnfast_a.log 2>&1; python3 tools/q4m_cuda/q4m_cuda_gates.py --model /model --goldens $G/cutlass_p5 --out $O/gates_gdnfast_p5.json --tf p5 --gdn-fast > $O/gates_gdnfast_p5.log 2>&1" ;;
    bench)      # tokens/s at 128 / 8K / 32K and per-kernel bandwidth, lock held for the whole measurement
      $R q3_bench python3 tools/q4m_cuda/q4m_fast_bench.py --model /model --out $O/bench.json --kernels > $O/bench.log 2>&1 ;;
  esac
done
echo "$(date -Is) [q3] queue $* done" >> build/q4m_status_q3.txt
