#!/usr/bin/env bash
# Q5 gate queue (box, from ~/src/dgx-infer-q4m-q5): verify rows / partial accepts, drafter, generate_spec == generate_fast (bf16 and fp8 KV)
cd "$(dirname "$0")/../.."
G=/goldens/q4m/cutlass_a
R=tools/q4m_cuda/run_gpu_q5.sh
M="python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden $G"
mkdir -p build/q4m/q5
$R q5_rows_bf16 $M --mode rows --out build/q4m/q5/rows_bf16.json > build/q4m/q5/rows_bf16.log 2>&1
$R q5_greedy_bf16 $M --mode mtp,greedy --max-seq 6144 --n 160 --out build/q4m/q5/greedy_bf16.json > build/q4m/q5/greedy_bf16.log 2>&1
$R q5_rows_fp8 $M --mode rows --kv-fp8 --out build/q4m/q5/rows_fp8.json > build/q4m/q5/rows_fp8.log 2>&1
$R q5_greedy_fp8 $M --mode greedy --kv-fp8 --k 1,3,7,0 --max-seq 6144 --n 160 --out build/q4m/q5/greedy_fp8.json > build/q4m/q5/greedy_fp8.log 2>&1
echo queue done >> build/q4m_status_q5.txt
