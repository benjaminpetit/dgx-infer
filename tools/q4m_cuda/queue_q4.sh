#!/usr/bin/env bash
# Q4 gate queue (box, from ~/src/dgx-infer-q4m-q4): every GPU step is one run_q4.sh window (shared lock, exit code in build/q4m_status_q4.txt).
cd "$(dirname "$0")/../.."
O=build/q4m/q4
mkdir -p $O
R=tools/q4m_cuda/run_q4.sh
D=tools/q4m_cuda
G=goldens/q4m
$R q4_gates_a python3 $D/q4m_cuda_gates.py --model /model --goldens $G/cutlass_a --out $O/gates_cutlass_a.json --tf p0,p1,p2 --hybrid p3,p4 --greedy p0,p1 --fast > $O/gates_cutlass_a.log 2>&1
$R q4_gates_p5 python3 $D/q4m_cuda_gates.py --model /model --goldens $G/cutlass_p5 --out $O/gates_p5.json --tf p5 --fast > $O/gates_p5.log 2>&1
$R q4_gates_fp8 python3 $D/q4m_cuda_gates.py --model /model --goldens $G/fp8kv_cutlass --out $O/gates_fp8kv.json --tf p0,p1,p2 --hybrid p3,p4 --kv-fp8 --fast > $O/gates_fp8kv.log 2>&1
$R q4_tfband python3 $D/q4m_cuda_tfband.py --model /model --golden $G/cutlass_a --vllm cutlass=$G/tf_cutlass.json,auto=$G/tf_auto.json --fast --out $O/tfband.json > $O/tfband.log 2>&1
$R q4_tfband_fp8 python3 $D/q4m_cuda_tfband.py --model /model --golden $G/fp8kv_cutlass --vllm cutlass=$G/tf8_cutlass.json,auto=$G/tf8_auto.json --kv-fp8 --fast --out $O/tfband_fp8.json > $O/tfband_fp8.log 2>&1
echo "$(date -Is) [q4] queue_q4 done" >> build/q4m_status_q4.txt
