#!/usr/bin/env bash
# Q2 gate queue (box, from ~/src/dgx-infer-q4m): one GPU step after the other, each logged by run_gpu.sh into build/q4m_status.txt.
cd "$(dirname "$0")/../.."
O=build/q4m/q2
mkdir -p $O
R=tools/q4m_cuda/run_gpu.sh
S=tools/q4m_cuda/q4m_cuda_gates.py
$R q2_gates_a python3 $S --model /model --goldens goldens/q4m/cutlass_a --out $O/gates_cutlass_a.json --tf p0,p1,p2 --hybrid p3,p4 --greedy p0,p1 > $O/gates_cutlass_a.log 2>&1
$R q2_gates_p5 python3 $S --model /model --goldens goldens/q4m/cutlass_p5 --out $O/gates_p5.json --tf p5 > $O/gates_p5.log 2>&1
$R q2_gates_fp8 python3 $S --model /model --goldens goldens/q4m/fp8kv_cutlass --out $O/gates_fp8kv.json --tf p0,p1,p2 --hybrid p3,p4 --kv-fp8 > $O/gates_fp8kv.log 2>&1
echo "$(date -Is) [q2] queue_gates done" >> build/q4m_status.txt
