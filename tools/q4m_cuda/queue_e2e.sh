#!/usr/bin/env bash
# Q2 end-to-end queue (box): waits for queue_gates, then teacher-forced noise band (bf16 / fp8 KV), MTP gate, greedy vs the Python reference.
cd "$(dirname "$0")/../.."
O=build/q4m/q2
G=goldens/q4m
while ! grep -q "queue_gates done" build/q4m_status.txt; do sleep 20; done
R=tools/q4m_cuda/run_gpu.sh
D=tools/q4m_cuda
$R q2_tfband python3 $D/q4m_cuda_tfband.py --model /model --golden $G/cutlass_a --vllm cutlass=$G/tf_cutlass.json,auto=$G/tf_auto.json --out $O/tfband.json > $O/tfband.log 2>&1
$R q2_tfband_fp8 python3 $D/q4m_cuda_tfband.py --model /model --golden $G/fp8kv_cutlass --vllm cutlass=$G/tf8_cutlass.json,auto=$G/tf8_auto.json --kv-fp8 --out $O/tfband_fp8.json > $O/tfband_fp8.log 2>&1
$R q2_mtp python3 $D/q4m_cuda_mtp.py --model /model --mtp $G/mtp_auto --main $G/cutlass_a --out $O/mtp_gates.json > $O/mtp_gates.log 2>&1
$R q2_greedy python3 $D/q4m_cuda_greedy.py --model /model --goldens $G/cutlass_a --out $O/greedy.json > $O/greedy.log 2>&1
echo "$(date -Is) [q2] queue_e2e done" >> build/q4m_status.txt
