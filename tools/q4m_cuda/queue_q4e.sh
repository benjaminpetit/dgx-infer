#!/usr/bin/env bash
# Q4 queue part 5: 64K chunked vLLM reference (memory-bounded) and the teacher-forced long-context bands. Runs after queue part 3.
cd "$(dirname "$0")/../.."
O=build/q4m/q4
G=goldens/q4m
D=tools/q4m_cuda
R=tools/q4m_cuda/run_q4.sh
while ! grep -q "queue_q4c done" build/q4m_status_q4.txt; do sleep 15; done
Q4_RAW=1 $R q4_vllm64 tools/q4m_cuda/vllm64.sh > $O/vllm64.log 2>&1
$R q4_tfband_long64 python3 $D/q4m_cuda_tfband.py --model /model --golden $G/long64_cutlass --prompts l64k --fast --max-seq 65700 --out $O/tfband_long64.json > $O/tfband_long64.log 2>&1
$R q4_tfband_long16 python3 $D/q4m_cuda_tfband.py --model /model --golden $G/long_cutlass --prompts l16k --fast --max-seq 16500 --out $O/tfband_long16.json > $O/tfband_long16.log 2>&1
echo "$(date -Is) [q4] queue_q4e done" >> build/q4m_status_q4.txt
