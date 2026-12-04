#!/usr/bin/env bash
# Q4 queue part 6: teacher-forced long-context bands (chunk 8256 so that the last chunk holds the 65 rows the comparison needs).
cd "$(dirname "$0")/../.."
O=build/q4m/q4
G=goldens/q4m
D=tools/q4m_cuda
R=tools/q4m_cuda/run_q4.sh
$R q4_tfband_long64 python3 $D/q4m_cuda_tfband.py --model /model --golden $G/long64_cutlass --prompts l64k --fast --chunk 8256 --max-seq 65700 --out $O/tfband_long64.json > $O/tfband_long64.log 2>&1
$R q4_tfband_long16 python3 $D/q4m_cuda_tfband.py --model /model --golden $G/long_cutlass --prompts l16k --fast --chunk 8256 --max-seq 16500 --out $O/tfband_long16.json > $O/tfband_long16.log 2>&1
echo "$(date -Is) [q4] queue_q4f done" >> build/q4m_status_q4.txt
