#!/usr/bin/env bash
# Q4 queue part 4 (after the box reboot): memory-safe long-context references, then the part-3 checks. Every window through run_q4.sh.
cd "$(dirname "$0")/../.."
O=build/q4m/q4
G=goldens/q4m
D=tools/q4m_cuda
R=tools/q4m_cuda/run_q4.sh
RUN_ID=long_auto Q4_RAW=1 $R q4_vllm_auto16 tools/ref_dump_q4m/run.sh dump --moe-backend auto --prompts l16k --long-dir /src/goldens/q4m/long --max-model-len 16400 > $O/vllm_long_auto.log 2>&1
$R q4_long16 python3 $D/q4m_pf_long.py --model /model --cutlass $G/long_cutlass --auto $G/long_auto --prompts l16k --max-seq 16400 --out $O/long.json > $O/long.log 2>&1
Q4_RAW=1 $R q4_vllm64 tools/q4m_cuda/vllm64.sh > $O/vllm64.log 2>&1
$R q4_tfband_long64 python3 $D/q4m_cuda_tfband.py --model /model --golden $G/long64_cutlass --prompts l64k --fast --max-seq 65600 --out $O/tfband_long64.json > $O/tfband_long64.log 2>&1
$R q4_tfband_long16 python3 $D/q4m_cuda_tfband.py --model /model --golden $G/long_cutlass --prompts l16k --fast --max-seq 16400 --out $O/tfband_long16.json > $O/tfband_long16.log 2>&1
echo "$(date -Is) [q4] queue_q4d done" >> build/q4m_status_q4.txt
