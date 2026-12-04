#!/usr/bin/env bash
# Q4 queue part 2 (box, from ~/src/dgx-infer-q4m-q4): chunk invariance, speed table incl. 128K, the vLLM 16K / 64K goldens (cutlass + auto), and
# the long-context comparison. Waits for queue_q4 (gates). Every GPU step is one run_q4.sh window (shared lock, status in build/q4m_status_q4.txt).
cd "$(dirname "$0")/../.."
O=build/q4m/q4
G=goldens/q4m
D=tools/q4m_cuda
R=tools/q4m_cuda/run_q4.sh
while ! grep -q "queue_q4 done" build/q4m_status_q4.txt; do sleep 15; done
$R q4_chunk python3 $D/q4m_pf_chunk.py --model /model --prompts p4:$G/cutlass_a,l8k:$G/long --chunks 8192,4096,1024,256,64 --out $O/chunk.json > $O/chunk.log 2>&1
$R q4_bench2 python3 $D/q4m_pf_bench.py --model /model --lens 2048,8192,16384,32768,65536,131008 --max-seq 131072 --reps 3 --profile --json $O/bench2.json > $O/bench2.log 2>&1
RUN_ID=long_cutlass Q4_RAW=1 $R q4_vllm_cutlass tools/ref_dump_q4m/run.sh dump --moe-backend cutlass --prompts l16k,l64k --long-dir /src/goldens/q4m/long --max-model-len 65600 > $O/vllm_long_cutlass.log 2>&1
RUN_ID=long_auto Q4_RAW=1 $R q4_vllm_auto tools/ref_dump_q4m/run.sh dump --moe-backend auto --prompts l16k,l64k --long-dir /src/goldens/q4m/long --max-model-len 65600 > $O/vllm_long_auto.log 2>&1
$R q4_long python3 $D/q4m_pf_long.py --model /model --cutlass $G/long_cutlass --auto $G/long_auto --prompts l16k,l64k --max-seq 65600 --out $O/long.json > $O/long.log 2>&1
$R q4_tfband_long python3 $D/q4m_cuda_tfband.py --model /model --golden $G/long_cutlass --prompts l16k,l64k --fast --max-seq 65600 --out $O/tfband_long.json > $O/tfband_long.log 2>&1
echo "$(date -Is) [q4] queue_q4b done" >> build/q4m_status_q4.txt
