#!/usr/bin/env bash
# TC1: rebuild (engine module + tc_rows_bench, CPU only) and then run the given steps: "bench" (tc_rows_bench prow,eng window) or tc1_gates.sh steps.
# usage (box, from the work dir): nohup tools/q4m_cuda/tc1_chain.sh [nobuild] STEP... > build/tc1/chain.log 2>&1 &
cd "$(dirname "$0")/../.."
mkdir -p build/tc1
if [ "$1" != nobuild ]; then
  J=8 tools/q4m_ref/build.sh > build/tc1/build.log 2>&1 || { echo "engine build failed"; exit 1; }
  docker run --rm -u $(id -u):$(id -g) -v $PWD:/src -w /src --entrypoint bash vllm/vllm-openai:v0.34.0-aarch64 -c \
    "nvcc -O3 -std=c++20 -gencode arch=compute_121a,code=sm_121a -I csrc tools/q4m_cuda/tc_rows_bench.cu csrc/engine_q4m/spec_moe.cu csrc/engine_q4m/spec_gemv.cu csrc/engine_q4m/spec_hc.cu csrc/engine_q4m/tc_rows.cu -o build/tc_rows_bench" > build/tc1/bench_build.log 2>&1 || { echo "bench build failed"; exit 1; }
else
  shift
fi
echo "$(date -Is) build ok"
for st in "$@"; do
  if [ "${st#v}" != "$st" ]; then      # vgold / vtfcut / vtfauto: the vLLM rows of the long band
    tools/q4m_cuda/tc1_vllm_long.sh "${st#v}"
  elif [ "$st" = bench ]; then
    TC=0 MAXMIN=20 tools/q4m_cuda/tc1_w.sh bench build/tc_rows_bench build/w prow,eng 6 20 1 1 > build/tc1/bench.log 2>&1
  else
    tools/q4m_cuda/tc1_gates.sh "$st"
  fi
  echo "$(date -Is) step $st done"
done
