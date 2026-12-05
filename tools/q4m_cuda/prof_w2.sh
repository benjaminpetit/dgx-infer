#!/usr/bin/env bash
# window 2: HTTP nsys, extra nsys spec runs (T = 3 and T = 8, union variants), a try of nsys GPU metrics, then the ncu runs.
. /src/tools/q4m_cuda/prof_env.sh
cd /src
D=/src/tools/q4m_cuda/q4m_prof_driver.py
python3 tools/q4m_cuda/q4m_fast_bench.py --model /model --out prof/json/fast_bench.json --ctx 128,8192 --kernels --attn-pos 128,8192 > prof/logs/fast_bench.log 2>&1
echo "=== fast_bench done $(date -Is)"
/src/tools/q4m_cuda/prof_http.sh > prof/logs/http.log 2>&1
echo "=== http done $(date -Is)"
$NSYS profile -o prof/nsys/spec_k27 $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat \
  python3 $D spec --prompts strata128,strata8k --k 2,7 --graph 1 --cycles 12 --out prof/json/spec_graph_k27.json > prof/logs/nsys_k27.log 2>&1
echo "=== k27 done $(date -Is)"
$NSYS profile -o prof/nsys/union $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat \
  python3 $D union --rows 2,4,8 --out prof/json/nsys_union.json > prof/logs/nsys_union.log 2>&1
echo "=== nsys union done $(date -Is)"
# GPU metrics sampling (may be unsupported on GB10; failure is harmless)
$NSYS profile -o prof/nsys/gpumetrics --trace=cuda --sample=none --cpuctxsw=none --gpu-metrics-devices=all --force-overwrite=true --capture-range=cudaProfilerApi --capture-range-end=stop \
  python3 $D decode --ctx 128 --pdl 1 --graph 1 --steps 40 --out prof/json/gpumetrics.json > prof/logs/gpumetrics.log 2>&1
echo "=== gpumetrics rc=$? $(date -Is)"
/src/tools/q4m_cuda/prof_ncu.sh > prof/logs/ncu.log 2>&1
echo "=== ncu done $(date -Is)"
