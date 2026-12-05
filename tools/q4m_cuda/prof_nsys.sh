#!/usr/bin/env bash
# Nsight Systems window (inside run_gpu_prof.sh): T = 1 decode (graph / eager, PDL on / off, 128 and 8K), spec cycles (graph and eager), chunked prefill.
# Reports: prof/nsys/<name>_<n>.nsys-rep (one per cudaProfilerStart / Stop range), driver JSON: prof/json/<name>.json
. /src/tools/q4m_cuda/prof_env.sh
D=/src/tools/q4m_cuda/q4m_prof_driver.py
cd /src
mkdir -p prof/nsys prof/json prof/logs
STEPS=${1:-decode spec spec_eager prefill}
for S in $STEPS; do
  echo "=== $S $(date -Is)"
  case $S in
    decode)
      $NSYS profile -o prof/nsys/decode $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat \
        python3 $D decode --ctx 128,8192 --pdl 1,0 --graph 1,0 --steps 24 --out prof/json/decode.json ;;
    spec)
      $NSYS profile -o prof/nsys/spec $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat \
        python3 $D spec --prompts strata128,strata8k --k 1,3 --graph 1 --cycles 12 --stage-prof 1 --out prof/json/spec_graph.json ;;
    spec_eager)
      $NSYS profile -o prof/nsys/spec_eager $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat \
        python3 $D spec --prompts strata128,strata8k --k 1,3 --graph 0 --cycles 6 --stage-prof 0 --out prof/json/spec_eager.json ;;
    prefill)
      $NSYS profile -o prof/nsys/prefill $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat \
        python3 $D prefill --lens 8192,65536 --chunks 8192,1024 --out prof/json/prefill.json ;;
  esac
  echo "=== $S done rc=$? $(date -Is)"
done
ls -la prof/nsys
