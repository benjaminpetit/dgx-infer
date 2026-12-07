#!/usr/bin/env bash
# Nsight Systems window for the DFlash2 cycle (inside run_gpu_prof.sh). Reports prof/nsys/<name>.<n>.nsys-rep (one per cuProfiler range).
. /src/tools/q4m_cuda/prof_env.sh
D=/src/tools/q4m_cuda/q4m_prof_df.py
cd /src; mkdir -p prof/nsys prof/json prof/logs
STEPS=${1:-pdl nopdl eager}
N="$NSYS profile $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat"
for S in $STEPS; do
  echo "=== $S $(date -Is)"
  case $S in
    pdl)   $N -o prof/nsys/df_pdl python3 $D --prompts strata128,strata8k,long32k --k 3,7 --graph 1 --pdl 1 --cycles 14 --out prof/json/df_pdl.json ;;
    nopdl) $N -o prof/nsys/df_nopdl python3 $D --prompts strata128,strata8k,long32k --k 3 --graph 1 --pdl 0 --cycles 14 --out prof/json/df_nopdl.json ;;
    eager) $N -o prof/nsys/df_eager python3 $D --prompts strata128 --k 3 --graph 0 --pdl 1 --cycles 6 --out prof/json/df_eager.json ;;
    smoke) python3 $D --prompts strata128 --k 3 --graph 1 --pdl 1 --cycles 4 --out prof/json/df_smoke.json ;;
  esac
  echo "=== $S done rc=$? $(date -Is)"
  ls -la prof/nsys | tail -4
done
