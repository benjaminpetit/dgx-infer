#!/usr/bin/env bash
# QB GPU window steps (inside the container, cwd /src): qb_w.sh bench|nsys OUTTAG [extra qb_bench args]
. /src/tools/q4m_cuda/prof_env.sh
cd /src; mkdir -p prof/qb prof/nsys
st=$1; tag=$2; shift 2
case $st in
  kern) python3 tools/q4m_cuda/qb_gate.py --json prof/qb/$tag.json "$@" ;;
  exact) python3 tools/q4m_cuda/qb_exact.py "$@" ;;
  bench) python3 tools/q4m_cuda/qb_bench.py --json prof/qb/$tag.json "$@" ;;
  nsys) $NSYS profile $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat -o prof/nsys/$tag python3 tools/q4m_cuda/qb_bench.py --nsys --json prof/qb/$tag.json "$@" ;;
esac
