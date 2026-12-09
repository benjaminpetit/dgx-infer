#!/usr/bin/env bash
# BG measurement window (inside the container, cwd /src). Steps: smoke cost ids ctx
set -u
OUT=build/bg
mkdir -p $OUT
for st in "$@"; do
  echo "=== $st $(date -Is)"
  case $st in
    smoke) python3 tools/q4m_cuda/bg_measure.py cost --modes greedy --solo-k 1,2 --cycles 20 --json $OUT/smoke.json ;;
    cost) python3 tools/q4m_cuda/bg_measure.py cost --modes greedy,sampled --reps 2 --json $OUT/cost.json ;;
    cost8k) python3 tools/q4m_cuda/bg_measure.py cost --prompts strata8k,l8k,p4,l14k --modes greedy,sampled --solo-k 1,2,3 --max-seq 20480 --slot-cap 20480 --json $OUT/cost8k.json ;;
    ids) rm -f $OUT/ids.bin; DGXI_BG_IDLOG=/src/$OUT/ids.bin python3 tools/q4m_cuda/bg_measure.py ids --modes greedy,sampled --cycles 120 --json $OUT/ids.json ;;
    ctx) python3 tools/q4m_cuda/bg_measure.py ctx --modes greedy --ctx 8000,32000,70000 --cycles 60 --max-seq 81920 --slot-cap 81920 --arena-mib 3072 --json $OUT/ctx.json ;;
  esac
  echo "=== $st done rc=$? $(date -Is)"
done
