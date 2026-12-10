#!/usr/bin/env bash
# TC1: nsys of the T = 1 decode (graph + PDL, 128 ctx) and of spec cycles (strata128, K = 1 / 3 / 7), DGXI_TC_ROWS from the container env.
# Runs INSIDE a tc1_w.sh window: tools/q4m_cuda/tc1_nsys.sh TAG   -> prof/tc1_TAG/{decode,spec}_N.nsys-rep
. /src/tools/q4m_cuda/prof_env.sh
D=/src/tools/q4m_cuda/q4m_prof_driver.py
cd /src
O=prof/tc1_$1
mkdir -p $O
$NSYS profile -o $O/decode $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat \
  python3 $D decode --ctx 128 --pdl 1 --graph 1 --steps 24 --out $O/decode.json
$NSYS profile -o $O/spec $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat \
  python3 $D spec --prompts strata128 --k 1,3,7 --graph 1 --cycles 12 --stage-prof 0 --out $O/spec.json
ls -la $O
