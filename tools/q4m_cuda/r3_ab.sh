#!/usr/bin/env bash
# Review 3: A/B of the round-2 build (build/q4m_r2base, a copy of the .so of round 2) and this tree (build/q4m_build) on the deployment config, alternating, greedy N = 1 and 4
# (conc_bench's prompts differ by a run salt: single runs differ by 1-2 %), then the full window: conc_bench N = 1,2,4,8 and the LX HTTP window at 524288.
# Run INSIDE run_gpu_conc.sh (see r2_http_window.sh): tools/q4m_cuda/run_gpu_conc.sh r3_ab bash tools/q4m_cuda/r3_ab.sh
set -u
for r in $(seq 1 ${ROUNDS:-2}); do
  env SO=/src/build/q4m_r2base STEPS=bench LEVELS=${LEVELS:-1,4} tools/q4m_cuda/r2_http_window.sh r3_ab_base$r
  env SO=/src/build/q4m_build STEPS=bench LEVELS=${LEVELS:-1,4} tools/q4m_cuda/r2_http_window.sh r3_ab_new$r
done
env SO=/src/build/q4m_build MS=524288 STEPS=bench,lx CTO=1800 tools/q4m_cuda/r2_http_window.sh r3_full
