#!/usr/bin/env bash
# Review 2: A/B of the old build (build/q4m_base) and the fixed one (build/q4m_build) on the deployment config, alternating, greedy N = 1 and 4 (conc_bench's prompts
# differ by a run salt, so single runs differ by 1-2 %): ab_base1, ab_new1, ab_base2, ab_new2. Run INSIDE run_gpu_conc.sh (see r2_http_window.sh).
set -u
for r in $(seq 1 ${ROUNDS:-2}); do
  env SO=/src/build/q4m_base STEPS=bench LEVELS=${LEVELS:-1,4} tools/q4m_cuda/r2_http_window.sh ab_base$r
  env SO=/src/build/q4m_build STEPS=bench LEVELS=${LEVELS:-1,4} tools/q4m_cuda/r2_http_window.sh ab_new$r
done
