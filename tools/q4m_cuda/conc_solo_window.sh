#!/usr/bin/env bash
# Q9: greedy schedules (engine level) + the solo-regression gate, in ONE GPU window (run INSIDE the container of tools/q4m_cuda/run_gpu_conc.sh with
# DOCKER_OPTS="-v $HOME/src/dgx-infer-q4m-lx/build/q4m_build:/old:ro"). The solo gate runs tools/q4m_cuda/q4m_spec_bench.py (auto-K, strata128 + strata8k,
# 5 reps, median) on the build of before this work (/old, the LX build that is deployed) and on the new build, interleaved old / new / old / new.
set -u
export PYTHONPATH=$PYTHONPATH:/src
O=build/q4m/conc
mkdir -p $O
rc=0
if [ "${STEPS:-greedy,solo}" != "solo" ]; then
  python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --trials ${TRIALS:-14} --json $O/greedy.json > $O/greedy.log 2>&1 || rc=1
  tail -8 $O/greedy.log
fi
for rep in 1 2; do
  for which in old new; do
    if [ $which = old ]; then PP=/old:/src/tools/q4m_ref; else PP=/src/build/q4m_build2:/src/tools/q4m_ref; fi
    PYTHONPATH=$PP:/src python3 tools/q4m_cuda/q4m_spec_bench.py --model /model --prompts strata128,strata8k,chat1 --k 0 --n 256 --reps 5 --max-seq 9728 \
      --out $O/solo_${which}_$rep.json > $O/solo_${which}_$rep.log 2>&1 || rc=1
    grep "K=auto" $O/solo_${which}_$rep.log
  done
done
exit $rc
