#!/usr/bin/env bash
# Q9: the engine-level and Runner-level gates of the concurrency work in ONE GPU window (run INSIDE the container of tools/q4m_cuda/run_gpu_conc.sh):
#   tools/q4m_cuda/run_gpu_conc.sh gates bash tools/q4m_cuda/conc_gates_window.sh
# Steps (each logs to build/q4m/conc/<step>.log, JSON beside it; a failing step does not stop the next): stage0 (ms per cycle at 1-4 sequences), greedy (random
# schedules, engine level), e2e (sampled distribution in batch mode), serve (Runner gates G1-G4 on a 32K-context engine).
set -u
export PYTHONPATH=$PYTHONPATH:/src
O=build/q4m/conc
mkdir -p $O
rc=0
STEPS=${STEPS:-stage0,greedy,e2e,serve}
has() { case ",$STEPS," in *",$1,"*) return 0;; esac; return 1; }
if has stage0; then python3 tools/q4m_cuda/q4m_conc_engine.py stage0 --model /model --json $O/stage0.json > $O/stage0.log 2>&1 || rc=1; tail -8 $O/stage0.log; fi
if has greedy; then python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --trials ${TRIALS:-14} --json $O/greedy.json > $O/greedy.log 2>&1 || rc=1; tail -6 $O/greedy.log; fi
if has e2e; then python3 tools/q4m_cuda/q4m_conc_engine.py e2e --model /model --N ${N_E2E:-1200} --max-seq 2048 --slot-cap 2048 --json $O/e2e.json > $O/e2e.log 2>&1 || rc=1; tail -6 $O/e2e.log; fi
if has serve; then python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/serve.json > $O/serve.log 2>&1 || rc=1; tail -12 $O/serve.log; fi
exit $rc
