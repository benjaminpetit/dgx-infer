#!/usr/bin/env bash
# Review 2 fixes: the correctness gates in ONE GPU window (run INSIDE the container of tools/q4m_cuda/run_gpu_conc.sh):
#   DOCKER_OPTS="-v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/q4m-conc:/conc" MAXMIN=150 tools/q4m_cuda/run_gpu_conc.sh r2gates bash tools/q4m_cuda/r2_gates_window.sh
# STEPS (comma list, default all): eng (engine-level greedy + batched sampling e2e on the current kernels), serve (G1-G7, G9 on a 32K engine), small (G8: slot_ctx 4096),
# deploy (the deployment layout: 524288 / slot_ctx 131072 / PLE on disk: G2 G3 G5 G6 G7), long (G10: 128K and 512K), lxeng (engine-level LX gates on the current build)
# A failing step does not stop the next one. Logs / JSON: build/q4m/r2g/.
set -u
export PYTHONPATH=${PYTHONPATH:-}:/src
O=${OUT:-build/q4m/r2g}
mkdir -p $O
rc=0
STEPS=${STEPS:-eng,serve,small,deploy,long}
has() { case ",$STEPS," in *",$1,"*) return 0;; esac; return 1; }
DISK='{"ngram_mode":2,"ngram_sidecar":"/ngram/ple_q4m.sidecar","arena_mib":1024}'
if has eng; then
  python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --trials ${TRIALS:-14} --json $O/greedy.json > $O/greedy.log 2>&1 || rc=1; tail -4 $O/greedy.log
  python3 tools/q4m_cuda/q4m_conc_engine.py e2e --model /model --N ${N_E2E:-1200} --max-seq 2048 --slot-cap 2048 --json $O/e2e.json > $O/e2e.log 2>&1 || rc=1; tail -4 $O/e2e.log
fi
if has serve; then python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --sections ${SERVE_SECS:-G1,G2,G3,G4,G7,G9} --out $O/serve.json > $O/serve.log 2>&1 || rc=1; tail -6 $O/serve.log; fi
if has small; then python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --sections G8 --max-seq 32768 --slot-ctx 4096 --extra-opts '{"grow_reserve":512}' --out $O/small.json > $O/small.log 2>&1 || rc=1; tail -6 $O/small.log; fi
if has deploy; then
  python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --sections G2,G3,G5,G6,G7 --max-seq 524288 --slot-ctx 131072 --cc 4096 --cache-gib 24 --extra-opts "$DISK" --out $O/deploy.json > $O/deploy.log 2>&1 || rc=1; tail -8 $O/deploy.log
fi
if has long; then
  python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --sections G10 --lens ${LENS:-128k,512k} --max-seq 524288 --slot-ctx 131072 --cc 4096 --cache-gib 24 --extra-opts "$DISK" --out $O/long.json > $O/long.log 2>&1 || rc=1; tail -8 $O/long.log
fi
if has share; then  # M2: the decode share during a long prefill, with the deployed compute chunk (4096), at 28K and at 100K rows (deployment layout)
  python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --sections G9 --cc 4096 --out $O/share28.json > $O/share28.log 2>&1 || rc=1; tail -4 $O/share28.log
  python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --sections G9 --g9-len 100000 --max-seq 524288 --slot-ctx 131072 --cc 4096 --cache-gib 24 --extra-opts "$DISK" --out $O/share100.json > $O/share100.log 2>&1 || rc=1; tail -4 $O/share100.log
fi
if has lxeng; then
  python3 tools/q4m_cuda/q4m_lx_run.py --model /model --max-seq 524352 --lens 128k,512k --do identity,needles --chunks 4096,1024 --out $O/lx_engine.json > $O/lx_engine.log 2>&1 || rc=1; tail -6 $O/lx_engine.log
fi
exit $rc
