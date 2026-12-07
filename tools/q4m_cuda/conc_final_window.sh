#!/usr/bin/env bash
# Q9: the gates on the merged build (PLE resident and PLE disk), one GPU window (INSIDE the container of tools/q4m_cuda/run_gpu_conc.sh, with
# DOCKER_OPTS="-v $HOME/dgxi-ngram-q4m:/ngram:ro"):  serve gates G1-G4 resident, the same on the PLE disk sidecar, stage0, greedy schedules (engine level).
set -u
export PYTHONPATH=$PYTHONPATH:/src
O=build/q4m/conc
mkdir -p $O
rc=0
python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/serve_res.json > $O/serve_res.log 2>&1 || rc=1
tail -3 $O/serve_res.log
python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/serve_disk.json --extra-opts '{"ngram_mode":2,"ngram_sidecar":"/ngram/ple_q4m.sidecar"}' > $O/serve_disk.log 2>&1 || rc=1
tail -3 $O/serve_disk.log
python3 tools/q4m_cuda/q4m_conc_engine.py stage0 --model /model --json $O/stage0_m.json > $O/stage0_m.log 2>&1 || rc=1
tail -5 $O/stage0_m.log
python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --trials 8 --seed 5 --json $O/greedy_m.json > $O/greedy_m.log 2>&1 || rc=1
tail -2 $O/greedy_m.log
exit $rc
