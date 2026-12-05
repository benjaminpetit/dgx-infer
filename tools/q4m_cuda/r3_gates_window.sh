#!/usr/bin/env bash
# Review 3: the gates of round 3 in ONE GPU window (run INSIDE the container of tools/q4m_cuda/run_gpu_conc.sh):
#   DOCKER_OPTS="-v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/q4m-conc:/conc" MAXMIN=150 tools/q4m_cuda/run_gpu_conc.sh r3gates env STEPS=faults bash tools/q4m_cuda/r3_gates_window.sh
# STEPS (comma list): faults (G11 on a 32K engine with 4 slots, then G11F in a second process: sticky error with three live), overlap (G12 with pf_overlap 4),
#   stress (G8 + G8S: STRESS_REPS random repetitions of the G8 trio, G8 layout), fresh (G8F in FRESH_N fresh processes)
# The r2 steps (eng, serve, small, deploy, long) are tools/q4m_cuda/r2_gates_window.sh (OUT is its build/q4m/r2g; set R2OUT there).
# Logs / JSON: build/q4m/r3g/ (OUT=...).
set -u
export PYTHONPATH=${PYTHONPATH:-}:/src
O=${OUT:-build/q4m/r3g}
mkdir -p $O
rc=0
STEPS=${STEPS:-faults,overlap,stress,fresh}
has() { case ",$STEPS," in *",$1,"*) return 0;; esac; return 1; }
G8OPTS='{"grow_reserve":512}'
if has faults; then
  python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --sections G11 --out $O/g11.json > $O/g11.log 2>&1 || rc=1; tail -12 $O/g11.log
  python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --sections G11F --out $O/g11f.json > $O/g11f.log 2>&1 || rc=1; tail -8 $O/g11f.log
fi
if has overlap; then
  python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --sections G12 --extra-opts '{"pf_overlap":4}' --out $O/g12.json > $O/g12.log 2>&1 || rc=1; tail -6 $O/g12.log
fi
if has stress; then
  python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --sections G8,G8S --max-seq 32768 --slot-ctx 4096 --extra-opts "$G8OPTS" --stress-reps ${STRESS_REPS:-50} --stress-seed ${STRESS_SEED:-1} \
    --out $O/g8s.json > $O/g8s.log 2>&1 || rc=1; tail -8 $O/g8s.log
fi
if has fresh; then
  for i in $(seq 1 ${FRESH_N:-3}); do
    python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --sections G8F --max-seq 32768 --slot-ctx 4096 --extra-opts "$G8OPTS" --out $O/g8f$i.json > $O/g8f$i.log 2>&1 || rc=1; tail -3 $O/g8f$i.log
  done
fi
exit $rc
