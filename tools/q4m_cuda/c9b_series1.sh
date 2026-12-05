#!/usr/bin/env bash
# Q9b window 1 (run through tools/q4m_cuda/c9b_outer.sh): steps 1 (compute chunk) and 3 (fused GDN launches) on the new build against the Q9 build.
#   gates G5 (+ G1-G4) with compute chunk 4096 on the PLE sidecar, stage 0 (4-sequence cycle ms) new / base, N = 4 greedy bench: base, cc 1024, 2048, 4096
cd "$(dirname "$0")/../.."
export WAIT_AVAIL_MIN=${WAIT_AVAIL_MIN:-20}
export DOCKER_OPTS="-v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/q4m-conc:/conc"
export BUILD=build/s1
G=tools/q4m_cuda/run_gpu_conc.sh
O=build/q4m/c9b
mkdir -p $O
DISK='{"ngram_mode":2,"ngram_sidecar":"/ngram/ple_q4m.sidecar"}'
$G c9b_gates python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/serve_cc4096.json --cc 4096 --sections G5,G1,G2,G3,G4 --extra-opts "$DISK" > $O/serve_cc4096.log 2>&1
tail -4 $O/serve_cc4096.log
$G c9b_s0 python3 tools/q4m_cuda/q4m_conc_engine.py stage0 --model /model --json $O/stage0_new.json > $O/stage0_new.log 2>&1
tail -6 $O/stage0_new.log
$G c9b_s0b env PYTHONPATH=/src/build/base:/src/tools/q4m_ref:/src python3 tools/q4m_cuda/q4m_conc_engine.py stage0 --model /model --json $O/stage0_base.json > $O/stage0_base.log 2>&1
tail -6 $O/stage0_base.log
for cfg in "base|/src/build/base|{}" "cc1024|/src/build/s1|{\"compute_chunk\":1024}" "cc2048|/src/build/s1|{\"compute_chunk\":2048}" "cc4096|/src/build/s1|{\"compute_chunk\":4096}"; do
  IFS='|' read -r L SO OPTS <<< "$cfg"
  $G w1_$L env SO=$SO OPTS="$OPTS" LEVELS=4 TEMPS=0 tools/q4m_cuda/c9b_bench_window.sh w1_$L > $O/w1_$L.bench.log 2>&1
  tail -3 $O/w1_$L.bench.log
done
