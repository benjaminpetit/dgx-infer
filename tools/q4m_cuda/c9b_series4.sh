#!/usr/bin/env bash
# Q9b window 4 (via c9b_outer.sh): scheduler knob sweep (step 4) on build/s4, N = 4 greedy: compute chunk x decode_per_chunk, a repeat of the reference to see the noise.
cd "$(dirname "$0")/../.."
export WAIT_AVAIL_MIN=${WAIT_AVAIL_MIN:-20}
export DOCKER_OPTS="-v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/q4m-conc:/conc"
export BUILD=build/s4
G=tools/q4m_cuda/run_gpu_conc.sh
O=build/q4m/c9b
mkdir -p $O
for cfg in 'refa|{"compute_chunk":4096}' 'dpc1|{"compute_chunk":4096,"decode_per_chunk":1}' 'dpc4|{"compute_chunk":4096,"decode_per_chunk":4}' \
           'cc8192|{"compute_chunk":8192}' 'cc2048dpc1|{"compute_chunk":2048,"decode_per_chunk":1}' 'refb|{"compute_chunk":4096}'; do
  IFS='|' read -r L OPTS <<< "$cfg"
  $G w4_$L env SO=/src/build/s4 OPTS="$OPTS" LEVELS=${LEVELS:-4} TEMPS=${TEMPS:-0} tools/q4m_cuda/c9b_bench_window.sh w4_$L > $O/w4_$L.bench.log 2>&1
  tail -3 $O/w4_$L.bench.log
done
