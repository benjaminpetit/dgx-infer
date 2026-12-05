#!/usr/bin/env bash
# Q9b window 3 (via c9b_outer.sh): the prefill / decode overlap (pf_overlap = layers per slice) and the short-prefill jump, on build/s3.
#   gates G1-G5 with compute chunk 4096 and overlap on (PLE sidecar), then the N = 4 greedy bench: jump only, overlap 4, overlap 8 layers per slice
cd "$(dirname "$0")/../.."
export WAIT_AVAIL_MIN=${WAIT_AVAIL_MIN:-20}
export DOCKER_OPTS="-v $HOME/dgxi-ngram-q4m:/ngram:ro -v $HOME/q4m-conc:/conc"
export BUILD=build/s3
G=tools/q4m_cuda/run_gpu_conc.sh
O=build/q4m/c9b
mkdir -p $O
if [ -z "${SKIP_GATES:-}" ]; then
  $G c9b_gates3 python3 tools/q4m_cuda/q4m_conc_serve.py --model /model --out $O/serve_ov4.json --cc 4096 --sections G1,G2,G3,G4,G5 \
    --extra-opts '{"ngram_mode":2,"ngram_sidecar":"/ngram/ple_q4m.sidecar","pf_overlap":4}' > $O/serve_ov4.log 2>&1
  tail -4 $O/serve_ov4.log
fi
for cfg in ${CFGS:-"jump|{\"compute_chunk\":4096}" "ov4|{\"compute_chunk\":4096,\"pf_overlap\":4}" "ov8|{\"compute_chunk\":4096,\"pf_overlap\":8}"}; do
  IFS='|' read -r L OPTS <<< "$cfg"
  $G w3_$L env SO=/src/build/s3 OPTS="$OPTS" LEVELS=${LEVELS:-4} TEMPS=${TEMPS:-0} tools/q4m_cuda/c9b_bench_window.sh w3_$L > $O/w3_$L.bench.log 2>&1
  tail -3 $O/w3_$L.bench.log
done
