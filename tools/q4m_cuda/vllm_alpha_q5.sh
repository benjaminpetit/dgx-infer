#!/usr/bin/env bash
# Q5: vLLM qwen4 image acceptance counters (stat logging on: `vllm serve`, /metrics + the SpecDecoding log lines) on the bench / golden prompts.
# One server per configuration, the whole run (load + requests) inside `flock /tmp/q4m-gpu.lock`; MemAvailable >= 62 GiB or abort.
# Usage (box, from ~/src/dgx-infer-q4m-q5):  tools/q4m_cuda/vllm_alpha_q5.sh <tag> <num_speculative_tokens> <index_share true|false> [names]
set -u
cd "$(dirname "$0")/../.."
ST=build/q4m_status_q5.txt
TAG=${1:?tag}; K=${2:?k}; IDX=${3:-true}; NAMES=${4:-}
log() { echo "$(date -Is) $*" >> "$ST"; }
if docker ps --format '{{.Names}}' | grep -qx dgxi; then
  log "[$TAG] dgxi is up: compose down (owner instruction: stays down)"
  (cd "$HOME/src/dgx-infer" && docker compose -f docker/compose.q4m.yml down) >> "$ST" 2>&1
fi
log "[$TAG] waiting for /tmp/q4m-gpu.lock"
exec 9>/tmp/q4m-gpu.lock
flock 9
avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
if [ "$avail" -lt 62 ]; then log "[$TAG] ABORT: MemAvailable ${avail} GiB < 62"; exit 4; fi
log "[$TAG] vLLM window begin (lock held) K=$K index_share=$IDX"
SPEC="--speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":$K,\"index_share_for_mtp_iteration\":$IDX}"
ARGS="--quantization modelopt_mixed --kv-cache-dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.6 --max-num-seqs 1 --no-enable-prefix-caching --disable-flashinfer-autotune $SPEC"
tools/q4m_ref/vllm_serve.sh "q5_$TAG" "$ARGS" python3 tools/q4m_cuda/q4m_vllm_alpha.py --prompts build/q4m/q5/prompts.json --out build/q4m/q5/vllm_alpha_$TAG.json --tag "$TAG" --n 256 ${NAMES:+--names $NAMES}
rc=$?
log "[$TAG] vLLM window end rc=$rc (lock released)"
exit $rc
