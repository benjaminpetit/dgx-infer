#!/usr/bin/env bash
# Runs the preprocessing gate (preproc_gate.py) on the box: CPU only (no --gpus), containers named visrv-*, memory-capped, at most 8 threads.
# usage (from the repo root): MODEL=~/models/qwen4-35b-a3b-nvfp4-lil W=/tmp/visrv-gate tools/q4m_vision/run_gate.sh [gen|ours|ref|compare|all]
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
W=${W:-/tmp/visrv-gate}
SRV=vllm/vllm-openai:v0.34.0-aarch64
REF=vllm/vllm-openai:qwen4-arm64-cu132
mkdir -p "$W"
run() {  # run IMAGE args... : python3 preproc_gate.py args... in a throwaway CPU container
  local img=$1; shift
  docker run --rm --name "visrv-gate-$$-$RANDOM" -m 7g --cpus 8 -u "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/tmp/hf -e OMP_NUM_THREADS=8 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/src -e SRC=/src -v "$MODEL":/model:ro -v "$PWD":/src:ro -v "$W":/work -w /src \
    --entrypoint python3 "$img" tools/q4m_vision/preproc_gate.py "$@"
}
step=${1:-all}
if [ "$step" = gen ] || { [ "$step" = all ] && [ ! -f "$W/imgs/manifest.json" ]; }; then run $SRV gen /work/imgs; fi
if [ "$step" = ours ] || [ "$step" = all ]; then
  run $SRV ours /work/imgs /work/ours_srv --label server-image
  run $REF ours /work/imgs /work/ours_refimg --label reference-image
fi
if [ "$step" = ref ] || [ "$step" = all ]; then run $REF ref /work/imgs /work/ref; fi
if [ "$step" = compare ] || [ "$step" = all ]; then
  echo "=== ours (server image) vs reference"; run $SRV compare /work/imgs /work/ours_srv /work/ref || true
  echo "=== ours (reference image) vs reference"; run $REF compare /work/imgs /work/ours_refimg /work/ref || true
  echo "=== ours (server image) vs ours (reference image)"; run $SRV compare /work/imgs /work/ours_srv /work/ours_refimg || true
fi
