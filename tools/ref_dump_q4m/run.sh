#!/usr/bin/env bash
# Q0: golden dump of the Qwen4 vLLM image on the GX10 (the GPU must be free: use tools/q4m_ref/gpu_window.sh).
#   tools/ref_dump_q4m/run.sh dump [dump_goldens.py args]      -> goldens/q4m/<RUN_ID>/  (RUN_ID env, default timestamp)
# Example (cutlass backend, bf16 KV, the noise-band pair is two runs with RUN_ID=cutlass_a / cutlass_b, and one --moe-backend auto):
#   RUN_ID=cutlass_a tools/ref_dump_q4m/run.sh dump --moe-backend cutlass
set -euo pipefail
cd "$(dirname "$0")/../.."
MODE=${1:-dump}
[ $# -gt 0 ] && shift
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
IMAGE=${IMAGE:-vllm/vllm-openai:qwen4-arm64-cu132}
RUN_ID=${RUN_ID:-$(date +%Y%m%d-%H%M%S)}
NAME=q4m-refdump-$RUN_ID
mkdir -p goldens/q4m/_cache ~/.cache/q4m-vllm
trap 'docker rm -f "$NAME" >/dev/null 2>&1 || true' EXIT
docker run --rm --name "$NAME" --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e HF_HOME=/cache/hf -e VLLM_CACHE_ROOT=/cache/vllm \
  -e TRITON_CACHE_DIR=/cache/triton -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer -e VLLM_ENABLE_V1_MULTIPROCESSING=0 \
  -v "$MODEL:/model:ro" -v "$PWD:/src" -v "$HOME/.cache/q4m-vllm:/cache" \
  --entrypoint bash "$IMAGE" -c "python3 /src/tools/ref_dump_q4m/dump_goldens.py --out /src/goldens/q4m/$RUN_ID $*; rc=\$?; chown -R $(id -u):$(id -g) /src/goldens 2>/dev/null; exit \$rc"
ln -sfn "$RUN_ID" goldens/q4m/latest
du -sh "goldens/q4m/$RUN_ID"
