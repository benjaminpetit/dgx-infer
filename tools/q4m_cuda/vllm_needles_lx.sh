#!/usr/bin/env bash
# LX: vLLM needle run (chunked, no hooks). Start through run_lx.sh with LX_RAW=1 (lock + floor + watchdog). The container is named q4m-refdump-lx
# (the watchdog of run_lx.sh stops q4m-run-* / q4m-refdump-* below 10 GiB MemAvailable).
#   vllm_needles_lx.sh <out.json> <lens> <max-model-len> <kv-gib> [util]
cd "$(dirname "$0")/../.."
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
IMG=vllm/vllm-openai:qwen4-arm64-cu132
OUT=${1:?out}; LENS=${2:?lens}; MML=${3:?max-model-len}; KV=${4:?kv-gib}; UTIL=${5:-0.45}
mkdir -p "$HOME/.cache/q4m-vllm"
docker run --rm --name q4m-refdump-lx --gpus all --ipc=host --entrypoint python3 -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
  -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  -v "$MODEL:/model:ro" -v "$PWD:/src" -v "$HOME/.cache/q4m-vllm:/cache" $IMG \
  /src/tools/ref_dump_q4m/vllm_needles_lx.py --lens "$LENS" --max-model-len "$MML" --kv-gib "$KV" --util "$UTIL" --out "/src/$OUT"
rc=$?
docker run --rm --entrypoint chown -v "$PWD:/src" $IMG "$(id -u):$(id -g)" /src/$OUT 2>/dev/null
exit $rc
