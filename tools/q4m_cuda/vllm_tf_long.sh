#!/usr/bin/env bash
# Q4-LC: vLLM teacher-forced long-context rows (16K / 64K), chunked no-hook prefill. Start through run_lc.sh with LC_RAW=1 (lock + watchdog).
#   vllm_tf_long.sh <auto|cutlass> <out.json> [specs]
cd "$(dirname "$0")/../.."
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
IMG=vllm/vllm-openai:qwen4-arm64-cu132
BK=${1:?backend}; OUT=${2:?out}
SPECS=${3:-l16k=/src/goldens/q4m/long16_cutlass,l64k=/src/goldens/q4m/long64_cutlass}
docker run --rm --name q4m-refdump-lc-$BK --gpus all --ipc=host --entrypoint python3 -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
  -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  -v "$MODEL:/model:ro" -v "$PWD:/src" -v "$HOME/.cache/q4m-vllm:/cache" $IMG \
  /src/tools/ref_dump_q4m/tf_long_logprobs.py --moe-backend $BK --specs $SPECS --out /src/$OUT
rc=$?
docker run --rm --entrypoint chown -v "$PWD:/src" $IMG "$(id -u):$(id -g)" /src/$OUT 2>/dev/null
exit $rc
