#!/usr/bin/env bash
# Memory-bounded vLLM reference at 64K (chunked prefill, no hooks). Started through run_q4.sh with Q4_RAW=1 (lock + watchdog).
cd "$(dirname "$0")/../.."
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
IMG=vllm/vllm-openai:qwen4-arm64-cu132
docker run --rm --name q4m-refdump-l64k --gpus all --ipc=host --entrypoint python3 -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
  -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  -v "$MODEL:/model:ro" -v "$PWD:/src" -v "$HOME/.cache/q4m-vllm:/cache" $IMG \
  /src/tools/ref_dump_q4m/vllm_long_tokens.py --out /src/goldens/q4m/long64_cutlass --prompts l64k "$@"
rc=$?
docker run --rm --entrypoint chown -v "$PWD:/src" $IMG -R "$(id -u):$(id -g)" /src/goldens/q4m/long64_cutlass 2>/dev/null
exit $rc
