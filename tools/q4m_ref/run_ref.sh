#!/usr/bin/env bash
# Run a q4m_ref python script in the Qwen4 vLLM image (torch 2.14). Without GPU=1 the container has no GPU (CPU, safe next
# to the owner's server). Usage: [GPU=1] tools/q4m_ref/run_ref.sh script.py [args]   (cwd /src = repo, model /model, goldens under /src/goldens)
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
IMG=${IMG:-vllm/vllm-openai:qwen4-arm64-cu132}
GP=""
[ "${GPU:-0}" = 1 ] && GP="--gpus all"
exec docker run --rm --name "q4m-ref-$$" $GP --ipc=host --entrypoint python3 -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=/src/tools/q4m_ref -v "$MODEL":/model:ro -v "$PWD":/src -w /src "$IMG" -u "$@"
