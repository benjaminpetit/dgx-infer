#!/usr/bin/env bash
# Run a q4m binary / python script on the GPU inside the v0.34 image (built tree at build/q4m_build). GPU must be free
# (tools/q4m_ref/gpu_window.sh). Usage: tools/q4m_ref/run_q4m.sh <cmd...>   (cwd /src = repo, model at /model)
#   tools/q4m_ref/run_q4m.sh build/q4m_build/q4m_load_check --model /model --out build/q4m/load_report.json
#   tools/q4m_ref/run_q4m.sh python3 tools/q4m_ref/some_script.py
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
IMG=${IMG:-vllm/vllm-openai:v0.34.0-aarch64}
exec docker run --rm --name "q4m-run-$$" --gpus all --ipc=host --ulimit memlock=-1 --entrypoint bash \
  -u "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/src/build/q4m_build:/src/tools/q4m_ref \
  -v "$MODEL":/model:ro -v "$PWD":/src -w /src "$IMG" -c '"$@"' _ "$@"
