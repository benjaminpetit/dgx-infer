#!/usr/bin/env bash
# CPU-only runner (no GPU, no engine build; safe next to a running server): the server unit tests, the FakeEngine conformance tests and
# the HTTP check scripts, in the vLLM image with the repo at /src and the model directory at /model.
#   MODEL=~/models/qwen4-35b-a3b-nvfp4-lil tools/server/run_cpu.sh -m pytest -q tests/server tests/conformance
#   DGXI_BASE_URL=http://127.0.0.1:8000 DGXI_SERVED_NAME=Qwen4-35B-A3B tools/server/run_cpu.sh -m pytest -q tests/conformance   (live server)
#   tools/server/run_cpu.sh tools/eval/server/tool_check.py --base http://127.0.0.1:8000
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil}
# review 4 (M20): only the unit tests read the model files; a live-server run (DGXI_BASE_URL) needs no model directory
if [ ! -d "$MODEL" ]; then
  if [ -n "${DGXI_BASE_URL:-}" ]; then mkdir -p "$PWD/build/.nomodel"; MODEL="$PWD/build/.nomodel"
  else echo "run_cpu.sh: MODEL=$MODEL is not a directory" >&2; exit 2; fi
fi
IMG=${IMG:-vllm/vllm-openai:v0.34.0-aarch64}
exec docker run --rm --name "dgxi-cpu-$$" --network host --entrypoint bash -u "$(id -u):$(id -g)" -e HOME=/tmp \
  -e DGXI_BASE_URL -e DGXI_API_KEY -e DGXI_SERVED_NAME -e DGXI_MODEL -e DGXI_Q4M_MODEL \
  -v "$MODEL":/model:ro -v "$PWD":/src -w /src "$IMG" -c '
set -euo pipefail
TOOLS=/src/build/.pytools
export PATH="$TOOLS/bin:$PATH" PYTHONPATH="/src${PYTHONPATH:+:$PYTHONPATH}:$TOOLS"
mkdir -p "$TOOLS"
# the pip target is shared by concurrent runs: one installer at a time
exec 9>"$TOOLS.lock"; flock 9
if ! python3 -c "import anthropic, pytest" >/dev/null 2>&1; then
  pip install -q --target "$TOOLS" anthropic pytest || pip install -q --break-system-packages --target "$TOOLS" anthropic pytest
fi
flock -u 9
exec python3 "$@"' _ "$@"
