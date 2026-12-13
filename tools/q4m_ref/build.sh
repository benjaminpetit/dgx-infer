#!/usr/bin/env bash
# Build the q4m targets (q4m_load_check, _dgxi_q4m) in the v0.34 vLLM image (CUDA 13.0 toolchain, as every other build of this
# repo) into build/q4m_build. CPU only (no --gpus): safe to run next to the owner's server. Run on the box from ~/src/dgx-infer-q4m.
#   tools/q4m_ref/build.sh            # configure + build
#   tools/q4m_ref/build.sh test       # + python import of _dgxi_q4m (no GPU needed for import)
set -euo pipefail
cd "$(dirname "$0")/../.."
IMG=${IMG:-vllm/vllm-openai:v0.34.0-aarch64}
BUILD=${BUILD:-build/q4m_build}   # Q3: BUILD=build/q4m_build_dev builds next to a tree that a running GPU window still uses
exec docker run --rm --entrypoint bash -u "$(id -u):$(id -g)" -e HOME=/tmp -e MODE="${1:-build}" -e BUILD="$BUILD" -e J="${J:-8}" -v "$PWD":/src -w /src "$IMG" -c '
set -euo pipefail
TOOLS=/src/build/.pytools
export PATH="$TOOLS/bin:$PATH" PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$TOOLS"
mkdir -p "$TOOLS"
# review 4 (M20): the pip target is shared by concurrent builds: one installer at a time
exec 9>"$TOOLS.lock"; flock 9
for t in cmake ninja; do command -v "$t" >/dev/null 2>&1 || pip install -q --target "$TOOLS" "$t" || pip install -q --break-system-packages --target "$TOOLS" "$t"; done
python3 -c "import nanobind" 2>/dev/null || pip install -q --target "$TOOLS" nanobind || pip install -q --break-system-packages --target "$TOOLS" nanobind
flock -u 9
cmake -S /src -B "/src/$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release -DDGXI_Q4M=ON -DDGXI_PYTHON=ON -DDGXI_CUDART_SHARED=ON \
  -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DPython_EXECUTABLE="$(command -v python3)" \
  -Dnanobind_DIR="$(python3 -m nanobind --cmake_dir)" >/dev/null
cmake --build "/src/$BUILD" -j "${J:-8}" --target q4m_load_check _dgxi_q4m ngram_sidecar_q4m ngram_tests_q4m
if [ "$MODE" = test ]; then PYTHONPATH="/src/$BUILD" python3 -c "import _dgxi_q4m; print(\"import ok\", _dgxi_q4m.__file__)"; fi
'
