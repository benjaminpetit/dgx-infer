#!/usr/bin/env bash
# CPU unit tests of the Qwen4 PLE n-gram offload (sidecar format, builder, RowStore, host hash): csrc/engine_q4m/ngram_q4m/. No GPU, no CUDA,
# no docker: needs a C++20 compiler and python3 (the hash fixture check is pure Python). Runs on the Mac and on the box.
#   tools/ngram_q4m/run_cpu_tests.sh [test name]        (names: see csrc/engine_q4m/ngram_q4m/ngram_tests.cpp; default all)
#   SAN=thread tools/ngram_q4m/run_cpu_tests.sh          (ThreadSanitizer; SAN=address for ASan / UBSan)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=${NGRAM_BUILD:-${TMPDIR:-/tmp}/dgxi-ngram-q4m-build}
mkdir -p "$OUT"
CXX=${CXX:-c++}
FLAGS="-std=c++20 -O2 -g -Wall -Wextra -Icsrc -isystem third_party -pthread"
# the hardware CRC path must be compiled in, or the tests cannot compare it with the table
case "$(uname -m)" in
  aarch64|arm64) [ "$(uname -s)" = Darwin ] || FLAGS="$FLAGS -march=armv8-a+crc" ;;
  x86_64|amd64) FLAGS="$FLAGS -msse4.2" ;;
esac
case "${SAN:-}" in
  thread) FLAGS="$FLAGS -fsanitize=thread" ;;
  address) FLAGS="$FLAGS -fsanitize=address,undefined" ;;
esac
D=csrc/engine_q4m/ngram_q4m
SRC="$D/ngram_format.cpp $D/ple_sidecar.cpp $D/row_store.cpp"
$CXX $FLAGS -DDGXI_SOURCE_DIR="\"$PWD\"" $SRC $D/ngram_tests.cpp -o "$OUT/ngram_tests_q4m"
$CXX $FLAGS $SRC $D/ngram_sidecar_q4m.cpp -o "$OUT/ngram_sidecar_q4m"
python3 tests/ngram_q4m/gen_hash_vectors_q4m.py --check
"$OUT/ngram_tests_q4m" "$@"
