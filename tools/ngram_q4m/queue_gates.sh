#!/usr/bin/env bash
# Runs the PLE offload gate windows one after the other (each one takes the GPU lock itself, tools/ngram_q4m/run_gpu.sh), then the CPU-side compares.
#   tools/ngram_q4m/queue_gates.sh <tag> <window...>      windows: res_py shadow_py disk_py res_serve shadow_serve disk_serve   (results build/ple/<tag>_*.json)
# Box, from ~/src/dgx-infer-q4m-ple. Never starts the server; stops nothing but its own containers.
set -u
cd "$(dirname "$0")/../.."
TAG=${1:?tag}
shift
mkdir -p build/ple
C="python3 tools/ngram_q4m/ngram_check_q4m.py run"
SC=/ngram/ple_q4m.sidecar
for w in "$@"; do
  case $w in
    res_py) tools/ngram_q4m/run_gpu.sh ${TAG}_$w $C --api py --mode resident --out build/ple/${TAG}_$w.json ;;
    shadow_py) tools/ngram_q4m/run_gpu.sh ${TAG}_$w $C --api py --mode shadow --sidecar $SC --out build/ple/${TAG}_$w.json ;;
    disk_py) tools/ngram_q4m/run_gpu.sh ${TAG}_$w $C --api py --mode disk --sidecar $SC --out build/ple/${TAG}_$w.json ;;
    res_serve) tools/ngram_q4m/run_gpu.sh ${TAG}_$w $C --api serve --mode resident --out build/ple/${TAG}_$w.json ;;
    shadow_serve) tools/ngram_q4m/run_gpu.sh ${TAG}_$w $C --api serve --mode shadow --sidecar $SC --checks sgreedy,ssampled,logprobs,cache,cancel,fault --out build/ple/${TAG}_$w.json ;;
    disk_serve) tools/ngram_q4m/run_gpu.sh ${TAG}_$w $C --api serve --mode disk --sidecar $SC --out build/ple/${TAG}_$w.json ;;
    *) echo "unknown window $w" ;;
  esac > build/ple/${TAG}_$w.log 2>&1
  echo "$(date -Is) window $w rc=$?" >> build/ple/${TAG}_queue.txt
done
echo "$(date -Is) queue done" >> build/ple/${TAG}_queue.txt
