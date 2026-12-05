#!/usr/bin/env bash
# One GPU window (one lock hold) for the remaining PLE gate runs, back to back: tools/ngram_q4m/run_gpu.sh <label> bash tools/ngram_q4m/bundle.sh <tag>
cd /src
T=${1:?tag}
C="python3 tools/ngram_q4m/ngram_check_q4m.py run"
SC=/ngram/ple_q4m.sidecar
$C --api serve --mode disk --sidecar $SC --out build/ple/${T}_disk_serve.json > build/ple/${T}_disk_serve.log 2>&1; echo "disk_serve rc=$?"
$C --api serve --mode shadow --sidecar $SC --checks sgreedy,ssampled,logprobs,cache,cancel --out build/ple/${T}_shadow_serve.json > build/ple/${T}_shadow_serve.log 2>&1; echo "shadow_serve rc=$?"
for m in resident shadow disk; do
  extra=""; [ $m != resident ] && extra="--sidecar $SC"
  $C --api py --mode $m $extra --checks ref --out build/ple/${T}_ref_$m.json > build/ple/${T}_ref_$m.log 2>&1; echo "ref $m rc=$?"
done
