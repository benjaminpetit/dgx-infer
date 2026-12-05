#!/usr/bin/env bash
# One GPU window: interleaved quick decode A/B (resident / disk early on / disk early off / resident / disk early on) + the shadow session gates.
#   tools/ngram_q4m/run_gpu.sh <label> bash tools/ngram_q4m/bundle_speed.sh <tag>
cd /src
T=${1:?tag}
C="python3 tools/ngram_q4m/ngram_check_q4m.py run --api serve --checks speedq"
SC=/ngram/ple_q4m.sidecar
$C --mode resident --out build/ple/${T}_q_res1.json > build/ple/${T}_q_res1.log 2>&1; echo "res1 rc=$?"
$C --mode disk --sidecar $SC --out build/ple/${T}_q_disk1.json > build/ple/${T}_q_disk1.log 2>&1; echo "disk1 rc=$?"
$C --mode disk --sidecar $SC --early 0 --out build/ple/${T}_q_disk_e0.json > build/ple/${T}_q_disk_e0.log 2>&1; echo "disk_e0 rc=$?"
$C --mode resident --out build/ple/${T}_q_res2.json > build/ple/${T}_q_res2.log 2>&1; echo "res2 rc=$?"
$C --mode disk --sidecar $SC --out build/ple/${T}_q_disk2.json > build/ple/${T}_q_disk2.log 2>&1; echo "disk2 rc=$?"
python3 tools/ngram_q4m/ngram_check_q4m.py run --api serve --mode shadow --sidecar $SC --checks sgreedy,ssampled,logprobs,cache,cancel --out build/ple/${T}_shadow_serve.json > build/ple/${T}_shadow_serve.log 2>&1; echo "shadow_serve rc=$?"
# memory (tracked device bytes after the server's warm-up sessions): resident and disk
for m in resident disk; do
  extra=""; [ $m != resident ] && extra="--sidecar $SC"
  python3 tools/ngram_q4m/ngram_check_q4m.py run --api serve --mode $m $extra --checks mem --out build/ple/${T}_mem_$m.json > build/ple/${T}_mem_$m.log 2>&1; echo "mem $m rc=$?"
done
