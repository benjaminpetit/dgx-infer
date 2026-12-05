#!/usr/bin/env bash
# The final gate window (one lock hold) on the merged build: quick interleaved decode A/B first, then every bitwise gate (py and serve APIs,
# resident / shadow / disk), the full speed runs, the reference path, memory at 131072 and 524288.
#   BUILD=build/q4m_build3 tools/ngram_q4m/run_gpu.sh <label> bash tools/ngram_q4m/bundle_final.sh <tag>
cd /src
T=${1:?tag}
R="python3 tools/ngram_q4m/ngram_check_q4m.py run"
SC=/ngram/ple_q4m.sidecar
run() { local name=$1; shift; "$@" > build/ple/${T}_$name.log 2>&1; echo "$name rc=$?"; }
run q_res1   $R --api serve --mode resident --checks speedq --out build/ple/${T}_q_res1.json
run q_disk1  $R --api serve --mode disk --sidecar $SC --checks speedq --out build/ple/${T}_q_disk1.json
run q_res2   $R --api serve --mode resident --checks speedq --out build/ple/${T}_q_res2.json
run q_disk2  $R --api serve --mode disk --sidecar $SC --checks speedq --out build/ple/${T}_q_disk2.json
run res_py   $R --api py --mode resident --out build/ple/${T}_res_py.json
run disk_py  $R --api py --mode disk --sidecar $SC --out build/ple/${T}_disk_py.json
run shadow_py $R --api py --mode shadow --sidecar $SC --out build/ple/${T}_shadow_py.json
run res_serve $R --api serve --mode resident --out build/ple/${T}_res_serve.json
run disk_serve $R --api serve --mode disk --sidecar $SC --out build/ple/${T}_disk_serve.json
run shadow_serve $R --api serve --mode shadow --sidecar $SC --checks sgreedy,ssampled,logprobs,cache,cancel --out build/ple/${T}_shadow_serve.json
for m in resident shadow disk; do
  extra=""; [ $m != resident ] && extra="--sidecar $SC"
  run ref_$m $R --api py --mode $m $extra --checks ref --out build/ple/${T}_ref_$m.json
done
for m in resident disk; do
  extra=""; [ $m != resident ] && extra="--sidecar $SC"
  run mem_$m $R --api serve --mode $m $extra --checks mem --out build/ple/${T}_mem_$m.json
done
run mem512_disk $R --api serve --mode disk --sidecar $SC --checks mem --max-seq 524288 --out build/ple/${T}_mem512_disk.json
run mem512_res $R --api serve --mode resident --checks mem --max-seq 524288 --out build/ple/${T}_mem512_res.json
