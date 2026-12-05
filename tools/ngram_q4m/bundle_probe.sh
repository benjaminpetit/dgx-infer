#!/usr/bin/env bash
# One GPU window: where does the cold-row decode cost come from? Quick decode A/B of resident against disk with 128 / 32 / 8 reader threads and early staging off.
#   BUILD=build/q4m_build3 tools/ngram_q4m/run_gpu.sh <label> bash tools/ngram_q4m/bundle_probe.sh <tag>
cd /src
T=${1:?tag}
R="python3 tools/ngram_q4m/ngram_check_q4m.py run --api serve --checks speedq"
SC=/ngram/ple_q4m.sidecar
run() { local name=$1; shift; "$@" > build/ple/${T}_$name.log 2>&1; echo "$name rc=$?"; }
run res   $R --mode resident --out build/ple/${T}_res.json
run t128  $R --mode disk --sidecar $SC --out build/ple/${T}_t128.json
run t32   $R --mode disk --sidecar $SC --threads 32 --out build/ple/${T}_t32.json
run t8    $R --mode disk --sidecar $SC --threads 8 --out build/ple/${T}_t8.json
run e0    $R --mode disk --sidecar $SC --early 0 --out build/ple/${T}_e0.json
run res2  $R --mode resident --out build/ple/${T}_res2.json
