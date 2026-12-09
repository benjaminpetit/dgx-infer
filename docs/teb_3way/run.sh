#!/usr/bin/env bash
# usage: run.sh engine mode(nothink|think) parallel
E=$1; M=$2; P=$3; cd /private/tmp/claude-501/s/635195049867/scratchpad/teb3
if [ $M = nothink ]; then T=300; X=--no-think; else T=900; X=; fi
L=$E-$M-p$P
s=$(date +%s)
/private/tmp/claude-501/-Users-user-src-dgx-infer/c9729922-52ea-4749-9c4b-21ea7aa42543/scratchpad/teb-venv/bin/tool-eval-bench run --base-url http://gx10:8000 --model Qwen4-35B-A3B --backend unknown --hardmode --seed 42 --parallel $P --timeout $T $X --no-live --label $L --output-dir out/$L --json-file out/$L.json > out/$L.stdout 2> out/$L.stderr
echo "rc=$? wall=$(( $(date +%s)-s ))s" > out/$L.wall
