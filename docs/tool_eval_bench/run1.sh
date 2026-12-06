#!/bin/bash
# usage: run1.sh ENGINE MODE(nothink|think) PARALLEL TIMEOUT
E=$1; M=$2; P=$3; T=$4
cd /private/tmp/claude-501/-Users-user-src-dgx-infer/c9729922-52ea-4749-9c4b-21ea7aa42543/scratchpad
EXTRA=""; [ "$M" = nothink ] && EXTRA="--no-think"
s=$(date +%s)
teb-venv/bin/tool-eval-bench run --base-url http://gx10:8000 --model Qwen4-35B-A3B --backend ${BACKEND:-unknown} --hardmode --seed 42 --parallel $P --timeout $T $EXTRA --no-live --label $E-$M --output-dir out/$E-$M --json-file out/$E-$M.json > out/$E-$M.stdout 2> out/$E-$M.stderr
echo "rc=$? wall=$(( $(date +%s)-s ))s" > out/$E-$M.wall
