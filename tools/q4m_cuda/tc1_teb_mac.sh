#!/bin/bash
# TC1: tool-eval-bench 3.2.0 hardmode (docs/tool_eval_bench.md) from the Mac against the TC1 HTTP window on the box (:8001, started by
# `TC=0|1 tools/q4m_cuda/tc1_http_host.sh LABEL ... hold` on the box). Waits for /health, runs thinking off then on (temperature 0, seed 42, parallel 1), records the wall
# time of each run, then touches build/q4m/s4/HOLD_DONE on the box so that the window closes.
#   usage: pld1_teb_mac.sh LABEL OUTDIR VENV [MODES]   (start it only after the window of LABEL is ready: another agent may serve on :8001 before)
LABEL=$1; OUT=$2; VENV=$3
BOX=gx10
mkdir -p "$OUT"
until ssh -o BatchMode=yes $BOX "test -f ~/src/dgx-infer-q4m-tc1/build/q4m/s4/READY_$LABEL"; do sleep 20; done  # TC1: our window is up (not another agent's :8001)
until [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 http://$BOX:8001/health)" = 200 ]; do sleep 10; done
echo "$(date +%FT%T) server up"
for M in ${4:-nothink think}; do
  EXTRA=""; TO=900
  [ "$M" = nothink ] && { EXTRA="--no-think"; TO=300; }
  s=$(date +%s)
  "$VENV/bin/tool-eval-bench" run --base-url http://$BOX:8001 --model Qwen4-35B-A3B --backend unknown --hardmode --seed 42 --parallel 1 --timeout $TO $EXTRA --no-live \
    --label $LABEL-$M --output-dir "$OUT/$LABEL-$M" --json-file "$OUT/$LABEL-$M.json" > "$OUT/$LABEL-$M.stdout" 2> "$OUT/$LABEL-$M.stderr"
  echo "rc=$? wall=$(( $(date +%s) - s ))s" > "$OUT/$LABEL-$M.wall"
  echo "$(date +%FT%T) $LABEL-$M $(cat "$OUT/$LABEL-$M.wall")"
done
ssh -o BatchMode=yes $BOX 'touch ~/src/dgx-infer-q4m-tc1/build/q4m/s4/HOLD_DONE'
echo "$(date +%FT%T) done"
