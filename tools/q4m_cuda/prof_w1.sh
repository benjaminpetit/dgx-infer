#!/usr/bin/env bash
# window 1: smoke test of nsys / ncu, then (if nsys works) the nsys runs
. /src/tools/q4m_cuda/prof_env.sh
cd /src
/src/tools/q4m_cuda/prof_smoke.sh > prof/logs/smoke.log 2>&1
if [ -f prof/smoke/t.nsys-rep ]; then
  /src/tools/q4m_cuda/prof_nsys.sh "${*:-decode spec spec_eager prefill}" > prof/logs/nsys.log 2>&1
else
  echo "nsys smoke failed, nsys steps skipped"
fi
