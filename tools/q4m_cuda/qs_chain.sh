#!/usr/bin/env bash
# QS chain: the GPU windows of docs/qwen4_results.md "QS" one after the other (each takes the lock through run_gpu_conc.sh, windows < 45 min). Run on the box from the work dir:
#   BUILD=build/main3 nohup tools/q4m_cuda/qs_chain.sh > build/qs_chain.log 2>&1 &
cd "$(dirname "$0")/../.."
export MODEL=$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207
export DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro"
export BUILD=${BUILD:-build/main3}
export MAXMIN=44
W=tools/q4m_cuda/run_gpu_conc.sh
S=tools/q4m_cuda/qs_w.sh
echo "=== chain bench $(date -Is)";   $W qsB $S B bench bench256
echo "=== chain needles $(date -Is)"; $W qsN $S N needles128 needles256
echo "=== chain pexact $(date -Is)";  $W qsP $S P pexact a2exact
echo "=== chain s2 $(date -Is)";      $W qsS $S S s2exact serve conc
echo "=== chain done $(date -Is)"
