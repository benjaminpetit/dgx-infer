#!/usr/bin/env bash
# QB gate chain (docs/qwen4_results.md "QB"): the QS / PLD / S2 / S4 gates of qs_w.sh with the batched one-pass select ON (DGXI_QSA_ONEPASS=1 DGXI_QSA_ONEPASS_B=1, compose
# environment), then the QB kernel gate, the mixed-context end-to-end exactness and the speed A/B. Run on the box from the work dir:
#   BUILD=build/qb3 nohup tools/q4m_cuda/qb_chain.sh > build/qb_chain.log 2>&1 &
cd "$(dirname "$0")/../.."
export MODEL=$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207
export DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro -e DGXI_QSA_ONEPASS_B=1"
export BUILD=${BUILD:-build/qb3}
export MAXMIN=44
W=tools/q4m_cuda/run_gpu_conc.sh
S=tools/q4m_cuda/qs_w.sh
echo "=== chain kern+g3 $(date -Is)";  $W qbG $S QB kern g3 g3df
echo "=== chain exact $(date -Is)";    $W qbP $S QB pexact a2exact
echo "=== chain s2 $(date -Is)";       $W qbS $S QB s2exact serve conc
echo "=== chain qb $(date -Is)";       BUILD=$BUILD MODEL=$MODEL tools/q4m_cuda/run_gpu_prof.sh qbF env DGXI_QSA_ONEPASS=1 DGXI_QSA_ONEPASS_B=1 DGXI_MTP_EXP_FP4=1 DGXI_MTP_DENSE_FP8=1 DGXI_MTP_HEAD_FP8=1 \
  bash -c "tools/q4m_cuda/qb_w.sh kern kern3; tools/q4m_cuda/qb_w.sh exact x; tools/q4m_cuda/qb_w.sh bench final --ctx 8000,32000,62000,76000,120000 --cycles 60"
echo "=== chain done $(date -Is)"
