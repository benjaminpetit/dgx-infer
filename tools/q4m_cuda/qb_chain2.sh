#!/usr/bin/env bash
# QB re-gate after review fixes (docs/qwen4_results.md QB.7)
cd "$(dirname "$0")/../.."
export MODEL=$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207
export DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro -e DGXI_QSA_ONEPASS_B=1"
export BUILD=${BUILD:-build/qb4}
export MAXMIN=44
echo "=== chain2 qs_w $(date -Is)"; tools/q4m_cuda/run_gpu_conc.sh qbG2 tools/q4m_cuda/qs_w.sh QB2 kern g3 g3df conc
echo "=== chain2 qb $(date -Is)"; tools/q4m_cuda/run_gpu_prof.sh qbF2 env DGXI_QSA_ONEPASS=1 DGXI_QSA_ONEPASS_B=1 DGXI_MTP_EXP_FP4=1 DGXI_MTP_DENSE_FP8=1 DGXI_MTP_HEAD_FP8=1 \
  bash -c "tools/q4m_cuda/qb_w.sh kern kern4; tools/q4m_cuda/qb_w.sh exact x; tools/q4m_cuda/qb_w.sh bench final4 --ctx 62000,76000,120000 --nseq 2,4 --cycles 40"
echo "=== chain2 http off $(date -Is)"; QB=0 ONEPASS=1 CONCS="4" MAXMIN=50 tools/q4m_dflash/qb_http_host.sh qbH20 exact conc
echo "=== chain2 http on $(date -Is)"; QB=1 ONEPASS=1 AREPS=24 MAXMIN=55 tools/q4m_dflash/qb_http_host.sh qbH21 exact conc agent4
echo "=== chain2 done $(date -Is)"
