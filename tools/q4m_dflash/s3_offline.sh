#!/usr/bin/env bash
# S3 offline gate windows, sequential (each through run_gpu_conc.sh: flock, floor, watchdog). Run on the box from the work dir:
#   tools/q4m_dflash/s3_offline.sh   (S3 build = build/s3a, S2 comparison build = build/s2v7)
cd "$(dirname "$0")/../.."
G="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro"
W=tools/q4m_dflash/s3_w.sh
RUN=tools/q4m_cuda/run_gpu_conc.sh
DOCKER_OPTS="$G -e DGXI_SPEC_DRAFTER=dflash -e DGXI_DF_SAMPLED=1 -e DGXI_DFLASH_DIR=/ckpt" BUILD=build/s3a MAXMIN=90 $RUN s3 $W t4 greedy_df g3
DOCKER_OPTS="$G" BUILD=build/s3a MAXMIN=90 $RUN s3 $W t5 greedy_mtp sampdump g12
DOCKER_OPTS="$G -e DGXI_SPEC_DRAFTER=dflash -e DGXI_DF_SAMPLED=1 -e DGXI_DFLASH_DIR=/ckpt" BUILD=build/s2v7 MAXMIN=60 $RUN s3 $W u4 greedy_df
DOCKER_OPTS="$G" BUILD=build/s2v7 MAXMIN=60 $RUN s3 $W u5 greedy_mtp sampdump
echo ALLDONE
