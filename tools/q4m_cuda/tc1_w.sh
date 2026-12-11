#!/usr/bin/env bash
# TC1 (docs/qwen4_tc_stage1_plan.md): one GPU window through run_gpu_conc.sh (flock /tmp/q4m-gpu.lock, MemAvailable floor, watchdog).
#   TC=1|0 (DGXI_TC_ROWS inside the container, default 1), MAXMIN (default 40), MODEL (default the mtp1207 checkpoint), BUILD (default build/q4m_build)
# usage (box, from the work dir): tools/q4m_cuda/tc1_w.sh <label> <command...>     logs go wherever the caller redirects
cd "$(dirname "$0")/../.."
export MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207}
export MAXMIN=${MAXMIN:-40}
export DOCKER_OPTS="-v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro -e DGXI_TC_ROWS=${TC:-1} ${TCR:+-e DGXI_TC_REPACK=$TCR} ${EXTRA_OPTS:-}"
exec tools/q4m_cuda/run_gpu_conc.sh "tc1_$1" "${@:2}"
