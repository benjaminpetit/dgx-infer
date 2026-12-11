#!/usr/bin/env bash
# TC2 (docs/qwen4_tc_stage2_plan.md): one GPU window through run_gpu_conc.sh (flock /tmp/q4m-gpu.lock, MemAvailable floor, watchdog).
#   TC=1|0 sets DGXI_TC_ROWS inside the container (TC unset: the variable is not passed, i.e. the default), BR likewise for DGXI_BATCH_ROWS,
#   MAXMIN (default 40), MODEL (default the mtp1207 checkpoint), BUILD (default build/q4m_build), EXTRA_OPTS (more docker options)
# usage (box, from the work dir): tools/q4m_cuda/tc2_w.sh <label> <command...>
cd "$(dirname "$0")/../.."
export MODEL=${MODEL:-$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207}
export MAXMIN=${MAXMIN:-40}
export DOCKER_OPTS="-v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro -v $HOME/models/qwen4-dflash2:/ckpt:ro ${TC:+-e DGXI_TC_ROWS=$TC} ${BR:+-e DGXI_BATCH_ROWS=$BR} ${EXTRA_OPTS:-}"
exec tools/q4m_cuda/run_gpu_conc.sh "tc2_$1" "${@:2}"
