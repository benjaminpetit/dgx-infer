#!/usr/bin/env bash
# S4 after the merge of main (S3): re-run of the gates on the merged build (build/v9).
#   BUILD=build/v9 setsid nohup tools/q4m_dflash/s4_chain3.sh > build/s4_chain3.log 2>&1 < /dev/null &
cd "$(dirname "$0")/../.."
export BUILD=${BUILD:-build/v9}
OPTS='-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro'
run() { DOCKER_OPTS="$(eval echo $OPTS)" MAXMIN=${MAXMIN:-120} tools/q4m_cuda/run_gpu_conc.sh "$@"; }
run s4w6 tools/q4m_dflash/s4_w.sh w6 serve sampled ttft_dfl ttft_mtp conc g3
tools/q4m_dflash/s4_http_host.sh y_dfl dflash greedy reuse seq conc quick
echo chain3 done
