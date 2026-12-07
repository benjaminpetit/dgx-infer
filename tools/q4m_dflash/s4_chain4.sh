#!/usr/bin/env bash
# S4 after the review fixes: final-build gates (build/v10). Box, work dir:
#   BUILD=build/v10 setsid nohup tools/q4m_dflash/s4_chain4.sh > build/s4_chain4.log 2>&1 < /dev/null &
cd "$(dirname "$0")/../.."
export BUILD=${BUILD:-build/v10}
OPTS='-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro'
run() { DOCKER_OPTS="$(eval echo $OPTS)" MAXMIN=${MAXMIN:-120} tools/q4m_cuda/run_gpu_conc.sh "$@"; }
run s4w7 tools/q4m_dflash/s4_w.sh w7 serve sampled ttft_dfl ttft_mtp conc g3
tools/q4m_dflash/s4_http_host.sh y_dfl dflash greedy reuse seq conc quick
run s4w8 tools/q4m_dflash/s4_w.sh w8 cache_dfl
run s4w9 tools/q4m_dflash/s4_w.sh w9 cache_mtp
echo chain4 done
