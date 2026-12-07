#!/usr/bin/env bash
# S4: the GPU windows after the build, one after the other (each takes /tmp/q4m-gpu.lock itself through run_gpu_conc.sh). Box, work dir:
#   BUILD=build/v8 setsid nohup tools/q4m_dflash/s4_chain.sh > build/s4_chain2.log 2>&1 < /dev/null &
# build/q4m/s4/ref.json = `s4_w.sh ref` (the non-speculative reference of the conversations, written once), + `ref4` (the turn-4 prompts).
cd "$(dirname "$0")/../.."
export BUILD=${BUILD:-build/v8}
OPTS='-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro'
run() { DOCKER_OPTS="$(eval echo $OPTS)" MAXMIN=${MAXMIN:-120} tools/q4m_cuda/run_gpu_conc.sh "$@"; }
run s4w5 tools/q4m_dflash/s4_w.sh w5 ref4
cp build/q4m/s4/ref4.json build/q4m/s4/ref.json
tools/q4m_dflash/s4_http_host.sh x_dfl dflash greedy reuse seq conc quick
tools/q4m_dflash/s4_http_host.sh x_mtp mtp seq conc quick
MAXSEQ=131072 tools/q4m_dflash/s4_http_host.sh x_dfl131 dflash bad
run s4w3 tools/q4m_dflash/s4_w.sh w3 cache_dfl
run s4w4 tools/q4m_dflash/s4_w.sh w4 cache_mtp
echo chain done
