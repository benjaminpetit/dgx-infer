#!/usr/bin/env bash
# LX queue: the remaining GPU windows, one after the other (each through run_lx.sh: lock, 60 GiB floor, watchdog). Detached start on the box:
#   cd ~/src/dgx-infer-q4m-lx; setsid nohup tools/q4m_cuda/queue_lx.sh > build/q4m/lx/queue.log 2>&1 < /dev/null &
cd "$(dirname "$0")/../.."
L=build/q4m/lx
tools/q4m_cuda/run_lx.sh oldnew bash -c "PYTHONPATH=/src/build/q4m_old:/src/tools/q4m_ref python3 tools/q4m_cuda/q4m_lx_oldnew.py --out $L/oldnew_old.json; python3 tools/q4m_cuda/q4m_lx_oldnew.py --out $L/oldnew_new.json" > $L/oldnew.log 2>&1
tools/q4m_cuda/run_lx.sh cacheA python3 tools/q4m_cuda/q4m_cache_check.py --sections A --lens 262144,524288,1046000 --max-seq 1048576 --out $L/cacheA.json > $L/cacheA.log 2>&1
tools/q4m_cuda/run_lx.sh http1 bash tools/q4m_cuda/http_lx.sh 1048576 $L/http1m.json --opts '{"arena_mib":1024}' > $L/http1m.log 2>&1
LX_RAW=1 tools/q4m_cuda/run_lx.sh vllm256 tools/q4m_cuda/vllm_needles_lx.sh $L/vllm_needles_256.json 128k,256k 262500 14 > $L/vllm256.log 2>&1
LX_RAW=1 tools/q4m_cuda/run_lx.sh vllm512 tools/q4m_cuda/vllm_needles_lx.sh $L/vllm_needles_512.json 512k 524800 28 > $L/vllm512.log 2>&1
