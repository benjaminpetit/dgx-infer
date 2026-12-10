#!/usr/bin/env bash
# TC1 step 5 (phase 8.5 method): vLLM rows of the 24K-128K long band, one GPU window per STEP (run_gpu_conc.sh with the qwen4 vLLM image).
#   gold      cutlass DECODE goldens (64 greedy tokens + top-20) of l24k..l128k  -> build/tc1/long_cutlass/<p>/tokens.json
#   tfcut     cutlass prefill teacher-forced top-20 on the gold continuation      -> build/tc1/tf_cutlass_long.json
#   needle    cutlass needle retrieval, 32K / 64K / 128K x 5 depths x 2 needles     -> build/tc1/vllm_needles.json
#   tfauto    auto (default MoE backend) prefill teacher-forced                     -> build/tc1/tf_auto_long.json
# usage (box, work dir): tools/q4m_cuda/tc1_vllm_long.sh STEP...      (prompts: build/tc1/long, made by make_long_q4m.py)
cd "$(dirname "$0")/../.."
P=${PROMPTS:-l24k,l32k,l48k,l64k,l96k,l128k}
SPECS=$(echo $P | tr ',' '\n' | sed 's#$#=/src/build/tc1/long_cutlass#' | sed 's#^\(l[0-9]*k\)=#\1=#' | paste -sd, -)
export MODEL=$HOME/models/qwen4-35b-a3b-nvfp4-lil  # the reference checkpoint (main shards identical to the mtp1207 dir)
export IMG=vllm/vllm-openai:qwen4-arm64-cu132
export MAXMIN=${MAXMIN:-44}
mkdir -p $HOME/.cache/q4m-vllm-tc1
export DOCKER_OPTS="-e HF_HUB_OFFLINE=1 -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e VLLM_CACHE_ROOT=/cache/vllm -e TRITON_CACHE_DIR=/cache/triton -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer -v $HOME/.cache/q4m-vllm-tc1:/cache"
R=tools/q4m_cuda/run_gpu_conc.sh
for st in "$@"; do
  case $st in
    gold)   $R tc1_vgold python3 tools/ref_dump_q4m/vllm_long_tokens.py --moe-backend cutlass --prompts $P --long-dir /src/build/tc1/long \
              --out /src/build/tc1/long_cutlass --max-model-len 131200 --kv-gib 6 --n 64 > build/tc1/vllm_gold.log 2>&1 ;;
    tfcut)  $R tc1_vtfcut python3 tools/ref_dump_q4m/tf_long_logprobs.py --moe-backend cutlass --specs $SPECS --out /src/build/tc1/tf_cutlass_long.json \
              --max-model-len 131200 --chunk 4096 --kv-gib 6 > build/tc1/vllm_tfcut.log 2>&1 ;;
    needle) $R tc1_vneedle python3 tools/ref_dump_q4m/vllm_needles_lx.py --needles /src/build/tc1/needles --lens 32k,64k,128k --max-model-len 131500 --kv-gib 6 \
              --out /src/build/tc1/vllm_needles.json > build/tc1/vllm_needles.log 2>&1 ;;
    tfauto) $R tc1_vtfauto python3 tools/ref_dump_q4m/tf_long_logprobs.py --moe-backend auto --specs $SPECS --out /src/build/tc1/tf_auto_long.json \
              --max-model-len 131200 --chunk 4096 --kv-gib 6 > build/tc1/vllm_tfauto.log 2>&1 ;;
  esac
  echo "$(date -Is) vllm $st rc=$?"
done
