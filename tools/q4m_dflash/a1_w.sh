#!/usr/bin/env bash
# A1 GPU window body (run through tools/q4m_cuda/run_gpu_conc.sh): dumps + exact greedy replay (a1_gates.py). cwd /src in the container, model /model, drafter /ckpt, goldens /goldens.
#   DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/main \
#     tools/q4m_cuda/run_gpu_conc.sh a1 tools/q4m_dflash/a1_w.sh TAG STEP...      (STEP = greedy | sampled | smoke)
cd /src
TAG=$1; shift
D=tools/q4m_dflash
O=build/q4m/a1/$TAG
mkdir -p $O
DVO=/src/server/draft_order_q4m.bin
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    smoke)   python3 $D/a1_gates.py greedy --prompts strata128 --n 64 --dv-order $DVO --out-dir $O/smoke
             python3 $D/a1_gates.py sampled --prompts chat1 --n 64 --seeds 101 --dv-order $DVO --out-dir $O/smoke ;;
    greedy)  python3 $D/a1_gates.py greedy --dv-order $DVO --out-dir $O/greedy ;;
    sampled) python3 $D/a1_gates.py sampled --dv-order $DVO --out-dir $O/sampled ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
