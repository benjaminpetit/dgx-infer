#!/usr/bin/env bash
# BR engine-level GPU window body (through tools/q4m_cuda/run_gpu_conc.sh; cwd /src in the container, model /model, drafter /ckpt, goldens /goldens):
#   MODEL=$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207 DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/qb4 MAXMIN=38 \
#     tools/q4m_cuda/run_gpu_conc.sh brN tools/q4m_cuda/br_w.sh TAG STEP...
# STEP: smoke | greedy1 (policy) | greedy2 (random-mix stress seam) | greedy0 (flag off, control) | seed | ref | e2e | g3 | pexact | bench0 | bench1 (br_bench.py, flag off / on)
cd /src
TAG=$1; shift
O=build/q4m/br
mkdir -p $O build/q4m/s4
DVO=/src/server/draft_order_q4m.bin
export DGXI_DFLASH_DIR=/ckpt DGXI_MTP_EXP_FP4=1 DGXI_MTP_DENSE_FP8=1 DGXI_MTP_HEAD_FP8=1 DGXI_QSA_ONEPASS=1 DGXI_QSA_ONEPASS_B=1
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    smoke)   DGXI_BATCH_ROWS=1 DGXI_PLD_MTP=1 DGXI_PLD=1 DGXI_PLD_MTP_MINLEN=8 python3 tools/q4m_cuda/br_gates.py greedy --trials ${TRIALS:-3} --n 96 --json $O/${TAG}_smoke.json ;;
    greedy0) DGXI_BATCH_ROWS=0 DGXI_PLD_MTP=1 DGXI_PLD=1 DGXI_PLD_MTP_MINLEN=8 python3 tools/q4m_cuda/br_gates.py greedy --trials ${TRIALS:-12} --seed ${SEED:-1} --json $O/${TAG}_greedy0.json ;;
    greedy1) DGXI_BATCH_ROWS=1 DGXI_PLD_MTP=1 DGXI_PLD=1 DGXI_PLD_MTP_MINLEN=${MINLEN:-8} python3 tools/q4m_cuda/br_gates.py greedy --trials ${TRIALS:-12} --seed ${SEED:-1} --json $O/${TAG}_greedy1.json ;;
    greedy2) DGXI_BATCH_ROWS=2 DGXI_PLD_MTP=1 DGXI_PLD=1 DGXI_PLD_MTP_MINLEN=${MINLEN:-3} python3 tools/q4m_cuda/br_gates.py greedy --trials ${TRIALS:-12} --seed ${SEED:-2} --json $O/${TAG}_greedy2.json ;;
    seed)    DGXI_SPEC_DRAFTER=mtp DGXI_BATCH_ROWS=${BR:-1} DGXI_PLD_MTP=1 python3 tools/q4m_cuda/br_gates.py seed --dv-order $DVO ;;
    ref)     DGXI_SPEC_DRAFTER=mtp python3 tools/q4m_cuda/br_gates.py ref --arms ${ARMS:-rep,hot,allp} --N ${N:-3000} --n-tok ${NTOK:-12} --dv-order $DVO --out $O/${TAG}_refs.npz ;;
    e2e)     DGXI_SPEC_DRAFTER=mtp DGXI_BATCH_ROWS=${BR:-1} DGXI_PLD_MTP=1 python3 tools/q4m_cuda/br_gates.py e2e --runs ${RUNS:-rep+hot+allp,rep+hot} --refs ${REFS:-$O/refs.npz} --N ${N:-3000} --n-tok ${NTOK:-12} --dv-order $DVO --json $O/${TAG}_e2e.json ;;
    g3)      DGXI_PLD_MTP=1 DGXI_BATCH_ROWS=${BR:-1} DGXI_SPEC_DRAFTER=mtp DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
    pexact)  DGXI_PLD_MTP=1 DGXI_BATCH_ROWS=${BR:-1} python3 tools/q4m_dflash/pld1_gates.py exact --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,p0,p1,agent,copy_textwrap,copy_heapq,copy_toolparse,copy_sched} --n ${N:-200} --dv 65536,0 --dv-order $DVO --out $O/${TAG}_pexact.json ;;
    bench0)  DGXI_SPEC_DRAFTER=mtp DGXI_PLD_MTP=1 DGXI_BATCH_ROWS=0 python3 tools/q4m_cuda/br_bench.py --dv-order $DVO --json $O/${TAG}_bench0.json ;;
    bench1)  DGXI_SPEC_DRAFTER=mtp DGXI_PLD_MTP=1 DGXI_BATCH_ROWS=1 python3 tools/q4m_cuda/br_bench.py --dv-order $DVO --json $O/${TAG}_bench1.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
