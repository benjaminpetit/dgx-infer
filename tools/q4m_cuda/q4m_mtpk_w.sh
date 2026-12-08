#!/usr/bin/env bash
# window body: cwd /src, model /model, goldens /goldens. usage: q4m_mtpk_w.sh TAG STEP...   (run through run_gpu_conc.sh)
cd /src
TAG=$1; shift
O=build/q4m/mtpk; mkdir -p $O
export DGXI_SPEC_DRAFTER=mtp DGXI_DV_ORDER=/src/server/draft_order_q4m.bin
DVO=$DGXI_DV_ORDER
B="python3 tools/q4m_cuda/q4m_mtpk_bench.py --model /model --dv-order $DVO"
CF=${CFG:-k1:1,k2:2,k3:3,k4:4,auto_old:0:old,auto_new:0:new}
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    fit)  $B --tag $TAG --prompts strata128,strata8k,l32k --mode greedy,sampled --cfg k1:1,k2:2,k3:3,k4:4,k5:5 --reps ${REPS:-3} --out $O/${TAG}_fit.json ;;
    four) $B --tag $TAG --prompts strata128,chat1,code2,strata8k --mode greedy,sampled --reps ${REPS:-5} --cfg $CF --out $O/${TAG}_four.json ;;
    a1a)  $B --tag $TAG --prompts bench128,l8k,p0,p1,p2 --mode greedy,sampled --reps ${REPS:-5} --cfg $CF --out $O/${TAG}_a1a.json ;;
    a1b)  $B --tag $TAG --prompts p3,p4,agent,l14k --mode greedy,sampled --reps ${REPS:-5} --cfg $CF --out $O/${TAG}_a1b.json ;;
    a1)   $B --tag $TAG --prompts bench128,l8k,p0,p1,p2,p3,p4,agent,l14k --mode greedy,sampled --reps ${REPS:-5} --cfg $CF --out $O/${TAG}_a1.json ;;
    l32)  $B --tag $TAG --prompts l32k --mode greedy,sampled --reps ${REPS:-3} --cfg $CF --out $O/${TAG}_l32.json ;;
    g3)   python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
    seed) python3 tools/q4m_cuda/q4m_spec_samp.py --model /model --out $O/${TAG}_seed.json --mode seed,accept ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
