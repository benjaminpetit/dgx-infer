#!/usr/bin/env bash
# PLD1 engine-level GPU window body (through tools/q4m_cuda/run_gpu_conc.sh). cwd /src in the container, model /model, drafter /ckpt, goldens /goldens.
#   DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/main MAXMIN=44 \
#     tools/q4m_cuda/run_gpu_conc.sh pld1 tools/q4m_dflash/pld1_w.sh TAG STEP...
# STEP: smoke | pexact (PLD1 exactness, copy-heavy + A1 prompts, 7 PLD configurations) | pspeed (paired PLD off / on, same process) | a2exact (a2_gates exact, DGXI_PLD=1)
#       | a2exact_l3 (same, DGXI_PLD_MINLEN=3) | s2exact | g3 | g3_l3 | serve (S4 prefix-cache serve gate, PLD on) | conc (4-slot concurrent greedy, PLD on)
cd /src
TAG=$1; shift
D=tools/q4m_dflash
O=build/q4m/pld1
mkdir -p $O build/q4m/s4
DVO=/src/server/draft_order_q4m.bin
export DGXI_DFLASH_DIR=/ckpt
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    smoke)      python3 $D/pld1_gates.py exact --prompts copy_textwrap,strata128 --n 160 --dv 65536 --dv-order $DVO --out $O/${TAG}_smoke.json ;;
    pexact)     python3 $D/pld1_gates.py exact --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4,agent,copy_textwrap,copy_heapq,copy_toolparse,copy_pldlive,copy_textwrap_think,copy_sched} --n ${N:-300} --dv 65536,0 --dv-order $DVO --out $O/${TAG}_pexact.json ;;
    pspeed)     python3 $D/pld1_gates.py speed --prompts ${SPROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4,agent,l14k,copy_textwrap,copy_heapq,copy_toolparse,copy_pldlive,copy_textwrap_think,copy_sched} --n ${N:-256} --reps ${REPS:-5} --dv 65536 --dv-order $DVO --minlen ${MINLEN:-12} --skip ${SKIP:-1} --out $O/${TAG}_pspeed.json ;;
    a2exact)    DGXI_PLD=1 python3 $D/a2_gates.py exact --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4,agent} --dv 65536,0 --dv-order $DVO --out $O/${TAG}_a2exact.json ;;
    a2exact_l3) DGXI_PLD=1 DGXI_PLD_MINLEN=3 python3 $D/a2_gates.py exact --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4,agent} --dv 65536,0 --dv-order $DVO --out $O/${TAG}_a2exact_l3.json ;;
    s2exact)    DGXI_PLD=1 DGXI_PLD_MINLEN=${MINLEN:-12} python3 $D/s2_gates.py exact --prompts ${PROMPTS:-chat1,code2,strata128,strata8k,p0,p1,p2,p3,p4} --k ${KS:-0,1,2,3,4,5,7} --dv ${DVS:-32768,0} --n 160 --dv-order $DVO --out $O/${TAG}_s2exact.json ;;
    g3)         DGXI_PLD=1 DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
    g3_l3)      DGXI_PLD=1 DGXI_PLD_MINLEN=3 DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3_l3.json --mode greedy --max-seq 8192 ;;
    serve)      DGXI_PLD=1 DGXI_PLD_MINLEN=${MINLEN:-12} DGXI_SPEC_DRAFTER=dflash DGXI_DF_RING_HASH=1 python3 $D/s4_gates.py serve --ref build/q4m/s4/ref.json --json $O/${TAG}_serve.json ;;
    conc)       DGXI_PLD=1 DGXI_PLD_MINLEN=${MINLEN:-12} DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
