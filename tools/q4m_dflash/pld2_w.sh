#!/usr/bin/env bash
# PLD2 engine-level GPU window body (through tools/q4m_cuda/run_gpu_conc.sh). cwd /src in the container, model /model (use MODEL=$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207), drafter /ckpt, goldens /goldens.
#   MODEL=... DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/main MAXMIN=44 \
#     tools/q4m_cuda/run_gpu_conc.sh pld2 tools/q4m_dflash/pld2_w.sh TAG STEP...
# STEP: synth | seed | nohit | e2e (E2EONLY=0,1,.. N=3000) | g3 (Q5 G3, MTP, DGXI_PLD_MTP=1) | g3_l3 | pexact (PLD1 exactness set with DGXI_PLD_MTP=1) | a2exact | s2exact | serve | conc
#       | mtpk (cost microbench: fixed K = 1..7 sampled / greedy, PROMPTS=...)
cd /src
TAG=$1; shift
D=tools/q4m_dflash
O=build/q4m/pld2
mkdir -p $O build/q4m/s4
DVO=/src/server/draft_order_q4m.bin
export DGXI_DFLASH_DIR=/ckpt
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    synth)   python3 $D/pld2_gates.py --model /model --mode synth --n-synth ${NSYNTH:-400000} --synth-off ${SOFF:-0} --out $O/${TAG}_synth${SOFF:+_$SOFF}.json ;;
    seed)    DGXI_SPEC_DRAFTER=mtp python3 $D/pld2_gates.py --model /model --mode seed --dv-order $DVO --out $O/${TAG}_seed.json ;;
    nohit)   DGXI_SPEC_DRAFTER=mtp python3 $D/pld2_gates.py --model /model --mode nohit --dv-order $DVO --out $O/${TAG}_nohit.json ;;
    e2e)     DGXI_SPEC_DRAFTER=mtp python3 $D/pld2_gates.py --model /model --mode e2e --n ${N:-3000} --n-tok ${NTOK:-12} --e2e-only ${E2EONLY:-} --dv-order $DVO --out $O/${TAG}_e2e${E2EONLY:+_$E2EONLY}.json ;;
    g3)      DGXI_PLD_MTP=1 DGXI_SPEC_DRAFTER=mtp DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
    g3_l3)   DGXI_PLD_MTP=1 DGXI_PLD_MTP_MINLEN=3 DGXI_SPEC_DRAFTER=mtp DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3_l3.json --mode greedy --max-seq 8192 ;;
    g3df)    DGXI_PLD=1 DGXI_PLD_MTP=1 DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3df.json --mode greedy --max-seq 8192 ;;
    pexact)  DGXI_PLD_MTP=1 python3 $D/pld1_gates.py exact --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4,agent,copy_textwrap,copy_heapq,copy_toolparse,copy_pldlive,copy_textwrap_think,copy_sched} --n ${N:-300} --dv 65536,0 --dv-order $DVO --out $O/${TAG}_pexact.json ;;
    a2exact) DGXI_PLD=1 DGXI_PLD_MTP=1 python3 $D/a2_gates.py exact --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4,agent} --dv 65536,0 --dv-order $DVO --out $O/${TAG}_a2exact.json ;;
    s2exact) DGXI_PLD=1 DGXI_PLD_MTP=1 python3 $D/s2_gates.py exact --prompts ${PROMPTS:-chat1,code2,strata128,strata8k,p0,p1,p2,p3,p4} --k ${KS:-0,1,2,3,4,5,7} --dv ${DVS:-32768,0} --n 160 --dv-order $DVO --out $O/${TAG}_s2exact.json ;;
    serve)   DGXI_PLD=1 DGXI_PLD_MTP=1 DGXI_SPEC_DRAFTER=dflash DGXI_DF_RING_HASH=1 python3 $D/s4_gates.py serve --ref build/q4m/s4/ref.json --json $O/${TAG}_serve.json ;;
    conc)    DGXI_PLD=1 DGXI_PLD_MTP=1 DGXI_PLD_MINLEN=${MINLEN:-12} DGXI_PLD_MTP_MINLEN=${MINLEN:-8} DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc.json ;;
    mtpk)    DGXI_SPEC_DRAFTER=mtp python3 tools/q4m_cuda/q4m_mtpk_bench.py --model /model --dv-order $DVO --tag $TAG --prompts ${PROMPTS:-strata128,l16k,l48k} --mode ${MODES:-sampled,greedy} --cfg ${CFG:-k1:1,k2:2,k3:3,k4:4,k5:5,k6:6,k7:7} --reps ${REPS:-3} --max-seq ${MAXSEQ:-90112} --out $O/${TAG}_mtpk${PTAG:-}.json ;;
    e2e_smoke) DGXI_SPEC_DRAFTER=mtp python3 $D/pld2_gates.py --model /model --mode e2e --n 200 --n-tok 12 --e2e-only 0 --dv-order $DVO --out $O/${TAG}_e2e_smoke.json ;;
    speed)   DGXI_SPEC_DRAFTER=mtp python3 $D/pld2_gates.py --model /model --mode speed --seeds ${SEEDS:-10} --minlen ${MINLEN:-8} ${SPROMPTS:+--prompts $SPROMPTS} --dv-order $DVO --out $O/${TAG}_speed${SOFFTAG:-}.json ;;
    pcab)    DGXI_SPEC_DRAFTER=mtp python3 $D/pld2_gates.py --model /model --mode pcab --seeds ${SEEDS:-10} --minlen ${MINLEN:-8} ${SPROMPTS:+--prompts $SPROMPTS} --dv-order $DVO --out $O/${TAG}_pcab${SOFFTAG:-}.json ;;
    entropy) DGXI_SPEC_DRAFTER=mtp python3 $D/pld2_gates.py --model /model --mode entropy --dv-order $DVO --out $O/${TAG}_entropy.json ;;
    sampcheck) DGXI_SPEC_DRAFTER=mtp python3 $D/pld2_gates.py --model /model --mode sampcheck --dv-order $DVO --out $O/${TAG}_sampcheck.json ;;
    mtpk80)  DGXI_SPEC_DRAFTER=mtp python3 tools/q4m_cuda/q4m_mtpk_bench.py --model /model --dv-order $DVO --tag $TAG --prompts l80k --mode sampled --cfg k1:1,k2:2,k3:3,k4:4,k5:5,k6:6,k7:7 --reps 2 --max-seq 90112 --out $O/${TAG}_mtpk80.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
