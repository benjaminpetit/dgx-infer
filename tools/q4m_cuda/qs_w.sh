#!/usr/bin/env bash
# QS engine-level GPU window body (through tools/q4m_cuda/run_gpu_conc.sh). cwd /src, model /model (MODEL=$HOME/models/qwen4-35b-a3b-nvfp4-lil-mtp1207), drafter /ckpt, goldens /goldens.
#   MODEL=... DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/main MAXMIN=44 \
#     tools/q4m_cuda/run_gpu_conc.sh qs tools/q4m_cuda/qs_w.sh TAG STEP...
# STEP: bench (paired off/on speed, MTP engine) | needles (q4m_lx_run identity + needles at NLENS) | kern (synthetic bitwise select / attention gate) | g3 | g3df (Q5 G3 MTP / DFlash with DGXI_QSA_ONEPASS=1) | pexact | a2exact | s2exact | serve | conc
cd /src
TAG=$1; shift
D=tools/q4m_dflash
O=build/q4m/qs
mkdir -p $O build/q4m/s4
DVO=/src/server/draft_order_q4m.bin
export DGXI_DFLASH_DIR=/ckpt
export DGXI_QSA_ONEPASS=${ONEPASS:-1}
# full compose env (merged build with DQ)
export DGXI_PLD=1 DGXI_PLD_MTP=1 DGXI_DF_SAMPLED=0 DGXI_MTP_EXP_FP4=1 DGXI_MTP_DENSE_FP8=1 DGXI_MTP_HEAD_FP8=1
for S in "$@"; do
  echo "=== $TAG $S onepass=$DGXI_QSA_ONEPASS $(date -Is)"
  case $S in
    kern)    python3 tools/q4m_cuda/qs_gate.py ${LENS:+--lens $LENS} --json $O/${TAG}_kern.json ;;
    g3)      DGXI_SPEC_DRAFTER=mtp DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
    g3df)    DGXI_PLD=1 DGXI_PLD_MTP=1 DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3df.json --mode greedy --max-seq 8192 ;;
    pexact)  DGXI_PLD_MTP=1 python3 $D/pld1_gates.py exact --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4,agent,copy_textwrap,copy_heapq,copy_toolparse,copy_pldlive,copy_textwrap_think,copy_sched} --n ${N:-300} --dv 65536,0 --dv-order $DVO --out $O/${TAG}_pexact.json ;;
    a2exact) DGXI_PLD=1 DGXI_PLD_MTP=1 python3 $D/a2_gates.py exact --prompts ${PROMPTS:-strata128,bench128,chat1,code2,strata8k,l8k,p0,p1,p2,p3,p4,agent} --dv 65536,0 --dv-order $DVO --out $O/${TAG}_a2exact.json ;;
    s2exact) DGXI_PLD=1 DGXI_PLD_MTP=1 python3 $D/s2_gates.py exact --prompts ${PROMPTS:-chat1,code2,strata128,strata8k,p0,p1,p2,p3,p4} --k ${KS:-0,1,2,3,4,5,7} --dv ${DVS:-32768,0} --n 160 --dv-order $DVO --out $O/${TAG}_s2exact.json ;;
    serve)   DGXI_PLD=1 DGXI_PLD_MTP=1 DGXI_SPEC_DRAFTER=dflash DGXI_DF_RING_HASH=1 python3 $D/s4_gates.py serve --ref build/q4m/s4/ref.json --json $O/${TAG}_serve.json ;;
    conc)    DGXI_PLD=1 DGXI_PLD_MTP=1 DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc.json ;;
    bench)   DGXI_SPEC_DRAFTER=mtp python3 tools/q4m_cuda/qs_bench.py --model /model --dv 65536 --dv-order $DVO --tag $TAG --prompts ${BPROMPTS:-l4k,l32k,l45k,l80k,l100k} --mode ${MODES:-greedy,sampled} --cfg off:0:off,on:0:on --reps ${REPS:-3} --max-seq ${MAXSEQ:-110000} --out $O/${TAG}_bench${PTAG:-}.json ;;
    bench256) DGXI_SPEC_DRAFTER=mtp python3 tools/q4m_cuda/qs_bench.py --model /model --dv 65536 --dv-order $DVO --tag $TAG --prompts l256k --mode greedy --cfg off:0:off,on:0:on --reps 2 --max-seq 270000 --out $O/${TAG}_bench256.json ;;
    needles128) python3 tools/q4m_cuda/q4m_lx_run.py --model /model --needles /src/goldens/long --max-seq 140000 --lens 128k --do identity,needles --chunks 1024 --out $O/${TAG}_needles128.json ;;
    needles256) python3 tools/q4m_cuda/q4m_lx_run.py --model /model --needles /src/goldens/long --max-seq 270000 --lens 256k --do identity,needles --chunks 1024 --out $O/${TAG}_needles256.json ;;
    needles) python3 tools/q4m_cuda/q4m_lx_run.py --model /model --needles /src/goldens/long --max-seq ${MAXSEQ:-270000} --lens ${NLENS:-128k} --do ${NDO:-identity,needles} --chunks 1024 --out $O/${TAG}_needles${PTAG:-}.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
