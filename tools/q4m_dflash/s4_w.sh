#!/usr/bin/env bash
# S4 engine-level GPU window body (through tools/q4m_cuda/run_gpu_conc.sh: lock, 60 GiB floor, watchdog). cwd /src, model /model, drafter /ckpt, goldens /goldens.
#   DOCKER_OPTS="-v $HOME/models/qwen4-dflash2:/ckpt:ro -v $HOME/src/dgx-infer-q4m/goldens:/goldens:ro" BUILD=build/v7 \
#     tools/q4m_cuda/run_gpu_conc.sh s4 tools/q4m_dflash/s4_w.sh TAG STEP...
# STEP: ref | ref4 | serve | serve_bad | ttft_dfl | ttft_mtp | cache_dfl | cache_mtp | conc | g3
cd /src
TAG=$1; shift
D=tools/q4m_dflash
O=build/q4m/s4
mkdir -p $O
DVO=/src/server/draft_order_q4m.bin
export DGXI_DFLASH_DIR=/ckpt
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    ref)       python3 $D/s4_gates.py ref --json $O/ref.json --n ${N:-200} --convs ${CONVS:-10} ;;
    ref4)      python3 $D/s4_gates.py ref4 --ref $O/ref.json --json $O/ref4.json ;;
    serve)     DGXI_SPEC_DRAFTER=dflash DGXI_DF_RING_HASH=1 python3 $D/s4_gates.py serve --ref $O/ref.json --json $O/${TAG}_serve.json ;;
    serve_bad) DGXI_SPEC_DRAFTER=dflash DGXI_DF_RING_HASH=1 DGXI_DF_BAD_RING=1 python3 $D/s4_gates.py serve --ref $O/ref.json --json $O/${TAG}_serve_bad.json ;;
    sampled)   DGXI_SPEC_DRAFTER=dflash DGXI_DF_SAMPLED=1 python3 $D/s4_gates.py sampled --ref $O/ref.json --json $O/${TAG}_sampled.json --n 160 ;;
    ttft_dfl)  DGXI_SPEC_DRAFTER=dflash python3 $D/s4_gates.py ttft --json $O/${TAG}_ttft_dfl.json --sizes ${SIZES:-1500,4000,16000,32000} ;;
    ttft_mtp)  DGXI_SPEC_DRAFTER=mtp python3 $D/s4_gates.py ttft --json $O/${TAG}_ttft_mtp.json --sizes ${SIZES:-1500,4000,16000,32000} ;;
    cache_dfl) DGXI_SPEC_DRAFTER=dflash python3 tools/q4m_cuda/q4m_cache_check.py --out $O/${TAG}_cache_dfl.json --sections ${SECTIONS:-A,B,C,D,E,F} --lens ${LENS:-8192,32768,65536,130000} ;;
    cache_mtp) DGXI_SPEC_DRAFTER=mtp python3 tools/q4m_cuda/q4m_cache_check.py --out $O/${TAG}_cache_mtp.json --sections ${SECTIONS:-A,B,C,D,F} --lens ${LENS:-8192,32768,65536,130000} ;;
    conc)      DGXI_SPEC_DRAFTER=dflash DGXI_DV_ORDER=$DVO python3 tools/q4m_cuda/q4m_conc_engine.py greedy --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc.json ;;
    g3)        DGXI_SPEC_DRAFTER=dflash python3 tools/q4m_cuda/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3.json --mode greedy --max-seq 8192 ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
