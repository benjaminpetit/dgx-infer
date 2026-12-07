#!/usr/bin/env bash
# K1 (exact kernel fixes) GPU window body, run through tools/q4m_cuda/run_gpu_prof2.sh (flock, 60 GiB floor, watchdog, drafter mount, DGXI_SPEC_DRAFTER=dflash).
#   BUILD=build/k1 tools/q4m_cuda/run_gpu_prof2.sh k1 tools/q4m_cuda/k1_w.sh TAG STEP...
#   STEP: nsys   strata128 DFlash cycle, k = 3 and 7, graph PDL (prof/nsys/k1_TAG_pdl.N) and k = 3 no-PDL graph (k1_TAG_nopdl.1): per-kernel us via prof2_nsys_df.py
#         g12    Q5 G1/G2 rows (bitwise vs T = 1)   g3m / g3d  Q5 G3 spec == non-spec with MTP / DFlash   exact  the S2 exact set (DFlash)
#         conc   4-slot concurrent greedy (q4m_conc_engine.py greedy), MTP and DFlash
#         speed  tok/s strata128 / strata8k, DFlash k = 3 (s2_gates.py speed) and MTP (q4m_spec_bench.py)
. /src/tools/q4m_cuda/prof_env.sh
cd /src
TAG=$1; shift
D=tools/q4m_cuda
O=prof/k1
mkdir -p $O prof/nsys prof/json prof/logs
DVO=/src/server/draft_order_q4m.bin
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    nsys)  N="$NSYS profile $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat"
           $N -o prof/nsys/k1_${TAG}_pdl python3 $D/q4m_prof_df.py --prompts strata128 --k 3,7 --graph 1 --pdl 1 --cycles 14 --out $O/${TAG}_pdl.json
           $N -o prof/nsys/k1_${TAG}_nopdl python3 $D/q4m_prof_df.py --prompts strata128 --k 3 --graph 1 --pdl 0 --cycles 14 --out $O/${TAG}_nopdl.json ;;
    g12)   python3 $D/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g12.json --mode rows --max-seq 8192 ;;
    g3m)   DGXI_SPEC_DRAFTER=mtp python3 $D/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3_mtp.json --mode greedy --max-seq 8192 ;;
    g3d)   python3 $D/q4m_spec_gates.py --model /model --golden /goldens/q4m/cutlass_a --out $O/${TAG}_g3_dfl.json --mode greedy --max-seq 8192 ;;
    exact) python3 tools/q4m_dflash/s2_gates.py exact --prompts ${PROMPTS:-chat1,code2,strata128,strata8k,p0,p1,p2,p3,p4} --k ${KS:-1,2,3,4,5,7} --dv ${DVS:-32768,0} --n 160 --dv-order $DVO --out $O/${TAG}_exact.json ;;
    s3seed)  DGXI_DF_SAMPLED=1 python3 tools/q4m_dflash/s3_gates.py seed --dv-order $DVO --out $O/${TAG}_s3seed.json ;;
    s3greedy) DGXI_DF_SAMPLED=1 python3 tools/q4m_dflash/s3_gates.py greedy --df 1 --dv-order $DVO --prompts ${PROMPTS:-chat1,code2,strata128,strata8k} --k ${KS:-1,3,5,7} --greedy-out $O/${TAG}_s3greedy.json ;;
    s3synth) DGXI_DF_SAMPLED=1 python3 tools/q4m_dflash/s3_gates.py synth --out $O/${TAG}_s3synth.json --n-synth ${NS:-20000} ;;
    s4ref)   export DGXI_DFLASH_DIR=/ckpt; python3 tools/q4m_dflash/s4_gates.py ref --json $O/s4_ref.json --n ${NREF:-200} --convs ${CONVS:-10} ;;
    s4serve) export DGXI_DFLASH_DIR=/ckpt; DGXI_SPEC_DRAFTER=dflash DGXI_DF_RING_HASH=1 python3 tools/q4m_dflash/s4_gates.py serve --ref $O/s4_ref.json --json $O/${TAG}_s4serve.json
             DGXI_SPEC_DRAFTER=dflash DGXI_DF_RING_HASH=1 DGXI_DF_BAD_RING=1 python3 tools/q4m_dflash/s4_gates.py serve --ref $O/s4_ref.json --json $O/${TAG}_s4serve_bad.json ;;
    conc)  export DGXI_DV_ORDER=$DVO
           DGXI_SPEC_DRAFTER=mtp python3 $D/q4m_conc_engine.py greedy --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc_mtp.json
           python3 $D/q4m_conc_engine.py greedy --model /model --prompts strata128,bench128,chat1,code2 --json $O/${TAG}_conc_dfl.json ;;
    speed) python3 tools/q4m_dflash/s2_gates.py speed --prompts strata128,strata8k --k 3,7 --dv 65536 --n 256 --reps 3 --dv-order $DVO --out $O/${TAG}_speed_dfl.json
           DGXI_SPEC_DRAFTER=mtp python3 $D/q4m_spec_bench.py --model /model --prompts strata128,strata8k --k 1,2,3,0 --dv 65536 --reps 3 --out $O/${TAG}_speed_mtp.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
