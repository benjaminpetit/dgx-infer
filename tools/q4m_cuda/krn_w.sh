#!/usr/bin/env bash
# One GPU window of the multi-row verify kernel work (docs/qwen4_results.md "Q9"): runs inside run_gpu_prof.sh (root + SYS_ADMIN, Nsight mounted), cwd /src.
# usage: BUILD=build/q4m_base tools/q4m_cuda/run_gpu_prof.sh krn_base tools/q4m_cuda/krn_w.sh TAG STEP...
#   STEP: stage (per-stage ms, eager)  nsys (spec cycles K = 1, 3, 7 at 128 ctx, graph + PDL)  ncu (sampled kernel windows, K = 3 and K = 7)  bench (MTP tok/s)
. /src/tools/q4m_cuda/prof_env.sh
cd /src
TAG=$1; shift
D=tools/q4m_cuda
O=prof
mkdir -p $O/nsys $O/json $O/logs $O/ncu
M="lts__d_sectors_fill_sysmem.sum,lts__t_sectors_aperture_sysmem_op_write.sum,lts__t_sectors_aperture_sysmem_op_read.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_write.sum,lts__t_sector_hit_rate.pct,lts__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum,smsp__warps_active.avg.pct_of_peak_sustained_active"
NCU2="--profile-from-start off --clock-control none --cache-control all --section Occupancy --section WarpStateStats --section LaunchStats --metrics $M --force-overwrite"
for S in "$@"; do
  echo "=== $TAG $S $(date -Is)"
  case $S in
    stage) python3 $D/q4m_spec_profile.py --model /model --T 2,4,8 --out $O/json/krn_${TAG}_stage.json ;;
    nsys)  $NSYS profile -o $O/nsys/krn_${TAG}_spec $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat \
             python3 $D/q4m_prof_driver.py spec --prompts strata128 --k 1,3,7 --graph 1 --cycles 12 --max-seq 4096 --out $O/json/krn_${TAG}_spec.json ;;
    ncu)   for K in 3 7; do
             $NCU $NCU2 -k "regex:rmoe_|rgemv_kernel|rhc_|rquant|rgnorm" --launch-skip 0 --launch-count 48 -o $O/ncu/krn_${TAG}_K$K \
               python3 $D/q4m_prof_driver.py spec --prompts strata128 --k $K --graph 0 --cycles 1 --warm 2 --max-seq 4096 --out $O/json/krn_ncu_${TAG}_K$K.json
           done ;;
    bench) python3 $D/q4m_spec_bench.py --model /model --prompts strata128,bench128,chat1,code2,strata8k,l8k --k 1,2,3,0 --dv 65536 --reps 3 --out $O/json/krn_${TAG}_bench.json ;;
  esac
  echo "=== $TAG $S done rc=$? $(date -Is)"
done
