#!/usr/bin/env bash
# Nsight Compute window for the DFlash2 cycle (inside run_gpu_prof.sh). Sampled launch windows of the EAGER cycle (3.3 s per kernel).
. /src/tools/q4m_cuda/prof_env.sh
D=/src/tools/q4m_cuda/q4m_prof_df.py
cd /src; mkdir -p prof/ncu prof/json prof/logs
M="lts__d_sectors_fill_sysmem.sum,lts__t_sectors_aperture_sysmem_op_write.sum,lts__t_sectors_aperture_sysmem_op_read.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_write.sum,lts__t_sector_hit_rate.pct,lts__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum"
NCU2="--profile-from-start off --clock-control none --cache-control all --section Occupancy --section WarpStateStats --section LaunchStats --metrics $M --force-overwrite"
SP="python3 $D --graph 0 --pdl 1 --cycles 1 --warm 2 --max-seq 9728 --arena-mib 3072"
( while sleep 2; do echo "$(date +%T) $(awk "/MemAvailable/ {print int(\$2/1048576)}" /proc/meminfo)" >> /src/prof/logs/mem.log; done ) &
run() { n=$1; shift; echo "=== $n $(date -Is)"; $NCU $NCU2 "$@"; echo "=== $n done rc=$? $(date -Is)"; }
STEPS=${1:-bw a3 b3 moe3 q8k q32k}
for S in $STEPS; do
  case $S in
    bw)   echo "=== bw"; /src/build/v7/bwbench --json /src/prof/json/bw.json --gib 8 --runs 20 > prof/logs/bw.log 2>&1; tail -25 prof/logs/bw.log ;;
    a3)   run a3   --launch-skip 0   --launch-count 75  -o prof/ncu/df_K3_a $SP --prompts strata128 --k 3 --out prof/json/ncu_df_K3_a.json ;;
    b3)   run b3   --launch-skip 570 --launch-count 141 -o prof/ncu/df_K3_b $SP --prompts strata128 --k 3 --out prof/json/ncu_df_K3_b.json ;;
    moe3) run moe3 -k "regex:rmoe_(gate_up|down)" --launch-skip 0 --launch-count 80 -o prof/ncu/df_K3_moe $SP --prompts strata128 --k 3 --out prof/json/ncu_df_K3_moe.json ;;
    q8k)  run q8k  --launch-skip 44  --launch-count 26  -o prof/ncu/df_K3_q8k $SP --prompts strata8k --k 3 --out prof/json/ncu_df_K3_q8k.json ;;
    q32k) run q32k --launch-skip 44  --launch-count 26  -o prof/ncu/df_K3_q32k $SP --prompts long32k --max-seq 34816 --k 3 --out prof/json/ncu_df_K3_q32k.json ;;
    a7)   run a7   --launch-skip 0   --launch-count 75  -o prof/ncu/df_K7_a $SP --prompts strata128 --k 7 --out prof/json/ncu_df_K7_a.json ;;
    b7)   run b7   --launch-skip 614 --launch-count 141 -o prof/ncu/df_K7_b $SP --prompts strata128 --k 7 --out prof/json/ncu_df_K7_b.json ;;
    moe7) run moe7 -k "regex:rmoe_(gate_up|down)" --launch-skip 0 --launch-count 80 -o prof/ncu/df_K7_moe $SP --prompts strata128 --k 7 --out prof/json/ncu_df_K7_moe.json ;;
    q32k7) run q32k7 --launch-skip 52 --launch-count 30 -o prof/ncu/df_K7_q32k $SP --prompts long32k --max-seq 34816 --k 7 --out prof/json/ncu_df_K7_q32k.json ;;
  esac
done
ls -la prof/ncu
