#!/usr/bin/env bash
# Nsight Compute window (inside run_gpu_prof.sh). The GB10 has no dram__ counters (dram__bytes_read.sum is n/a); DRAM traffic is taken from the L2 side:
# lts__d_sectors_fill_sysmem (L2 fills from memory, 32 B per sector) and lts__t_sectors_aperture_sysmem_op_write (writes). Caches are flushed before every
# kernel (--cache-control all), so the fills are the cold, unique bytes of the kernel. Clocks are left unlocked (--clock-control none).
. /src/tools/q4m_cuda/prof_env.sh
D=/src/tools/q4m_cuda/q4m_prof_driver.py
cd /src
mkdir -p prof/ncu prof/json prof/logs
M="lts__d_sectors_fill_sysmem.sum,lts__t_sectors_aperture_sysmem_op_write.sum,lts__t_sectors_aperture_sysmem_op_read.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_write.sum,lts__t_sector_hit_rate.pct,lts__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum"
NCU_ARGS="--profile-from-start off --clock-control none --cache-control all --section SpeedOfLight --section Occupancy --section WarpStateStats --section LaunchStats --metrics $M --force-overwrite"
STEPS=${1:-decode128 spec128k3 spec128k1 union spec8kk3 spec8kk1 decode8k}
for S in $STEPS; do
  echo "=== $S $(date -Is)"
  case $S in
    decode128) $NCU $NCU_ARGS -o prof/ncu/decode128 python3 $D decode --ctx 128 --pdl 0 --graph 0 --steps 1 --out prof/json/ncu_decode128.json ;;
    decode8k)  $NCU $NCU_ARGS -o prof/ncu/decode8k python3 $D decode --ctx 8192 --pdl 0 --graph 0 --steps 1 --out prof/json/ncu_decode8k.json ;;
    spec128k3) $NCU $NCU_ARGS -o prof/ncu/spec128_K3 python3 $D spec --prompts strata128 --k 3 --graph 0 --cycles 1 --warm 2 --out prof/json/ncu_spec128_K3.json ;;
    spec128k1) $NCU $NCU_ARGS -o prof/ncu/spec128_K1 python3 $D spec --prompts strata128 --k 1 --graph 0 --cycles 1 --warm 2 --out prof/json/ncu_spec128_K1.json ;;
    spec8kk3)  $NCU $NCU_ARGS -o prof/ncu/spec8k_K3 python3 $D spec --prompts strata8k --k 3 --graph 0 --cycles 1 --warm 2 --out prof/json/ncu_spec8k_K3.json ;;
    spec8kk1)  $NCU $NCU_ARGS -o prof/ncu/spec8k_K1 python3 $D spec --prompts strata8k --k 1 --graph 0 --cycles 1 --warm 2 --out prof/json/ncu_spec8k_K1.json ;;
    union)     $NCU $NCU_ARGS -k regex:rmoe_ -o prof/ncu/union python3 $D union --rows 2,4,8 --out prof/json/ncu_union.json ;;
  esac
  echo "=== $S done rc=$? $(date -Is)"
  ls -la prof/ncu | tail -3
done

# ---- appended while running: the full-cycle runs above cost 3.3 s per kernel, so they were replaced by sampled launch windows (docs/qwen4_profile.md) ----
D2=/src/tools/q4m_cuda/q4m_prof_driver2.py
M2="$M,smsp__warps_active.avg.pct_of_peak_sustained_active"
NCU2="--profile-from-start off --clock-control none --cache-control all --section Occupancy --section WarpStateStats --section LaunchStats --metrics $M2 --force-overwrite"
run() { n=$1; shift; echo "=== $n $(date -Is)"; $NCU $NCU2 "$@"; echo "=== $n done rc=$? $(date -Is)"; }
SP="python3 $D2 spec --graph 0 --cycles 1 --warm 2"
run s128k3_w1 --launch-skip 0 --launch-count 90 -o prof/ncu/spec128_K3_w1 $SP --prompts strata128 --k 3 --out prof/json/ncu_s128k3_w1.json
run s128k3_w3 --launch-skip 690 --launch-count 110 -o prof/ncu/spec128_K3_w3 $SP --prompts strata128 --k 3 --out prof/json/ncu_s128k3_w3.json
run unionA -k "regex:rmoe_(gate_up|down)" -o prof/ncu/unionA python3 $D2 union --rows 2,4,8 --variants A --out prof/json/ncu_unionA.json
run s8k3_w1 --launch-skip 0 --launch-count 90 -o prof/ncu/spec8k_K3_w1 $SP --prompts strata8k --k 3 --out prof/json/ncu_s8k3_w1.json
run s128k1_w1 --launch-skip 0 --launch-count 70 -o prof/ncu/spec128_K1_w1 $SP --prompts strata128 --k 1 --out prof/json/ncu_s128k1_w1.json
run s128k1_w3 --launch-skip 600 --launch-count 100 -o prof/ncu/spec128_K1_w3 $SP --prompts strata128 --k 1 --out prof/json/ncu_s128k1_w3.json
run dec128_w1 --launch-skip 0 --launch-count 60 -o prof/ncu/dec128_w1 python3 $D2 decode --ctx 128 --pdl 0 --graph 0 --steps 1 --out prof/json/ncu_dec128_w1.json
run dec128_w3 --launch-skip 440 --launch-count 38 -o prof/ncu/dec128_w3 python3 $D2 decode --ctx 128 --pdl 0 --graph 0 --steps 1 --out prof/json/ncu_dec128_w3.json
run dec8k_w1 --launch-skip 0 --launch-count 60 -o prof/ncu/dec8k_w1 python3 $D2 decode --ctx 8192 --pdl 0 --graph 0 --steps 1 --out prof/json/ncu_dec8k_w1.json
run unionC -k "regex:rmoe_(gate_up|down)" -o prof/ncu/unionC python3 $D2 union --rows 4 --variants C --out prof/json/ncu_unionC.json
run s128k3_w2 --launch-skip 330 --launch-count 60 -o prof/ncu/spec128_K3_w2 $SP --prompts strata128 --k 3 --out prof/json/ncu_s128k3_w2.json
echo "=== ncu2 all done $(date -Is)"
