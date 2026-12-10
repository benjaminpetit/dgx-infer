#!/usr/bin/env bash
# PF: ncu of the first kernels of a 4096-row prefill chunk (engine level, bf16 KV), inside pf_run.sh-style window (needs --cap-add SYS_ADMIN, /opt/nvidia mounts).
. /src/tools/q4m_cuda/prof_env.sh
cd /src; mkdir -p build/q4m/pf
M="lts__d_sectors_fill_sysmem.sum,lts__t_sectors_aperture_sysmem_op_write.sum,lts__t_sector_hit_rate.pct,lts__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum,sm__inst_executed_pipe_tensor.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed"
$NCU --clock-control none --cache-control none --section SpeedOfLight --section Occupancy --section WarpStateStats --section LaunchStats --metrics $M --force-overwrite \
  --launch-skip ${SKIP:-0} --launch-count ${COUNT:-70} -o build/q4m/pf/ncu_${1:-a} \
  python3 tools/q4m_cuda/q4m_pf_bench.py --model /model --lens 4096 --reps 1 --long goldens/long --chunk 4096 --max-seq 8192 --no-mtp --json build/q4m/pf/ncu_bench.json
chown -R ${OWNER:-0} build/q4m/pf 2>/dev/null
