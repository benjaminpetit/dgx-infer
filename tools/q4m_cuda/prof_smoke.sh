#!/usr/bin/env bash
# smoke test of nsys / ncu inside the container (tiny torch workload; no model load)
. /src/tools/q4m_cuda/prof_env.sh
set -x
id; $NSYS --version; $NCU --version
mkdir -p /src/prof/smoke
cat > /tmp/t.py <<'PY'
import torch
a = torch.randn(4096, 4096, device="cuda")
for _ in range(3): a @ a
torch.cuda.synchronize()
torch.cuda.profiler.start()
for _ in range(4): b = a @ a
c = (b * 2).sum()
torch.cuda.synchronize()
torch.cuda.profiler.stop()
print("ok", float(c))
PY
$NSYS profile -o /src/prof/smoke/t $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=stop python3 /tmp/t.py; echo nsys rc=$?
$NSYS stats --report cuda_gpu_kern_sum /src/prof/smoke/t.nsys-rep | head -20
$NCU --profile-from-start off --clock-control none -c 3 --section SpeedOfLight --section Occupancy --section WarpStateStats --metrics dram__bytes_read.sum,lts__t_sector_hit_rate.pct -o /src/prof/smoke/t python3 /tmp/t.py; echo ncu rc=$?
$NCU --import /src/prof/smoke/t.ncu-rep --page raw --csv --metrics dram__bytes_read.sum,gpu__time_duration.sum | head
