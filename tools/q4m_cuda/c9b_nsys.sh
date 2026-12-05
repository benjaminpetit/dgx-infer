#!/usr/bin/env bash
# Q9b: Nsight Systems trace of batched cycles (inside the container of run_gpu_conc.sh with
#   DOCKER_OPTS="--cap-add SYS_ADMIN -v /opt/nvidia/nsight-systems:/opt/nvidia/nsight-systems:ro")
. /src/tools/q4m_cuda/prof_env.sh
cd /src
O=build/q4m/c9b/prof
mkdir -p $O
for N in ${NSEQ:-4 1}; do
  $NSYS profile -o $O/batch$N $NSYS_ARGS --capture-range=cudaProfilerApi --capture-range-end=repeat \
    python3 tools/q4m_cuda/c9b_prof.py --nseq $N --out $O/batch$N.json
  python3 tools/q4m_cuda/prof_nsys_report.py $O/batch$N.nsys-rep --top 45 --json $O/batch${N}_report.json > $O/batch${N}_report.txt 2>&1
  tail -80 $O/batch${N}_report.txt
done
