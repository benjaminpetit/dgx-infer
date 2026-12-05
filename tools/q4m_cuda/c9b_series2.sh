#!/usr/bin/env bash
# Q9b window 2 (via c9b_outer.sh): Nsight Systems trace of a 4-sequence batched cycle (where do the 53 ms go) on the current build.
cd "$(dirname "$0")/../.."
export WAIT_AVAIL_MIN=${WAIT_AVAIL_MIN:-20}
export BUILD=build/s2
export DOCKER_OPTS="--cap-add SYS_ADMIN -v /opt/nvidia/nsight-systems:/opt/nvidia/nsight-systems:ro -v /opt/nvidia/nsight-compute:/opt/nvidia/nsight-compute:ro"
O=build/q4m/c9b
mkdir -p $O
NSEQ=4 tools/q4m_cuda/run_gpu_conc.sh c9b_nsys tools/q4m_cuda/c9b_nsys.sh > $O/nsys.log 2>&1
tail -90 $O/nsys.log
