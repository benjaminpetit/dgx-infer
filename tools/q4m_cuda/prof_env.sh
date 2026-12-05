# sourced by the profiling step scripts inside the container
export NSYS=/opt/nvidia/nsight-systems/2025.3.2/target-linux-sbsa-armv8/nsys
export NCU=/opt/nvidia/nsight-compute/2025.3.1/ncu
export NSYS_ARGS="--trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --force-overwrite=true"
