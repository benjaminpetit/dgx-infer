cmake_minimum_required(VERSION 3.28)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 121a)
endif()
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

project(dgx_infer LANGUAGES CXX CUDA)

option(DGXI_PYTHON "Build the _dgxi_q4m nanobind module" OFF)
# H1/E1: the Python module must share the process's CUDA runtime (a static cudart inside _dgxi_q4m.so is a second runtime
# instance next to PyTorch's / vLLM's); the standalone executables keep the static one unless asked.
option(DGXI_CUDART_SHARED "Link the shared CUDA runtime (default ON with DGXI_PYTHON)" ${DGXI_PYTHON})
if(DGXI_PYTHON AND NOT DGXI_CUDART_SHARED)
  # review 4 (H20): the option above only sets the initial cache value; a build directory configured with DGXI_PYTHON=OFF earlier would keep the static runtime
  message(STATUS "DGXI_PYTHON=ON: forcing DGXI_CUDART_SHARED=ON (a static cudart inside _dgxi_q4m.so is a second runtime instance)")
  set(DGXI_CUDART_SHARED ON CACHE BOOL "Link the shared CUDA runtime (default ON with DGXI_PYTHON)" FORCE)
endif()

enable_testing()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# No fast-math and no ftz anywhere (do not add --use_fast_math / -ftz=true / -prec-*=false).

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
if(DGXI_CUDART_SHARED)
  set(DGXI_CUDART CUDA::cudart)
else()
  set(DGXI_CUDART CUDA::cudart_static)
endif()

add_library(dgxi_loader STATIC
  csrc/loader/safetensors.cpp
  csrc/loader/uploader.cpp
  csrc/loader/devmem.cpp
  csrc/loader/quant_config.cpp)
target_include_directories(dgxi_loader PUBLIC csrc)
target_include_directories(dgxi_loader SYSTEM PUBLIC third_party)
target_compile_options(dgxi_loader PUBLIC
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:-G>)
target_link_libraries(dgxi_loader PUBLIC ${DGXI_CUDART})

add_executable(bwbench csrc/apps/bwbench.cu)
target_link_libraries(bwbench PRIVATE ${DGXI_CUDART})

add_executable(floorbench csrc/apps/floorbench.cu)
target_link_libraries(floorbench PRIVATE ${DGXI_CUDART})

add_executable(mmabench csrc/apps/mmabench.cu)
target_include_directories(mmabench PRIVATE csrc)
target_link_libraries(mmabench PRIVATE ${DGXI_CUDART})

# qwen4_moe (local-inference-lab/Qwen4-35B-A3B-NVFP4) engine, docs/qwen4_plan.md: the only model of this repository. The option is kept (ON by
# default; -DDGXI_Q4M=ON, as every build script passes it, is still accepted). Targets: q4m_load_check, _dgxi_q4m (with -DDGXI_PYTHON=ON),
# ngram_sidecar_q4m, ngram_tests_q4m.
option(DGXI_Q4M "Build the qwen4_moe engine (csrc/engine_q4m, module _dgxi_q4m)" ON)
if(DGXI_Q4M)
  add_library(dgxi_engine_q4m STATIC
    csrc/engine_q4m/config.cpp
    csrc/engine_q4m/weights.cpp
    csrc/engine_q4m/checksum.cu
    csrc/engine_q4m/skeleton.cu
    csrc/engine_q4m/ops_dense.cu
    csrc/engine_q4m/ops_seq.cu
    csrc/engine_q4m/ops_moe.cu
    csrc/engine_q4m/ops_ple.cu
    csrc/engine_q4m/engine.cpp
    csrc/engine_q4m/fast_gemv.cu
    csrc/engine_q4m/fast_hc.cu
    csrc/engine_q4m/fast_gdn.cu
    csrc/engine_q4m/fast_attn.cu
    csrc/engine_q4m/fast_attn_onepass.cu
    csrc/engine_q4m/fast_moe.cu
    csrc/engine_q4m/fast_misc.cu
    csrc/engine_q4m/decode_fast.cpp
    # Q4 fast chunked prefill
    csrc/engine_q4m/pf_q4m_gemm.cu
    csrc/engine_q4m/pf_q4m_moe.cu
    csrc/engine_q4m/pf_q4m_gdn.cu
    csrc/engine_q4m/pf_q4m_select.cu
    csrc/engine_q4m/pf_q4m_attn.cu
    csrc/engine_q4m/pf_q4m_misc.cu
    csrc/engine_q4m/pf_q4m_driver.cpp)
  # Q5 MTP speculative decoding (separate block so it merges cleanly with the other phases)
  target_sources(dgxi_engine_q4m PRIVATE
    csrc/engine_q4m/spec_gemv.cu
    csrc/engine_q4m/spec_hc.cu
    csrc/engine_q4m/spec_gdn.cu
    csrc/engine_q4m/spec_moe.cu
    csrc/engine_q4m/tc_rows.cu
    csrc/engine_q4m/spec_misc.cu
    csrc/engine_q4m/spec_sample.cu
    csrc/engine_q4m/spec.cpp
    csrc/engine_q4m/screen_head_q4m.cpp  # SH2
    csrc/engine_q4m/session.cpp)
  # ---- LX (1M context) begin
  target_sources(dgxi_engine_q4m PRIVATE csrc/engine_q4m/lx_check.cu)
  # ---- LX end
  # Q8 fast drafter (MTP) prefill (separate block so it merges cleanly with the other phases)
  target_sources(dgxi_engine_q4m PRIVATE
    csrc/engine_q4m/pf_q4m_mtp.cu
    csrc/engine_q4m/pf_q4m_mtp.cpp)
  # S2 DFlash2 block drafter (separate block so it merges cleanly with the other work)
  target_sources(dgxi_engine_q4m PRIVATE csrc/engine_q4m/dflash_q4m.cu csrc/engine_q4m/dflash_q4m.cpp)
  # S3 sampled DFlash2 drafting (separate block)
  target_sources(dgxi_engine_q4m PRIVATE csrc/engine_q4m/dflash_sample.cu)
  # Q8 multi-entry prefix cache (separate block so it merges cleanly with the other work)
  target_sources(dgxi_engine_q4m PRIVATE csrc/engine_q4m/state_snap_q4m.cpp)
  # Q9 concurrency: per-sequence slots, batched verify, round scheduler (separate block so it merges cleanly with the other work)
  target_sources(dgxi_engine_q4m PRIVATE
    csrc/engine_q4m/slots.cpp
    csrc/engine_q4m/spec_batch.cpp
    csrc/engine_q4m/session_conc.cpp)
  # Q8c PLE n-gram table offload to an NVMe sidecar (separate block so it merges cleanly): the sidecar library is csrc/engine_q4m/ngram_q4m (a copy of
  # PLE n-gram sidecar code for the Qwen4 table; namespace dgxi::ngram_q4m)
  add_subdirectory(csrc/engine_q4m/ngram_q4m)
  add_test(NAME ngram_tests_q4m COMMAND ngram_tests_q4m)  # review 4 (L13): CPU only; `ctest --test-dir <build>`
  target_sources(dgxi_engine_q4m PRIVATE csrc/engine_q4m/ple_q4m_stage.cpp csrc/engine_q4m/ple_q4m_kernels.cu)
  # phase V (image input): vision tower and the mRoPE / injection glue (docs/qwen4_vision_plan.md)
  target_sources(dgxi_engine_q4m PRIVATE csrc/engine_q4m/vis_q4m.cu csrc/engine_q4m/vis_q4m.cpp csrc/engine_q4m/vis_q4m_seq.cpp)
  target_link_libraries(dgxi_engine_q4m PUBLIC dgxi_ngram_q4m)
  target_link_libraries(dgxi_engine_q4m PUBLIC dgxi_loader Threads::Threads)
  add_executable(q4m_load_check csrc/apps/q4m_load_check.cpp)
  target_link_libraries(q4m_load_check PRIVATE dgxi_engine_q4m)
  if(DGXI_PYTHON)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(nanobind CONFIG REQUIRED)
    nanobind_add_module(_dgxi_q4m NB_STATIC csrc/engine_q4m/bindings.cpp)
    target_link_libraries(_dgxi_q4m PRIVATE dgxi_engine_q4m)
  endif()
endif()
