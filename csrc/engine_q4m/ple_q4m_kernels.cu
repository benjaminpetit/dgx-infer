// PLE n-gram offload (docs/qwen4_results.md "PLE offload"): the kernels that read the table rows from a STAGED copy (128 B records + the row id
// each was staged for) instead of the resident table. The decode is the resident kernels' math, instruction for instruction
// (ops_ple.cu ple_lookup_kernel, fast_misc.cu ple_lookup_kernel: bf16(bf16(e4m3) * scale)); only the load of the byte changes, so the outputs are
// bitwise equal. Every entry's tag is compared with the id the kernel hashed / was given: a mismatch ORs 1 into *err and the host fails the request
// (never a silently wrong embedding). The resident kernels are untouched.
#include <stdexcept>
#include <string>

#include "engine_q4m/fast_common.cuh"
#include "engine_q4m/ple_q4m_stage.hpp"

namespace q4m {
namespace {

__device__ __forceinline__ int64_t pymod_(int64_t a, int64_t m) {
  int64_t r = a % m;
  return r < 0 ? r + m : r;
}

// out[n][128] = bf16( bf16(e4m3) * scale ); block of 128 threads per entry n; ids from the host (reference path and prefill)
__global__ void ple_lookup_staged_kernel(PleStageDev sd, const int64_t* gid, float scale, bf16* out) {
  const int n = blockIdx.x, d = threadIdx.x;
  if (d == 0 && sd.tag[n] != gid[n]) atomicOr(sd.err, 1);
  const float v = bf16r(e4m3_to_f32(sd.rec[(size_t)n * kPleRec + d]));
  out[(size_t)n * 128 + d] = __float2bfloat16_rn(__fmul_rn(v, scale));
}

// 16 heads x 128 threads: fast_misc.cu ple_lookup_kernel with the row bytes of the staged entry (head hd of this row) instead of the table.
// `sd` already points at the entries of this row (entry hd = head hd).
__global__ void __launch_bounds__(128) ple_lookup_dev_staged_kernel(const PleArgs a, const PleStageDev sd) {
  const int hd = blockIdx.x, d = threadIdx.x;
  pdl_wait();
  const int64_t t0 = a.ctl->tok, c0 = a.ctl->ple_ctx[0], c1 = a.ctl->ple_ctx[1];
  int64_t sh[3];
  sh[0] = t0;
  if (c1 == a.eos) {
    sh[1] = a.eos;
    sh[2] = a.eos;
  } else if (c0 == a.eos) {
    sh[1] = c1;
    sh[2] = a.eos;
  } else {
    sh[1] = c1;
    sh[2] = c0;
  }
  const int ng = hd < 8 ? 2 : 3;
  uint64_t mixed = (uint64_t)sh[0] * (uint64_t)a.mult[0];
  for (int j = 1; j < ng; ++j) mixed ^= (uint64_t)sh[j] * (uint64_t)a.mult[j];
  const int64_t gid = pymod_((int64_t)mixed, a.sizes[hd]) + a.offsets[hd];
  if (a.ids && d == 0) a.ids[hd] = gid;
  if (sd.ready) {  // late staging: wait until the host has filled the (host-mapped) rows of this cycle
    if (d == 0) {
      const unsigned long long t0 = clock64();
      uint32_t r = 0;
      // review 4 (H13): an earlier row of this cycle already timed out or was aborted: do not spin for another minute per row
      if ((*(volatile const int*)sd.err & (8 | 16)) != 0) r = 3;
      while (!r) {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(r) : "l"(sd.ready) : "memory");
        if (r) break;
        if ((unsigned long long)clock64() - t0 > 120000000000ULL) {  // about a minute: the host is dead; the fetch timeout of the host is shorter
          atomicOr(sd.err, 8);
          break;
        }
        __nanosleep(100);
      }
      if (r == 2) atomicOr(sd.err, 16);
    }
    __syncthreads();
    if (d == 0 && __ldcv(&sd.tag[hd]) != gid) atomicOr(sd.err, 1);
    const float v = bf16r(e4m3_to_f32(__ldcv(reinterpret_cast<const unsigned char*>(&sd.rec[(size_t)hd * kPleRec + d]))));
    a.rows[hd * 128 + d] = f2b_(__fmul_rn(v, a.scale));
    return;
  }
  if (d == 0 && sd.tag[hd] != gid) atomicOr(sd.err, 1);
  const float v = bf16r(e4m3_to_f32(sd.rec[(size_t)hd * kPleRec + d]));
  a.rows[hd * 128 + d] = f2b_(__fmul_rn(v, a.scale));
}

// Shadow mode: staged record bytes against the resident table (and / or the staged tag against the device-hashed id). One block of 128 threads
// per entry. cnt[0] += entries byte-compared, cnt[1] += byte mismatches, cnt[2] += id mismatches, cnt[3] += entries id-compared.
__global__ void ple_shadow_cmp_kernel(const uint8_t* table, const uint8_t* rec, const int64_t* tag, const int64_t* ids_dev, unsigned long long* cnt,
                                      int32_t* err, int64_t rows) {
  const int ent = blockIdx.x, i = threadIdx.x;
  const int64_t id = tag[ent];
  int bad = 0;
  if (table) bad = (id < 0 || (rows >= 0 && id >= rows)) ? 1 : (rec[(size_t)ent * kPleRec + i] != table[(size_t)id * 128 + i]);
  const int any = __syncthreads_or(bad);
  if (i == 0) {
    if (table) {
      atomicAdd(&cnt[0], 1ULL);
      if (any) {
        atomicAdd(&cnt[1], 1ULL);
        atomicOr(err, 2);
      }
    }
    if (ids_dev) {
      atomicAdd(&cnt[3], 1ULL);
      if (ids_dev[ent] != id) {
        atomicAdd(&cnt[2], 1ULL);
        atomicOr(err, 4);
      }
    }
  }
}
}  // namespace

void ple_lookup_staged(const PleStageDev& sd, const int64_t* gid, int n, float scale, bf16* out, cudaStream_t s) {
  if (n <= 0) return;
  ple_lookup_staged_kernel<<<n, 128, 0, s>>>(sd, gid, scale, out);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("ple_lookup_staged: ") + cudaGetErrorString(e));
}

void ple_lookup_dev_staged(const PleArgs& a, const PleStageDev& sd, cudaStream_t s) {
  launch_pdl(ple_lookup_dev_staged_kernel, dim3(16), dim3(128), 0, s, a, sd);
}

void ple_shadow_cmp(const uint8_t* table, const uint8_t* rec, const int64_t* tag, const int64_t* ids_dev, int n, unsigned long long* cnt, int32_t* err,
                    cudaStream_t s, int64_t rows) {
  if (n <= 0) return;
  ple_shadow_cmp_kernel<<<n, 128, 0, s>>>(table, rec, tag, ids_dev, cnt, err, rows);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("ple_shadow_cmp: ") + cudaGetErrorString(e));
}

}  // namespace q4m
