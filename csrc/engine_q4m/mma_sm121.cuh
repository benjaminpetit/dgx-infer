#pragma once
// mma.sync wrappers for sm_121a (GB10): bf16 k16, tf32 k8, block-scaled mxf8 k32 and nvf4 k64, plus cp.async /
// ldmatrix / swizzle helpers. Header-only; device code only. Fragment layouts below were taken from CUTLASS
// include/cute/atom/mma_traits_sm120.hpp (SM120_16x8x32_TN -> SM80_16x8x32_S32S8S8S32_TN fragments;
// SM120_16x8x64_TN_VS fragments + SFA/SFB layouts) and verified by the pg_probe test (check_prefill.py --checks probe).
//
// Conventions (g = lane / 4, q = lane % 4), all MMAs are D[16x8] = A[16xK] * B[Kx8] + C, A row-major, B "col"
// (i.e. stored [n][k], k contiguous):
//   bf16  m16n8k16: a0 = A[g][2q..2q+1] a1 = A[g+8][2q..] a2 = A[g][2q+8..] a3 = A[g+8][2q+8..]   (2 x bf16 per reg)
//                   b0 = B[n=g][k=2q..2q+1], b1 = B[g][2q+8..]
//   tf32  m16n8k8 : a0 = A[g][q] a1 = A[g+8][q] a2 = A[g][q+4] a3 = A[g+8][q+4]; b0 = B[g][q], b1 = B[g][q+4]
//   mxf8  m16n8k32 (e4m3): a0 = A[g][4q..4q+3] a1 = A[g+8][4q..] a2 = A[g][16+4q..] a3 = A[g+8][16+4q..] (bytes)
//                   b0 = B[g][4q..4q+3], b1 = B[g][16+4q..]. Identical to ldmatrix of 16 B rows (two 16 B halves).
//   nvf4  m16n8k64 (e2m1 packed 2/byte, low nibble = even k): the SAME byte layout as mxf8 over 32 bytes per row
//                   (reg i = bytes 4q..4q+3 of the row half): a0 = A[g] bytes 4q.., a1 = A[g+8], a2 = A[g] bytes 16+4q.., a3.
//   Scales: mxf8 scale_vec::1X: one ue8m0 byte per 32 k. SFA byte for row r = (lane & 1) * 8 + lane / 4 (lanes with
//           lane%4 in {0,1} are the ones selected by byte-id 0 / thread-id 0; supplying every lane is harmless);
//           SFB byte for column n = lane / 4.
//           nvf4 scale_vec::4X: four ue4m3 bytes per row (one per 16 k) packed little-endian in a u32, same lane map.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mma {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void cp_async16(void* s, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(s)), "l"(g));
}
// Zero-fill variant: copies `bytes` (0 or 16) and zero-fills the rest.
__device__ __forceinline__ void cp_async16_zfill(void* s, const void* g, int bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(s)), "l"(g), "r"(bytes));
}
__device__ __forceinline__ void cp_async8(void* s, const void* g) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(s)), "l"(g));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(s)));
}
__device__ __forceinline__ void ldmatrix_x2(uint32_t r[2], const void* s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(smem_u32(s)));
}
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t r[2], const void* s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_u32(s)));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t r[4], const void* s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(s)));
}

// 128 B smem rows hold 8 chunks of 16 B; chunk index is xor-swizzled with (row & 7) so ldmatrix (8 rows x 16 B) and
// cp.async (16 B stores) are bank-conflict free.
__device__ __forceinline__ int swz(int row, int chunk16) { return chunk16 ^ (row & 7); }

__device__ __forceinline__ void mma_bf16_16816(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_tf32_1688(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// hi = tf32(x) (round to nearest, ties away), lo = tf32(x - hi). Both are raw fp32 bit patterns with the low 13 bits 0.
__device__ __forceinline__ void tf32_split(float x, uint32_t& hi, uint32_t& lo) {
  uint32_t h;
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(h) : "f"(x));
  float r = x - __uint_as_float(h);
  uint32_t l;
  asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(l) : "f"(r));
  hi = h;
  lo = l;
}
// e4m3 x e4m3 with ue8m0 scales, one scale per 32 k per row/column (scale_vec::1X). sfa/sfb: see header.
__device__ __forceinline__ void mma_mxf8_16832(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa,
                                               uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "n"((uint16_t)0),
        "n"((uint16_t)0), "r"(sfb), "n"((uint16_t)0), "n"((uint16_t)0));
}
// e2m1 x e2m1 with ue4m3 scales, one per 16 k (scale_vec::4X): sfa/sfb = 4 scale bytes packed little-endian.
__device__ __forceinline__ void mma_nvf4_16864(float c[4], const uint32_t a[4], const uint32_t b[2], uint32_t sfa,
                                               uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "n"((uint16_t)0),
        "n"((uint16_t)0), "r"(sfb), "n"((uint16_t)0), "n"((uint16_t)0));
}

}  // namespace mma
