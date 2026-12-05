#include "engine_q4m/ngram_q4m/ngram_format.hpp"

#include <cmath>

#include <algorithm>
#include <cstring>
#include <string>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#elif defined(__SSE4_2__)
#include <nmmintrin.h>
#endif

namespace dgxi::ngram_q4m {

// ---------------------------------------------------------------- crc32c
namespace {
struct Crc8 {
  uint32_t t[8][256];
  Crc8() {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? (c >> 1) ^ 0x82F63B78u : c >> 1;
      t[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; ++i)
      for (int s = 1; s < 8; ++s) t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFF];
  }
};
const Crc8& tab() {
  static const Crc8 c;
  return c;
}
}  // namespace

uint32_t crc32c_sw(const void* p, size_t n, uint32_t prev) {
  const uint8_t* d = static_cast<const uint8_t*>(p);
  uint32_t c = ~prev;
  const Crc8& T = tab();
  while (n >= 8) {
    uint32_t lo, hi;
    std::memcpy(&lo, d, 4);
    std::memcpy(&hi, d + 4, 4);
    lo ^= c;
    c = T.t[7][lo & 0xFF] ^ T.t[6][(lo >> 8) & 0xFF] ^ T.t[5][(lo >> 16) & 0xFF] ^ T.t[4][lo >> 24] ^ T.t[3][hi & 0xFF] ^
        T.t[2][(hi >> 8) & 0xFF] ^ T.t[1][(hi >> 16) & 0xFF] ^ T.t[0][hi >> 24];
    d += 8;
    n -= 8;
  }
  while (n--) c = (c >> 8) ^ T.t[0][(c ^ *d++) & 0xFF];
  return ~c;
}

#if defined(__ARM_FEATURE_CRC32) || defined(__SSE4_2__)
bool crc32c_has_hw() { return true; }
uint32_t crc32c(const void* p, size_t n, uint32_t prev) {
  const uint8_t* d = static_cast<const uint8_t*>(p);
  uint32_t c = ~prev;
#if defined(__ARM_FEATURE_CRC32)
  while (n >= 8) {
    uint64_t v;
    std::memcpy(&v, d, 8);
    c = __crc32cd(c, v);
    d += 8;
    n -= 8;
  }
  while (n--) c = __crc32cb(c, *d++);
#else
  while (n >= 8) {
    uint64_t v;
    std::memcpy(&v, d, 8);
    c = (uint32_t)_mm_crc32_u64(c, v);
    d += 8;
    n -= 8;
  }
  while (n--) c = _mm_crc32_u8(c, *d++);
#endif
  return ~c;
}
#else
bool crc32c_has_hw() { return false; }
uint32_t crc32c(const void* p, size_t n, uint32_t prev) { return crc32c_sw(p, n, prev); }
#endif

// ---------------------------------------------------------------- sha256
namespace {
constexpr uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
}  // namespace

Sha256::Sha256() {
  static const uint32_t init[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::memcpy(h_, init, sizeof(h_));
}

void Sha256::block(const uint8_t* p) {
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    const uint32_t ch = (e & f) ^ (~e & g);
    const uint32_t t1 = h + S1 + ch + K256[i] + w[i];
    const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t t2 = S0 + mj;
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  h_[0] += a;
  h_[1] += b;
  h_[2] += c;
  h_[3] += d;
  h_[4] += e;
  h_[5] += f;
  h_[6] += g;
  h_[7] += h;
}

void Sha256::update(const void* p, size_t n) {
  const uint8_t* d = static_cast<const uint8_t*>(p);
  len_ += n;
  while (n) {
    const size_t k = std::min(n, 64 - fill_);
    std::memcpy(buf_ + fill_, d, k);
    fill_ += k;
    d += k;
    n -= k;
    if (fill_ == 64) {
      block(buf_);
      fill_ = 0;
    }
  }
}

void Sha256::final(uint8_t out[32]) {
  const uint64_t bits = len_ * 8;
  const uint8_t one = 0x80, zero = 0;
  update(&one, 1);
  while (fill_ != 56) update(&zero, 1);
  uint8_t l[8];
  for (int i = 0; i < 8; ++i) l[i] = (uint8_t)(bits >> (56 - 8 * i));
  update(l, 8);
  for (int i = 0; i < 8; ++i) {
    out[4 * i] = (uint8_t)(h_[i] >> 24);
    out[4 * i + 1] = (uint8_t)(h_[i] >> 16);
    out[4 * i + 2] = (uint8_t)(h_[i] >> 8);
    out[4 * i + 3] = (uint8_t)h_[i];
  }
}

std::string hex(const uint8_t* p, size_t n) {
  static const char* d = "0123456789abcdef";
  std::string s;
  for (size_t i = 0; i < n; ++i) {
    s += d[p[i] >> 4];
    s += d[p[i] & 15];
  }
  return s;
}

std::string sha256_hex(const void* p, size_t n) {
  Sha256 s;
  s.update(p, n);
  uint8_t o[32];
  s.final(o);
  return hex(o, 32);
}

// ---------------------------------------------------------------- header
namespace {
constexpr char kMagic[8] = {'D', 'G', 'X', 'Q', '4', 'P', 'L', '1'};
template <class T>
void put(uint8_t* b, size_t off, T v) {
  std::memcpy(b + off, &v, sizeof(T));  // little-endian hosts only (x86-64, aarch64)
}
template <class T>
T get(const uint8_t* b, size_t off) {
  T v;
  std::memcpy(&v, b + off, sizeof(T));
  return v;
}
constexpr size_t kCrcOff = kHeaderBytes - 4;
}  // namespace

void header_encode(const SidecarHeader& h, uint8_t out[kHeaderBytes]) {
  std::memset(out, 0, kHeaderBytes);
  std::memcpy(out, kMagic, 8);
  put<uint32_t>(out, 8, h.version);
  put<uint32_t>(out, 12, (uint32_t)kHeaderBytes);
  put<uint32_t>(out, 16, (uint32_t)kPage);
  put<uint32_t>(out, 20, (uint32_t)kRowBytes);
  put<uint32_t>(out, 24, (uint32_t)kRowsPerPage);
  put<uint32_t>(out, 28, (uint32_t)kRowCrcOff);
  put<uint32_t>(out, 32, (uint32_t)kPageCrcOff);
  put<uint32_t>(out, 36, h.flags);
  put<uint64_t>(out, 40, h.rows);
  put<uint64_t>(out, 48, h.pages);
  put<uint64_t>(out, 56, h.data_offset);
  put<uint64_t>(out, 64, h.file_size);
  put<float>(out, 72, h.scale);
  put<uint32_t>(out, 76, h.data_crc);
  put<int32_t>(out, 80, h.ple_layer);
  put<uint32_t>(out, 84, h.shard_count);
  put<uint64_t>(out, 88, h.rows_per_shard);
  std::memcpy(out + 96, h.identity, 32);
  for (int i = 0; i < 3; ++i) put<int64_t>(out, 128 + 8 * i, h.mult[i]);
  for (int i = 0; i < kHeads; ++i) put<int64_t>(out, 152 + 8 * i, h.sizes[i]);
  for (int i = 0; i < kHeads; ++i) put<int64_t>(out, 280 + 8 * i, h.offsets[i]);
  put<uint32_t>(out, kCrcOff, crc32c(out, kCrcOff));
}

SidecarHeader header_decode(const uint8_t in[kHeaderBytes]) {
  if (std::memcmp(in, kMagic, 8) != 0) throw SidecarError("not a Qwen4 PLE sidecar (bad magic)");
  if (get<uint32_t>(in, kCrcOff) != crc32c(in, kCrcOff)) throw SidecarError("sidecar header CRC mismatch (corrupt header)");
  SidecarHeader h;
  h.version = get<uint32_t>(in, 8);
  if (h.version != kVersion)
    throw SidecarError("unsupported sidecar version " + std::to_string(h.version) + " (this build reads " + std::to_string(kVersion) + ")");
  if (get<uint32_t>(in, 12) != kHeaderBytes || get<uint32_t>(in, 16) != kPage || get<uint32_t>(in, 20) != kRowBytes ||
      get<uint32_t>(in, 24) != kRowsPerPage || get<uint32_t>(in, 28) != kRowCrcOff || get<uint32_t>(in, 32) != kPageCrcOff)
    throw SidecarError("sidecar layout does not match this build (row 128 B, 31 rows per 4 KiB page expected)");
  h.flags = get<uint32_t>(in, 36);
  h.rows = get<uint64_t>(in, 40);
  h.pages = get<uint64_t>(in, 48);
  h.data_offset = get<uint64_t>(in, 56);
  h.file_size = get<uint64_t>(in, 64);
  h.scale = get<float>(in, 72);
  h.data_crc = get<uint32_t>(in, 76);
  h.ple_layer = get<int32_t>(in, 80);
  h.shard_count = get<uint32_t>(in, 84);
  h.rows_per_shard = get<uint64_t>(in, 88);
  std::memcpy(h.identity, in + 96, 32);
  for (int i = 0; i < 3; ++i) h.mult[i] = get<int64_t>(in, 128 + 8 * i);
  for (int i = 0; i < kHeads; ++i) h.sizes[i] = get<int64_t>(in, 152 + 8 * i);
  for (int i = 0; i < kHeads; ++i) h.offsets[i] = get<int64_t>(in, 280 + 8 * i);
  // q10 H11: no wrapping arithmetic on a hostile or corrupt header (the header CRC only detects accidents): the page count is bounded
  // before it is multiplied, and the hash layout / scale the engine divides by are validated here, once.
  constexpr uint64_t kMaxPages = (UINT64_MAX - kHeaderBytes) / kPage;
  if (h.data_offset != kHeaderBytes || h.pages > kMaxPages || h.pages != pages_for_rows(h.rows) || h.file_size != h.data_offset + h.pages * kPage)
    throw SidecarError("sidecar header is inconsistent (rows / pages / file size)");
  if (!(h.scale > 0.f) || !std::isfinite(h.scale)) throw SidecarError("sidecar header has a bad weight_scale");
  for (int i = 0; i < kHeads; ++i) {
    if (h.sizes[i] <= 0 || h.offsets[i] < 0 || (uint64_t)h.sizes[i] > h.rows || (uint64_t)h.offsets[i] > h.rows - (uint64_t)h.sizes[i])
      throw SidecarError("sidecar header has a bad hash layout (head " + std::to_string(i) + " lies outside the table)");
  }
  return h;
}

// ---------------------------------------------------------------- rows and pages
uint32_t row_crc(uint64_t row, const uint8_t d[kRowBytes]) {
  uint8_t id[8];
  std::memcpy(id, &row, 8);
  return crc32c(d, kRowBytes, crc32c(id, 8));
}

uint32_t page_crc(uint64_t page, const uint8_t buf[kPage]) {
  uint8_t id[8];
  std::memcpy(id, &page, 8);
  return crc32c(buf, kPageCrcOff, crc32c(id, 8));
}

void page_encode(uint64_t page, const uint8_t* rows, size_t n, uint8_t out[kPage]) {
  if (n > kRowsPerPage) throw SidecarError("page_encode: more than 31 rows");
  std::memset(out, 0, kPage);
  std::memcpy(out, rows, n * kRowBytes);
  for (size_t i = 0; i < n; ++i) put<uint32_t>(out, kRowCrcOff + 4 * i, row_crc(page * kRowsPerPage + i, out + i * kRowBytes));
  put<uint32_t>(out, kPageCrcOff, page_crc(page, out));
}

bool page_verify(uint64_t page, const uint8_t buf[kPage], uint32_t* got, uint32_t* want) {
  const uint32_t w = get<uint32_t>(buf, kPageCrcOff), g = page_crc(page, buf);
  if (got) *got = g;
  if (want) *want = w;
  return w == g;
}

bool row_verify(uint64_t row, const uint8_t buf[kPage], uint32_t* got, uint32_t* want) {
  const size_t s = row_slot(row);
  const uint32_t w = get<uint32_t>(buf, kRowCrcOff + 4 * s), g = row_crc(row, buf + s * kRowBytes);
  if (got) *got = g;
  if (want) *want = w;
  return w == g;
}

// ---------------------------------------------------------------- hash
void hash_ids(const int32_t* toks, int T, int64_t ctx[2], int64_t eos, const int64_t mult[3], const int64_t sizes[kHeads],
              const int64_t offsets[kHeads], int64_t* out) {
  const uint64_t m0 = (uint64_t)mult[0], m1 = (uint64_t)mult[1], m2 = (uint64_t)mult[2];
  for (int t = 0; t < T; ++t) {
    const int64_t c0 = t >= 2 ? (int64_t)toks[t - 2] : ctx[t];  // token t-2
    const int64_t c1 = t >= 1 ? (int64_t)toks[t - 1] : ctx[1];  // token t-1
    int64_t sh1, sh2;
    if (c1 == eos) {
      sh1 = sh2 = eos;
    } else if (c0 == eos) {
      sh1 = c1;
      sh2 = eos;
    } else {
      sh1 = c1;
      sh2 = c0;
    }
    const uint64_t mixed2 = ((uint64_t)(int64_t)toks[t] * m0) ^ ((uint64_t)sh1 * m1);  // bigram heads
    const uint64_t mixed3 = mixed2 ^ ((uint64_t)sh2 * m2);                              // trigram heads
    for (int h = 0; h < kHeads; ++h) {
      const int64_t mixed = (int64_t)(h < 8 ? mixed2 : mixed3);
      const int64_t size = sizes[h];
      int64_t r = mixed % size;
      if (r < 0) r += size;
      out[(size_t)t * kHeads + h] = r + offsets[h];
    }
  }
  int64_t n0, n1;
  if (T >= 2) {
    n0 = toks[T - 2];
    n1 = toks[T - 1];
  } else if (T == 1) {
    n0 = ctx[1];
    n1 = toks[0];
  } else {
    return;
  }
  ctx[0] = n0;
  ctx[1] = n1;
}

}  // namespace dgxi::ngram_q4m
