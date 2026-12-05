#pragma once
// PLE n-gram table offload for the qwen4_moe engine: the on-disk sidecar format and its primitives (no CUDA, no torch; builds on the Mac).
// The Qwen4 table has FP8 rows of 128 B and ONE scalar BF16 scale for the
// whole table (no per-row scale plane), 160,003,584 rows in 128 shards, 16 heads (8 bigram, 8 trigram), segment reset at EOS.
//
// One file: 4 KiB header + pages of 4 KiB. A page holds 31 rows, one read = one page = one row (no straddling, O_DIRECT aligned):
//   [31 x 128 B rows][31 x u32 row CRC32C][u32 page CRC32C]            (31 * 128 + 31 * 4 + 4 = 4096)
// Row CRC  = crc32c(row id as u64 LE, then the 128 data bytes)             (a read of the wrong slot fails)
// Page CRC = crc32c(page index as u64 LE, then the first 4092 bytes)       (a bit flip anywhere, a misplaced or torn page fails)
// Slots of a short last page are zero (their row CRC entries too). 160,003,584 rows -> 5,161,406 pages = 19.69 GiB + the header.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace dgxi::ngram_q4m {

constexpr size_t kPage = 4096, kHeaderBytes = 4096, kRowBytes = 128, kRowsPerPage = 31;
constexpr size_t kRowCrcOff = kRowsPerPage * kRowBytes;          // 3968
constexpr size_t kPageCrcOff = kRowCrcOff + kRowsPerPage * 4;    // 4092
static_assert(kPageCrcOff + 4 == kPage, "page layout");
constexpr uint32_t kVersion = 1;
constexpr uint32_t kFlagComplete = 1;
constexpr uint32_t kFlagVerified = 2;  // a full pass (every page / row CRC, the file CRC, every row against the checkpoint) passed; the engine requires it
constexpr int kHeads = 16;

struct SidecarError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// CRC-32C (Castagnoli). crc32c(b, crc32c(a)) == crc32c(a || b); crc32c("123456789") == 0xE3069283.
uint32_t crc32c(const void* p, size_t n, uint32_t prev = 0);  // hardware instructions when compiled in, else the table
uint32_t crc32c_sw(const void* p, size_t n, uint32_t prev = 0);  // always the table implementation (tests compare the two)
bool crc32c_has_hw();                                           // the hardware path is compiled into crc32c()

struct Sha256 {
  Sha256();
  void update(const void* p, size_t n);
  void final(uint8_t out[32]);  // the object is spent afterwards
 private:
  void block(const uint8_t* p);
  uint32_t h_[8];
  uint8_t buf_[64];
  uint64_t len_ = 0;
  size_t fill_ = 0;
};
std::string hex(const uint8_t* p, size_t n);
std::string sha256_hex(const void* p, size_t n);

struct SidecarHeader {
  uint32_t version = kVersion;
  uint32_t flags = 0;  // kFlagComplete once the build finished (the file is renamed into place only then)
  uint64_t rows = 0;
  uint64_t pages = 0;
  uint64_t data_offset = kHeaderBytes;
  uint64_t file_size = 0;  // header + pages
  float scale = 1.f;       // the table's scalar weight_scale (a BF16 value, exact in f32)
  uint32_t data_crc = 0;   // crc32c over all pages (in order); valid when kFlagComplete
  int32_t ple_layer = 1;
  uint32_t shard_count = 0;
  uint64_t rows_per_shard = 0;
  uint8_t identity[32] = {};  // sha256 of the source checkpoint's PLE tensors (see PleSource::identity)
  int64_t mult[3] = {};
  int64_t sizes[kHeads] = {};
  int64_t offsets[kHeads] = {};
};

void header_encode(const SidecarHeader& h, uint8_t out[kHeaderBytes]);
SidecarHeader header_decode(const uint8_t in[kHeaderBytes]);  // throws SidecarError: magic / version / layout / crc

// overflow-safe (q10 H11): rows near UINT64_MAX must not wrap to a tiny page count
inline uint64_t pages_for_rows(uint64_t rows) { return rows / kRowsPerPage + (rows % kRowsPerPage != 0 ? 1 : 0); }
inline uint64_t row_page(uint64_t row) { return row / kRowsPerPage; }
inline uint64_t row_page_offset(const SidecarHeader& h, uint64_t row) { return h.data_offset + row_page(row) * kPage; }
inline size_t row_slot(uint64_t row) { return (size_t)(row % kRowsPerPage); }
inline size_t row_slot_offset(uint64_t row) { return row_slot(row) * kRowBytes; }

uint32_t row_crc(uint64_t row, const uint8_t data[kRowBytes]);
uint32_t page_crc(uint64_t page, const uint8_t page_buf[kPage]);  // over the first kPageCrcOff bytes, bound to the page index
// Builds page `page` from `n` (<= 31) consecutive rows starting at row page * 31: rows [n][128] bytes.
void page_encode(uint64_t page, const uint8_t* rows, size_t n, uint8_t out[kPage]);
// Page CRC check (got / want optionally report the two values), and the CRC of one row's slot of a page.
bool page_verify(uint64_t page, const uint8_t page_buf[kPage], uint32_t* got = nullptr, uint32_t* want = nullptr);
bool row_verify(uint64_t row, const uint8_t page_buf[kPage], uint32_t* got = nullptr, uint32_t* want = nullptr);

// Host n-gram hash (the device kernels' math, csrc/engine_q4m/fast_misc.cu ple_lookup_kernel and Engine::pf_ple / ple): bigram heads 0-7 hash
// (t, t-1), trigram heads 8-15 hash (t, t-1, t-2); a segment ends at EOS (a context token before an EOS, and the EOS itself as t-1 / t-2
// source, count as EOS). ctx = {token[t-2], token[t-1]} before the chunk, updated in place to the last two of (ctx ++ toks).
// ids_out is [T][16] (global row ids). uint64 wraparound math, remainder takes the divisor's sign.
void hash_ids(const int32_t* toks, int T, int64_t ctx[2], int64_t eos, const int64_t mult[3], const int64_t sizes[kHeads],
              const int64_t offsets[kHeads], int64_t* ids_out);

}  // namespace dgxi::ngram_q4m
