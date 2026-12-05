#pragma once
// Sidecar builder / verifier and the checkpoint reader they share (no CUDA), for the Qwen4-35B-A3B checkpoint: 128 shards of F8_E4M3
// [1250028][128] rows and one scalar BF16 weight_scale. The engine uses PleSource::open to compare a sidecar's identity with the
// checkpoint it is about to serve with.
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine_q4m/ngram_q4m/ngram_format.hpp"

namespace dgxi::ngram_q4m {

struct TensorLoc {
  std::string name, file, dtype;
  int fd = -1;
  uint64_t offset = 0, nbytes = 0, file_size = 0;
  std::vector<int64_t> shape;
};

// The PLE tensors of one checkpoint directory (model.safetensors.index.json + shards), read with pread: no mmap, no CUDA.
// Tensors: model.language_model.layers.<layer>.ple.ple_embedding.{ngram_embedding.shard_<i>.weight, ngram_embedding.weight_scale,
// layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets}.
class PleSource {
 public:
  static std::unique_ptr<PleSource> open(const std::string& model_dir, int ple_layer = 1);
  ~PleSource();
  int layer = 1;
  int shard_count = 0;
  int64_t rows = 0, rows_per_shard = 0;  // rows: sum over shards; every shard but the last has rows_per_shard
  float scale = 1.f;        // the BF16 scalar weight_scale as f32
  uint16_t scale_bits = 0;  // its raw BF16 bits
  int64_t mult[3] = {}, sizes[kHeads] = {}, offsets[kHeads] = {};
  std::vector<int64_t> shard_rows;
  std::vector<TensorLoc> w;  // per shard: F8_E4M3 [rows][128]
  // sha256 over the tensors' names, files, sizes, offsets, shapes, one 4 KiB page per 64 MiB of every shard (plus the first and
  // last page), the scale bits and the hash parameters (about 600 reads). It changes when the checkpoint is replaced; `verify --model` / `stamp`
  // compare every row, and the sidecar header records that a full pass succeeded (kFlagVerified).
  std::string identity_hex();
  void identity(uint8_t out[32]);
  // Rows [r0, r0 + n) of the table: out [n][128] (global row ids, shards concatenated).
  void read_rows(int64_t r0, int64_t n, uint8_t* out);
  // Hint: the source pages just read need not stay in the page cache (posix_fadvise DONTNEED on Linux).
  void drop_cache(int64_t r0, int64_t n);

 private:
  PleSource() = default;
  std::map<std::string, int> fds_;
  void pread_all(const TensorLoc& t, uint64_t off, void* dst, size_t n) const;
};

struct BuildOptions {
  std::string model_dir, out_path;
  int layer = 1;
  uint64_t min_free_bytes = 16ull << 30;  // refuse when the free space after the write would fall under this
  bool resume = true;                     // continue an interrupted build (identity-checked), else restart cleanly
  bool sync = true;                       // fdatasync + fadvise while writing (keeps the page cache small)
  bool verify_after = true;               // full verification against the checkpoint before the rename; records kFlagVerified
  uint64_t batch_pages = 2048;            // 2048 pages = 63,488 rows = 8 MiB of output per step
  std::function<void(uint64_t done, uint64_t total)> progress;
  std::function<void(const std::string&)> log;
  uint64_t stop_after_pages = 0;          // test hook: stop (as if killed) after this many pages and return false
};
// Returns true when the sidecar is complete and renamed into place. Throws SidecarError with a clear message otherwise.
bool build_sidecar(const BuildOptions&);

struct VerifyOptions {
  std::string path;
  std::string model_dir;      // empty: structural check only (header, every row CRC, file CRC)
  int layer = 1;
  uint64_t sample_rows = 0;   // 0: every row; otherwise this many rows chosen with `seed`
  uint64_t seed = 1;
  bool skip_identity = false; // stamp: do not compare the stored identity (the rows are compared with the checkpoint anyway)
  std::function<void(uint64_t done, uint64_t total)> progress;
};
struct VerifyResult {
  uint64_t rows_checked = 0, crc_errors = 0, source_mismatches = 0;
  bool header_ok = false, file_crc_ok = false, identity_ok = true;  // file_crc_ok: only with a full pass
  std::vector<std::string> errors;                                    // the first few messages
  bool ok() const { return header_ok && crc_errors == 0 && source_mismatches == 0 && file_crc_ok && identity_ok; }
};
VerifyResult verify_sidecar(const VerifyOptions&);

// Full verification (every row against the checkpoint, every CRC, the file CRC), then rewrites the header with the checkpoint's
// current identity and kFlagVerified. Used for a sidecar built before the flag existed (or with an older identity scheme).
struct StampOptions {
  std::string path, model_dir;
  std::function<void(uint64_t done, uint64_t total)> progress;
  std::function<void(const std::string&)> log;
};
bool stamp_sidecar(const StampOptions&);  // throws SidecarError (the sidecar is left unchanged) when anything differs

SidecarHeader read_sidecar_header(const std::string& path);  // throws SidecarError

}  // namespace dgxi::ngram_q4m
