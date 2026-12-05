// ngram_sidecar_q4m: builds and checks the Qwen4-35B-A3B PLE n-gram sidecar (31 rows of 128 B per 4 KiB page, page and row CRCs; format in
// csrc/engine_q4m/ngram_q4m/ngram_format.hpp). No GPU, no CUDA.
//   ngram_sidecar_q4m build  --model DIR --out PATH [--layer 1] [--min-free-gib 16] [--no-resume] [--no-sync] [--no-verify]
//   ngram_sidecar_q4m stamp  --sidecar PATH --model DIR   (full verification against the checkpoint, then records identity + verified in the header)
//   ngram_sidecar_q4m verify --sidecar PATH [--model DIR] [--sample N] [--seed S]
//   ngram_sidecar_q4m info   --sidecar PATH [--model DIR]
//   ngram_sidecar_q4m read   --sidecar PATH [--batch 64] [--seconds 10] [--threads 48] [--lru-mib 128] [--direct 1] [--check-model DIR]
//                        (RowStore load test: random fetches of --batch ids, latency percentiles, hit rate; with --check-model every
//                         row read is compared with the checkpoint)
//   ngram_sidecar_q4m source --model DIR [--layer 1]       (the checkpoint's PLE tensors: shapes, plain F8_E4M3 scales or not, identity)
// build is resumable (an interrupted run continues from its last synced point) and writes PATH.tmp, then renames it.
// Exit codes: 0 ok, 1 failed check, 2 usage / error.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <algorithm>
#include <random>
#include <vector>

#include "engine_q4m/ngram_q4m/ple_sidecar.hpp"
#include "engine_q4m/ngram_q4m/row_store.hpp"

using namespace dgxi::ngram_q4m;

static const char* arg(int argc, char** argv, const char* k, const char* d = nullptr) {
  for (int i = 2; i + 1 < argc; ++i)
    if (!std::strcmp(argv[i], k)) return argv[i + 1];
  return d;
}
static bool flag(int argc, char** argv, const char* k) {
  for (int i = 2; i < argc; ++i)
    if (!std::strcmp(argv[i], k)) return true;
  return false;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s build|stamp|verify|info|read|source ... (see the header of csrc/engine_q4m/ngram_q4m/ngram_sidecar_q4m.cpp)\n", argv[0]);
    return 2;
  }
  const std::string cmd = argv[1];
  try {
    auto t0 = std::chrono::steady_clock::now();
    auto last = t0;
    auto prog = [&](uint64_t d, uint64_t t) {
      auto now = std::chrono::steady_clock::now();
      if (std::chrono::duration<double>(now - last).count() < 5.0 && d != t) return;
      last = now;
      const double el = std::chrono::duration<double>(now - t0).count();
      std::fprintf(stderr, "\r%5.1f%%  %llu / %llu pages  %.0fs", 100.0 * (double)d / (double)std::max<uint64_t>(t, 1),
                   (unsigned long long)d, (unsigned long long)t, el);
      if (d == t) std::fprintf(stderr, "\n");
    };
    if (cmd == "build") {
      BuildOptions o;
      o.model_dir = arg(argc, argv, "--model", "");
      o.out_path = arg(argc, argv, "--out", "");
      o.layer = std::atoi(arg(argc, argv, "--layer", "1"));
      const double mf = std::atof(arg(argc, argv, "--min-free-gib", "16"));
      if (!(mf >= 0.0) || mf > 1e9) {  // q10 L4: a negative value wrapped to a huge uint64
        std::fprintf(stderr, "--min-free-gib must be >= 0\n");
        return 2;
      }
      o.min_free_bytes = (uint64_t)(mf * 1073741824.0);
      o.resume = !flag(argc, argv, "--no-resume");
      o.sync = !flag(argc, argv, "--no-sync");
      o.verify_after = !flag(argc, argv, "--no-verify");
      o.progress = prog;
      o.log = [](const std::string& s) { std::fprintf(stderr, "%s\n", s.c_str()); };
      if (o.model_dir.empty() || o.out_path.empty()) {
        std::fprintf(stderr, "build needs --model DIR and --out PATH\n");
        return 2;
      }
      return build_sidecar(o) ? 0 : 1;
    }
    if (cmd == "stamp") {
      StampOptions o;
      o.path = arg(argc, argv, "--sidecar", "");
      o.model_dir = arg(argc, argv, "--model", "");
      o.progress = prog;
      o.log = [](const std::string& m) { std::fprintf(stderr, "%s\n", m.c_str()); };
      if (o.path.empty() || o.model_dir.empty()) {
        std::fprintf(stderr, "stamp needs --sidecar PATH and --model DIR\n");
        return 2;
      }
      return stamp_sidecar(o) ? 0 : 1;
    }
    if (cmd == "verify") {
      VerifyOptions o;
      o.path = arg(argc, argv, "--sidecar", "");
      o.model_dir = arg(argc, argv, "--model", "");
      o.layer = std::atoi(arg(argc, argv, "--layer", "1"));
      if (arg(argc, argv, "--sample", "0")[0] == '-') {
        std::fprintf(stderr, "--sample must be >= 0\n");
        return 2;
      }
      o.sample_rows = (uint64_t)std::strtoull(arg(argc, argv, "--sample", "0"), nullptr, 10);
      o.seed = (uint64_t)std::strtoull(arg(argc, argv, "--seed", "1"), nullptr, 10);
      o.progress = prog;
      if (o.path.empty()) {
        std::fprintf(stderr, "verify needs --sidecar PATH\n");
        return 2;
      }
      const VerifyResult r = verify_sidecar(o);
      std::printf("rows checked %llu, crc errors %llu, source mismatches %llu, header %s, file crc %s, identity %s\n",
                  (unsigned long long)r.rows_checked, (unsigned long long)r.crc_errors, (unsigned long long)r.source_mismatches,
                  r.header_ok ? "ok" : "BAD", r.file_crc_ok ? "ok" : "BAD", r.identity_ok ? "ok" : "BAD");
      for (auto& e : r.errors) std::printf("  %s\n", e.c_str());
      std::printf(r.ok() ? "VERIFY PASS\n" : "VERIFY FAIL\n");
      return r.ok() ? 0 : 1;
    }
    if (cmd == "info") {
      const std::string path = arg(argc, argv, "--sidecar", "");
      const SidecarHeader h = read_sidecar_header(path);
      std::printf("flags %u (%s%s)\n", h.flags, (h.flags & kFlagComplete) ? "complete" : "INCOMPLETE", (h.flags & kFlagVerified) ? ", verified" : ", NOT verified");
      std::printf("rows %llu pages %llu file %llu bytes (%.2f GiB) scale %.9g layer %d shards %u rows/shard %llu\nidentity %s\n",
                  (unsigned long long)h.rows, (unsigned long long)h.pages, (unsigned long long)h.file_size, h.file_size / 1073741824.0,
                  (double)h.scale, h.ple_layer, h.shard_count, (unsigned long long)h.rows_per_shard, hex(h.identity, 32).c_str());
      const char* m = arg(argc, argv, "--model", nullptr);
      if (m) {
        auto src = PleSource::open(m, h.ple_layer);
        const bool same = src->identity_hex() == hex(h.identity, 32);
        std::printf("checkpoint %s: %s\n", m, same ? "same identity" : "DIFFERENT identity");
        return same ? 0 : 1;
      }
      return 0;
    }
    if (cmd == "read") {
      RowStoreOptions ro;
      ro.path = arg(argc, argv, "--sidecar", "");
      ro.threads = std::atoi(arg(argc, argv, "--threads", "48"));
      const double lm = std::atof(arg(argc, argv, "--lru-mib", "128"));
      if (!(lm >= 0.0) || lm > 1e7) {  // q10 L4
        std::fprintf(stderr, "--lru-mib must be >= 0\n");
        return 2;
      }
      ro.lru_bytes = (size_t)(lm * (1u << 20));
      ro.direct = std::atoi(arg(argc, argv, "--direct", "1")) != 0;
      const int batch = std::max(1, std::atoi(arg(argc, argv, "--batch", "64")));
      const double secs = std::atof(arg(argc, argv, "--seconds", "10"));
      const char* chk = arg(argc, argv, "--check-model", nullptr);
      std::unique_ptr<PleSource> src;
      if (chk) src = PleSource::open(chk, 1);
      ro.require_verified = false;  // a load test of any complete file
      RowStore rs(ro);
      std::mt19937_64 rng(1);
      std::vector<int64_t> ids((size_t)batch);
      std::vector<uint8_t> out((size_t)batch * kRowBytes), w(kRowBytes);
      std::vector<double> lat;
      uint64_t bad = 0;
      const auto t0 = std::chrono::steady_clock::now();
      while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
        for (auto& x : ids) x = (int64_t)(rng() % rs.rows());
        const auto a = std::chrono::steady_clock::now();
        rs.fetch(ids.data(), ids.size(), out.data());
        lat.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
        if (src)
          for (size_t i = 0; i < ids.size(); ++i) {
            src->read_rows(ids[i], 1, w.data());
            if (std::memcmp(out.data() + i * kRowBytes, w.data(), kRowBytes)) ++bad;
          }
      }
      std::sort(lat.begin(), lat.end());
      auto pc = [&](double p) { return lat.empty() ? 0.0 : lat[std::min(lat.size() - 1, (size_t)(p * (double)lat.size()))]; };
      const RowStoreStats st = rs.stats();
      std::printf("%zu fetches of %d random rows (cold reads, LRU %.0f MiB): %.0f fetches/s, latency us p50 %.0f p90 %.0f p99 %.0f max %.0f\n", lat.size(),
                  batch, ro.lru_bytes / 1048576.0, (double)lat.size() / secs, pc(0.5), pc(0.9), pc(0.99), lat.empty() ? 0.0 : lat.back());
      std::printf("reads %llu (%.1f MB), hits %llu, mean read %.1f us, errors io/crc/short/timeout %llu/%llu/%llu/%llu%s\n", (unsigned long long)st.reads,
                  (double)st.bytes_read / 1e6, (unsigned long long)st.lru_hits, st.reads ? (double)st.read_ns / 1e3 / (double)st.reads : 0.0,
                  (unsigned long long)st.err_io, (unsigned long long)st.err_crc, (unsigned long long)st.err_short, (unsigned long long)st.err_timeout,
                  chk ? (bad ? "  SOURCE MISMATCH" : "  source rows equal") : "");
      return bad ? 1 : 0;
    }
    if (cmd == "source") {
      const std::string m = arg(argc, argv, "--model", "");
      auto src = PleSource::open(m, std::atoi(arg(argc, argv, "--layer", "1")));
      std::printf("shards %d, rows %lld (%lld per shard, last %lld), weight_scale %.9g (bf16 0x%04x)\n", src->shard_count, (long long)src->rows,
                  (long long)src->rows_per_shard, (long long)src->shard_rows.back(), (double)src->scale, (unsigned)src->scale_bits);
      std::printf("shard_0 weight %s [%lld, %lld] in %s\n", src->w[0].dtype.c_str(), (long long)src->w[0].shape[0], (long long)src->w[0].shape[1],
                  src->w[0].file.c_str());
      std::printf("hash: mult %lld %lld %lld, sizes[0] %lld sizes[15] %lld, offsets[15] %lld\nidentity %s\n", (long long)src->mult[0],
                  (long long)src->mult[1], (long long)src->mult[2], (long long)src->sizes[0], (long long)src->sizes[15],
                  (long long)src->offsets[15], src->identity_hex().c_str());
      return 0;
    }
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ngram_sidecar_q4m: %s\n", e.what());
    return 2;
  }
}
