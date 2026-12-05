// CPU unit tests of the Qwen4 PLE n-gram offload (no CUDA, no GPU): format, builder round trip / resume / refusals, RowStore
// (corrupt page / row, short read, EIO, missing / truncated file, wrong identity, LRU eviction, concurrency, timeout, bounded shutdown) and
// the host hash against the Python reference fixture (tests/ngram_q4m/gen_hash_vectors_q4m.py). Run: tools/ngram_q4m/run_cpu_tests.sh
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <sstream>
#include <thread>

#include <nlohmann/json.hpp>

#include "engine_q4m/ngram_q4m/ple_sidecar.hpp"
#include "engine_q4m/ngram_q4m/row_store.hpp"

using namespace dgxi::ngram_q4m;
using nlohmann::json;

static int g_fail = 0, g_checks = 0;
#define CHECK(c)                                                                  \
  do {                                                                            \
    ++g_checks;                                                                   \
    if (!(c)) {                                                                   \
      ++g_fail;                                                                   \
      std::fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);         \
    }                                                                             \
  } while (0)
#define CHECK_THROWS(expr, KIND)                                                  \
  do {                                                                            \
    ++g_checks;                                                                   \
    bool ok_ = false;                                                             \
    try {                                                                         \
      expr;                                                                       \
    } catch (const RowStoreError& e_) {                                           \
      ok_ = e_.kind == RowStoreError::KIND;                                       \
      if (!ok_) std::fprintf(stderr, "  wrong kind: %s\n", e_.what());            \
    } catch (const std::exception& e_) {                                          \
      std::fprintf(stderr, "  wrong exception: %s\n", e_.what());                 \
    }                                                                             \
    if (!ok_) {                                                                   \
      ++g_fail;                                                                   \
      std::fprintf(stderr, "  FAIL %s:%d: expected %s from %s\n", __FILE__, __LINE__, #KIND, #expr); \
    }                                                                             \
  } while (0)

// ---------------------------------------------------------------- scratch dir and a synthetic checkpoint
static std::string g_tmp;
static std::string mkdtemp_dir() {
  const char* base = std::getenv("TMPDIR");
  std::string t = std::string(base && *base ? base : "/tmp") + "/ngram_test_XXXXXX";
  std::vector<char> b(t.begin(), t.end());
  b.push_back(0);
  if (!::mkdtemp(b.data())) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  return b.data();
}
static void rm_rf(const std::string& p) {
  struct stat st;
  if (::lstat(p.c_str(), &st) != 0) return;
  if (S_ISDIR(st.st_mode)) {
    if (DIR* d = ::opendir(p.c_str())) {
      while (dirent* e = ::readdir(d)) {
        const std::string n = e->d_name;
        if (n != "." && n != "..") rm_rf(p + "/" + n);
      }
      ::closedir(d);
    }
    ::rmdir(p.c_str());
  } else {
    ::unlink(p.c_str());
  }
}

struct Synth {
  std::string dir;
  int64_t R = 0, rps = 0;
  int nsh = 0;
  std::vector<uint8_t> w;  // the whole table: [R][128]
  float scale = 0.005126953125f;  // a BF16 value
  int64_t mult[3], sizes[16], offsets[16];
};

static void write_st(const std::string& path, const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& ts) {
  json h = json::object();
  uint64_t off = 0;
  for (auto& [name, dt, shape, data] : ts) {
    h[name] = {{"dtype", dt}, {"shape", shape}, {"data_offsets", {off, off + data.size()}}};
    off += data.size();
  }
  const std::string hs = h.dump();
  std::ofstream f(path, std::ios::binary);
  const uint64_t n = hs.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(hs.data(), (std::streamsize)hs.size());
  for (auto& t : ts) f.write(reinterpret_cast<const char*>(std::get<3>(t).data()), (std::streamsize)std::get<3>(t).size());
}

// R rows in nsh shards of rps rows, two safetensors files. bad_scale: the scale tensor has the wrong dtype (F32).
static Synth make_checkpoint(const std::string& dir, int64_t rps, int nsh, uint64_t seed, bool bad_scale = false) {
  Synth S;
  S.dir = dir;
  S.rps = rps;
  S.nsh = nsh;
  S.R = rps * nsh;
  std::mt19937_64 rng(seed);
  S.w.resize((size_t)S.R * 128);
  for (auto& b : S.w) b = (uint8_t)rng();
  for (int i = 0; i < 3; ++i) S.mult[i] = (int64_t)(rng() >> 2) | 1;
  int64_t off = 0;
  for (int h = 0; h < 16; ++h) {
    S.sizes[h] = S.R / 16 - 1;
    S.offsets[h] = off;
    off += S.sizes[h];
  }
  ::mkdir(dir.c_str(), 0755);
  const std::string pre = "model.language_model.layers.1.ple.ple_embedding.";
  json wm = json::object();
  using T = std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>;
  std::vector<T> f1, f2;
  for (int i = 0; i < nsh; ++i) {
    const std::string n = pre + "ngram_embedding.shard_" + std::to_string(i);
    std::vector<uint8_t> wv(S.w.begin() + i * rps * 128, S.w.begin() + (i + 1) * rps * 128);
    auto& f = i < nsh / 2 ? f1 : f2;
    const std::string file = i < nsh / 2 ? "model-00001.safetensors" : "model-00002.safetensors";
    f.push_back({n + ".weight", "F8_E4M3", {rps, 128}, wv});
    wm[n + ".weight"] = file;
  }
  auto bytes = [](const void* p, size_t n) { return std::vector<uint8_t>((const uint8_t*)p, (const uint8_t*)p + n); };
  uint32_t u;
  std::memcpy(&u, &S.scale, 4);
  const uint16_t sb = (uint16_t)(u >> 16);
  f2.push_back({pre + "layer_multipliers", "I64", {3}, bytes(S.mult, 24)});
  f2.push_back({pre + "ngram_heads_vocab_sizes", "I64", {16}, bytes(S.sizes, 128)});
  f2.push_back({pre + "ngram_heads_offsets", "I64", {16}, bytes(S.offsets, 128)});
  if (bad_scale) f2.push_back({pre + "ngram_embedding.weight_scale", "F32", {1}, bytes(&S.scale, 4)});
  else f2.push_back({pre + "ngram_embedding.weight_scale", "BF16", {1}, bytes(&sb, 2)});
  for (const char* k : {"layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets", "ngram_embedding.weight_scale"})
    wm[pre + k] = "model-00002.safetensors";
  write_st(dir + "/model-00001.safetensors", f1);
  write_st(dir + "/model-00002.safetensors", f2);
  std::ofstream(dir + "/model.safetensors.index.json") << json{{"weight_map", wm}}.dump();
  return S;
}

static std::vector<uint8_t> read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static std::string build(const Synth& S, const std::string& out, uint64_t stop_after = 0, uint64_t min_free = 0) {
  BuildOptions o;
  o.model_dir = S.dir;
  o.out_path = out;
  o.min_free_bytes = min_free;
  o.batch_pages = 7;
  o.stop_after_pages = stop_after;
  if (!build_sidecar(o)) return "stopped";
  return "";
}

static RowStoreOptions ropts(const std::string& path) {
  RowStoreOptions o;
  o.path = path;
  o.threads = 8;
  o.direct = false;  // tmpfs / macOS: the O_DIRECT path is exercised on the box (scripts/ngram_box_check.sh)
  o.lru_bytes = 16u << 20;
  return o;
}

static void check_row(const Synth& S, int64_t id, const uint8_t* rec) { CHECK(std::memcmp(rec, S.w.data() + id * 128, 128) == 0); }

// rewrites the page CRC of page `pg` of a sidecar file image (a test builds a damaged page whose page CRC is valid)
static void fix_page_crc(std::vector<uint8_t>& f, uint64_t pg) {
  uint8_t* page = f.data() + kHeaderBytes + pg * kPage;
  const uint32_t c = page_crc(pg, page);
  std::memcpy(page + kPageCrcOff, &c, 4);
}

// ---------------------------------------------------------------- tests
static void test_primitives() {
  CHECK(crc32c("123456789", 9) == 0xE3069283u);
  CHECK(crc32c("", 0) == 0);
  const char* a = "hello ";
  const char* b = "world";
  CHECK(crc32c(b, 5, crc32c(a, 6)) == crc32c("hello world", 11));
  std::vector<uint8_t> big(1000);
  for (size_t i = 0; i < big.size(); ++i) big[i] = (uint8_t)(i * 7);
  uint32_t part = 0;
  for (size_t i = 0; i < big.size(); i += 13) part = crc32c(big.data() + i, std::min<size_t>(13, big.size() - i), part);
  CHECK(part == crc32c(big.data(), big.size()));
  CHECK(sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  std::string m(1000, 'a');
  CHECK(sha256_hex(m.data(), m.size()) == "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3");
}

static void test_header() {
  SidecarHeader h;
  h.rows = 160003584;
  h.pages = pages_for_rows(h.rows);
  h.file_size = kHeaderBytes + h.pages * kPage;
  h.flags = kFlagComplete;
  h.scale = 0.5f;
  h.data_crc = 77;
  h.mult[0] = 5;
  for (int i = 0; i < kHeads; ++i) h.sizes[i] = 1000 + i;  // q10 H11: every head is validated (size > 0, inside the table)
  h.sizes[3] = 10000003;
  h.offsets[15] = 123;
  h.identity[7] = 9;
  uint8_t b[kHeaderBytes];
  header_encode(h, b);
  SidecarHeader d = header_decode(b);
  CHECK(d.rows == h.rows && d.pages == h.pages && d.scale == 0.5f && d.data_crc == 77 && d.mult[0] == 5 && d.sizes[3] == 10000003 &&
        d.offsets[15] == 123 && d.identity[7] == 9 && d.flags == kFlagComplete);
  CHECK(h.pages == 5161406);  // 160,003,584 rows / 31 = 5,161,406.0 (31 * 5,161,406 = 160,003,586: the last page holds 29 rows)
  CHECK((double)h.file_size / 1073741824.0 > 19.6 && (double)h.file_size / 1073741824.0 < 19.8);
  CHECK(kRowCrcOff == 3968 && kPageCrcOff == 4092);
  uint8_t bad[kHeaderBytes];
  std::memcpy(bad, b, sizeof(b));
  bad[100] ^= 1;
  bool thrown = false;
  try {
    header_decode(bad);
  } catch (const SidecarError&) {
    thrown = true;
  }
  CHECK(thrown);
  std::memcpy(bad, b, sizeof(b));
  bad[0] = 'X';
  thrown = false;
  try {
    header_decode(bad);
  } catch (const SidecarError&) {
    thrown = true;
  }
  CHECK(thrown);
  // a sidecar with a foreign magic (DGXPLES1) is refused with a clear message, not misread
  std::memcpy(bad, b, sizeof(b));
  std::memcpy(bad, "DGXPLES1", 8);
  thrown = false;
  try {
    header_decode(bad);
  } catch (const SidecarError& e) {
    thrown = std::string(e.what()).find("not a Qwen4 PLE sidecar") != std::string::npos;
  }
  CHECK(thrown);
  std::memcpy(bad, b, sizeof(b));
  bad[8] = 2;  // version
  uint32_t c = crc32c(bad, kHeaderBytes - 4);
  std::memcpy(bad + kHeaderBytes - 4, &c, 4);
  thrown = false;
  try {
    header_decode(bad);
  } catch (const SidecarError& e) {
    thrown = std::string(e.what()).find("version") != std::string::npos;
  }
  CHECK(thrown);
  // q10 H11: hostile (but CRC-valid) headers are refused, never wrapped around
  auto refuses = [&](const SidecarHeader& hh, const char* what) {
    uint8_t hb2[kHeaderBytes];
    header_encode(hh, hb2);
    bool t = false;
    try {
      header_decode(hb2);
    } catch (const SidecarError&) {
      t = true;
    }
    if (!t) std::fprintf(stderr, "header not refused: %s\n", what);
    CHECK(t);
  };
  {
    SidecarHeader x = h;
    x.pages = (1ULL << 52) + 1;  // data_offset + pages * 4096 wraps
    x.rows = x.pages * 31;
    x.file_size = x.data_offset + x.pages * kPage;
    refuses(x, "pages 2^52+1");
    x = h;
    x.rows = UINT64_MAX - 5;  // pages_for_rows(rows) used to wrap
    refuses(x, "rows near UINT64_MAX");
    x = h;
    x.scale = std::nanf("");
    refuses(x, "scale NaN");
    x = h;
    x.scale = 0.f;
    refuses(x, "scale 0");
    x = h;
    x.sizes[5] = 0;
    refuses(x, "size 0");
    x = h;
    x.offsets[2] = -1;
    refuses(x, "negative offset");
    x = h;
    x.offsets[7] = (int64_t)h.rows;  // head 7 lies beyond the table
    refuses(x, "offset beyond the table");
  }
  CHECK(pages_for_rows(UINT64_MAX) == UINT64_MAX / 31 + 1);
  // a page: 31 rows, row CRCs bound to the row id, the page CRC bound to the page index
  uint8_t rows[31 * 128], pg[kPage];
  for (size_t i = 0; i < sizeof(rows); ++i) rows[i] = (uint8_t)(i * 5 + 1);
  page_encode(7, rows, 31, pg);
  CHECK(page_verify(7, pg) && !page_verify(8, pg));
  for (uint64_t r = 7 * 31; r < 8 * 31; ++r) CHECK(row_verify(r, pg));
  CHECK(std::memcmp(pg, rows, sizeof(rows)) == 0);
  uint8_t pg2[kPage];
  std::memcpy(pg2, pg, kPage);
  pg2[3 * 128 + 5] ^= 1;
  CHECK(!page_verify(7, pg2));
  CHECK(!row_verify(7 * 31 + 3, pg2));  // the row CRC of that slot fails too
  CHECK(row_verify(7 * 31 + 4, pg2));   // the others still match their own CRC
  // short last page: unused slots and their CRC entries are zero
  page_encode(2, rows, 5, pg2);
  bool zero = true;
  for (size_t i = 5 * 128; i < kRowCrcOff; ++i) zero = zero && pg2[i] == 0;
  for (size_t i = kRowCrcOff + 5 * 4; i < kPageCrcOff; ++i) zero = zero && pg2[i] == 0;
  CHECK(zero && page_verify(2, pg2));
}

// literal port of Engine::pf_ple's segment bookkeeping (csrc/engine_q4m/pf_q4m_driver.cpp), written independently of hash_ids
static std::vector<int64_t> ref_ids(const std::vector<int32_t>& toks, int64_t c0, int64_t c1, int64_t eos, const int64_t* mult, const int64_t* sizes,
                                    const int64_t* offsets) {
  const int T = (int)toks.size(), n = T + 2;
  std::vector<int64_t> full(n), seg(n);
  full[0] = c0;
  full[1] = c1;
  for (int i = 0; i < T; ++i) full[2 + i] = toks[i];
  int64_t last = -1;
  for (int i = 0; i < n; ++i) {
    seg[i] = last + 1;
    if (full[i] == eos) last = i;
  }
  auto pymod = [](int64_t a, int64_t m) {
    int64_t r = a % m;
    return r < 0 ? r + m : r;
  };
  std::vector<int64_t> gid((size_t)T * 16);
  for (int i = 2; i < n; ++i) {
    int64_t sh[3];
    for (int s = 0; s < 3; ++s) sh[s] = (i - s >= 0 && (i - seg[i]) >= s) ? full[i - s] : eos;
    for (int ng = 2; ng <= 3; ++ng) {
      uint64_t mixed = (uint64_t)sh[0] * (uint64_t)mult[0];
      for (int j = 1; j < ng; ++j) mixed ^= (uint64_t)sh[j] * (uint64_t)mult[j];
      for (int j = 0; j < 8; ++j) {
        const int hd = (ng - 2) * 8 + j;
        gid[(size_t)(i - 2) * 16 + hd] = pymod((int64_t)mixed, sizes[hd]) + offsets[hd];
      }
    }
  }
  return gid;
}

static void test_hash_vectors() {
  // (1) fixture from the pure-Python port of the vLLM kernel with the real Qwen4 multipliers / head layout
  // review 2 (gap 8): DGXI_SOURCE_DIR_OVERRIDE (environment) wins over the compile-time path, so a tree mounted elsewhere than it was configured finds the fixture
  const char* ovr = std::getenv("DGXI_SOURCE_DIR_OVERRIDE");
  const std::string p = std::string(ovr && *ovr ? ovr : DGXI_SOURCE_DIR) + "/tests/ngram_q4m/hash_vectors_q4m.json";
  std::ifstream f(p);
  CHECK(f.good());
  if (f) {
    const json j = json::parse(f);
    int64_t mult[3], sizes[16], offsets[16];
    for (int i = 0; i < 3; ++i) mult[i] = j["mult"][i].get<int64_t>();
    for (int i = 0; i < 16; ++i) {
      sizes[i] = j["sizes"][i].get<int64_t>();
      offsets[i] = j["offsets"][i].get<int64_t>();
    }
    const int64_t eos = j["eos"].get<int64_t>();
    CHECK(j["padded_rows"].get<int64_t>() == 160003584);
    size_t n = 0, bad = 0;
    for (const auto& c : j["cases"]) {
      std::vector<int32_t> toks;
      for (auto& t : c["toks"]) toks.push_back(t.get<int32_t>());
      int64_t ctx[2] = {c["ctx"][0].get<int64_t>(), c["ctx"][1].get<int64_t>()};
      std::vector<int64_t> out(toks.size() * 16);
      hash_ids(toks.data(), (int)toks.size(), ctx, eos, mult, sizes, offsets, out.data());
      for (size_t t = 0; t < toks.size(); ++t)
        for (int h = 0; h < 16; ++h) {
          ++n;
          if (out[t * 16 + h] != c["ids"][t][h].get<int64_t>()) ++bad;
        }
      if (toks.size() >= 2) {  // chunked == whole (ctx carries over)
        int64_t c2[2] = {c["ctx"][0].get<int64_t>(), c["ctx"][1].get<int64_t>()};
        std::vector<int64_t> o2(toks.size() * 16);
        const int k = (int)toks.size() / 2;
        hash_ids(toks.data(), k, c2, eos, mult, sizes, offsets, o2.data());
        hash_ids(toks.data() + k, (int)toks.size() - k, c2, eos, mult, sizes, offsets, o2.data() + (size_t)k * 16);
        CHECK(o2 == out);
        CHECK(c2[0] == ctx[0] && c2[1] == ctx[1]);
      }
    }
    CHECK(n > 1000);
    CHECK(bad == 0);
    std::printf("  hash: %zu ids compared with the Python port of the vLLM kernel, %zu differ\n", n, bad);
  }
  // (2) random streams with many EOS against the engine's own segment logic (host reference path)
  const int64_t eos = 248044, mult[3] = {23703573157769, 20109073645365, 8052911324071};
  int64_t sizes[16], offsets[16], off = 0;
  for (int h = 0; h < 16; ++h) {
    sizes[h] = 10000019 + 12 * h;
    offsets[h] = off;
    off += sizes[h];
  }
  std::mt19937_64 rng(5);
  size_t cmp = 0;
  for (int it = 0; it < 400; ++it) {
    const int T = 1 + (int)(rng() % 40);
    std::vector<int32_t> toks(T);
    for (auto& t : toks) t = (rng() % 4 == 0) ? (int32_t)eos : (int32_t)(rng() % 248320);
    int64_t c[2];
    for (int k = 0; k < 2; ++k) c[k] = (rng() % 3 == 0) ? eos : (int64_t)(rng() % 248320);
    const std::vector<int64_t> want = ref_ids(toks, c[0], c[1], eos, mult, sizes, offsets);
    int64_t ctx[2] = {c[0], c[1]};
    std::vector<int64_t> got((size_t)T * 16);
    hash_ids(toks.data(), T, ctx, eos, mult, sizes, offsets, got.data());
    CHECK(got == want);
    ++cmp;
  }
  std::printf("  hash: %zu random EOS-heavy streams equal to the engine's segment logic\n", cmp);
}

static void test_build_roundtrip() {
  const Synth S = make_checkpoint(g_tmp + "/ckpt", 750, 4, 1);  // 3000 rows, 97 pages (the last page has 24 rows)
  const std::string out = g_tmp + "/rt.sidecar";
  CHECK(build(S, out) == "");
  SidecarHeader h = read_sidecar_header(out);
  CHECK(h.rows == 3000 && h.pages == 97 && h.scale == S.scale && h.shard_count == 4 && h.rows_per_shard == 750);
  CHECK(std::memcmp(h.mult, S.mult, 24) == 0 && std::memcmp(h.sizes, S.sizes, 128) == 0 && std::memcmp(h.offsets, S.offsets, 128) == 0);
  struct stat st;
  CHECK(::stat(out.c_str(), &st) == 0 && (uint64_t)st.st_size == kHeaderBytes + 97 * kPage);
  CHECK(::stat((out + ".tmp").c_str(), &st) != 0);  // renamed
  CHECK(::stat((out + ".tmp.progress").c_str(), &st) != 0);
  // verify (full, with the source)
  VerifyOptions vo;
  vo.path = out;
  vo.model_dir = S.dir;
  VerifyResult r = verify_sidecar(vo);
  CHECK(r.ok() && r.rows_checked == 3000);
  vo.sample_rows = 500;
  r = verify_sidecar(vo);
  CHECK(r.ok() && r.rows_checked == 500);
  // the unused slots of the last page (24 rows) and their CRC entries are zero; every page has a valid page CRC
  std::vector<uint8_t> f = read_file(out);
  bool zero = true;
  {
    const uint8_t* last = f.data() + 4096 + 96 * 4096;
    for (size_t k = 24 * 128; k < kRowCrcOff; ++k) zero = zero && last[k] == 0;
    for (size_t k = kRowCrcOff + 24 * 4; k < kPageCrcOff; ++k) zero = zero && last[k] == 0;
  }
  CHECK(zero);
  for (uint64_t pg = 0; pg < 97; ++pg) CHECK(page_verify(pg, f.data() + 4096 + pg * 4096));
  // building again is a no-op for the same checkpoint
  const auto m0 = st.st_mtime;
  CHECK(build(S, out) == "");
  CHECK(::stat(out.c_str(), &st) == 0 && st.st_mtime == m0);
  // verify catches a flipped byte, with and without the source
  {
    const std::string bad = g_tmp + "/bad.sidecar";
    std::vector<uint8_t> g = f;
    g[4096 + 5 * 4096 + 3 * 128 + 17] ^= 0x40;  // page 5, slot 3 = row 5*31+3 = 158
    std::ofstream(bad, std::ios::binary).write((const char*)g.data(), (std::streamsize)g.size());
    VerifyOptions v2;
    v2.path = bad;
    VerifyResult rr = verify_sidecar(v2);
    CHECK(!rr.ok() && rr.crc_errors == 2 && !rr.file_crc_ok);  // the page CRC and the row CRC
    bool saw_page = false, saw_row = false;
    for (auto& e : rr.errors) {
      saw_page = saw_page || e.find("page 5") != std::string::npos;
      saw_row = saw_row || e.find("row 158") != std::string::npos;
    }
    CHECK(saw_page && saw_row);
    // with the source: the byte difference is reported as well
    v2.model_dir = S.dir;
    v2.skip_identity = true;
    rr = verify_sidecar(v2);
    CHECK(!rr.ok() && rr.source_mismatches == 1);
  }
  // a different checkpoint is detected
  {
    const Synth S2 = make_checkpoint(g_tmp + "/ckpt2", 750, 4, 2);
    VerifyOptions v3;
    v3.path = out;
    v3.model_dir = S2.dir;
    VerifyResult rr = verify_sidecar(v3);
    CHECK(!rr.ok() && !rr.identity_ok);
  }
}

static void test_build_refusals_and_resume() {
  const Synth S = make_checkpoint(g_tmp + "/ckpt_r", 1000, 4, 3);  // 4000 rows, 130 pages
  // inside the model directory
  bool thrown = false;
  try {
    build(S, S.dir + "/x.sidecar");
  } catch (const SidecarError& e) {
    thrown = std::string(e.what()).find("inside the model directory") != std::string::npos;
  }
  CHECK(thrown);
  // missing output directory
  thrown = false;
  try {
    build(S, g_tmp + "/nonexistent/x.sidecar");
  } catch (const SidecarError&) {
    thrown = true;
  }
  CHECK(thrown);
  // not enough free space (margin larger than any disk)
  thrown = false;
  try {
    build(S, g_tmp + "/full.sidecar", 0, (uint64_t)1 << 60);
  } catch (const SidecarError& e) {
    thrown = std::string(e.what()).find("not enough free space") != std::string::npos;
  }
  CHECK(thrown);
  struct stat st;
  CHECK(::stat((g_tmp + "/full.sidecar").c_str(), &st) != 0);
  CHECK(::stat((g_tmp + "/full.sidecar.tmp").c_str(), &st) != 0);  // nothing left behind
  // a scale tensor that is not a BF16 scalar is refused with a clear message
  const Synth C = make_checkpoint(g_tmp + "/ckpt_csf", 100, 2, 4, true);
  thrown = false;
  try {
    build(C, g_tmp + "/csf.sidecar");
  } catch (const SidecarError& e) {
    thrown = std::string(e.what()).find("not a BF16 scalar") != std::string::npos;
  }
  CHECK(thrown);
  CHECK(::stat((g_tmp + "/csf.sidecar").c_str(), &st) != 0 && ::stat((g_tmp + "/csf.sidecar.tmp").c_str(), &st) != 0);
  // resume: stop after 20 pages, continue, compare with an uninterrupted build
  const std::string a = g_tmp + "/res.sidecar", b = g_tmp + "/clean.sidecar";
  CHECK(build(S, a, 20) == "stopped");
  CHECK(::stat((a + ".tmp").c_str(), &st) == 0 && ::stat(a.c_str(), &st) != 0);
  // garbage past the synced point must be discarded by the resume
  {
    int fd = ::open((a + ".tmp").c_str(), O_WRONLY | O_APPEND);
    const char junk[100] = {1};
    CHECK(::write(fd, junk, sizeof(junk)) == 100);
    ::close(fd);
  }
  CHECK(build(S, a) == "");
  CHECK(build(S, b) == "");
  CHECK(read_file(a) == read_file(b));
  // a progress file of another checkpoint is not used
  const Synth S2 = make_checkpoint(g_tmp + "/ckpt_r2", 1000, 4, 5);
  const std::string c = g_tmp + "/res2.sidecar";
  CHECK(build(S, c, 14) == "stopped");
  CHECK(build(S2, c) == "");
  VerifyOptions vo;
  vo.path = c;
  vo.model_dir = S2.dir;
  CHECK(verify_sidecar(vo).ok());
}

static void test_rowstore_basic() {
  const Synth S = make_checkpoint(g_tmp + "/ckpt_s", 750, 4, 6);
  const std::string path = g_tmp + "/s.sidecar";
  CHECK(build(S, path) == "");
  RowStoreOptions o = ropts(path);
  RowStore rs(o);
  CHECK(rs.rows() == 3000);
  std::mt19937_64 rng(9);
  std::vector<int64_t> ids(300);
  for (auto& x : ids) x = (int64_t)(rng() % 3000);
  ids[10] = ids[20] = ids[30] = ids[0];  // duplicates
  std::vector<uint8_t> out(ids.size() * 128);
  rs.fetch(ids.data(), ids.size(), out.data());
  for (size_t i = 0; i < ids.size(); ++i) check_row(S, ids[i], out.data() + i * 128);
  RowStoreStats st = rs.stats();
  CHECK(st.rows_requested == 300 && st.rows_unique <= 300 - 3 && st.reads == st.rows_unique && st.lru_hits == 0);
  // the second fetch is all hits, no reads
  rs.fetch(ids.data(), ids.size(), out.data());
  for (size_t i = 0; i < ids.size(); ++i) check_row(S, ids[i], out.data() + i * 128);
  RowStoreStats st2 = rs.stats();
  CHECK(st2.reads == st.reads && st2.lru_hits == st.rows_unique);
  // strided destination (the engine writes into a staging buffer with its own stride)
  std::vector<uint8_t> out2(ids.size() * 160, 0xEE);
  rs.fetch(ids.data(), 40, out2.data(), 160);
  for (size_t i = 0; i < 40; ++i) check_row(S, ids[i], out2.data() + i * 160);
  CHECK(out2[130] == 0xEE && out2[159] == 0xEE);  // bytes between records untouched
  // range errors
  int64_t bad[2] = {5, 3000};
  CHECK_THROWS(rs.fetch(bad, 2, out.data()), Range);
  bad[1] = -1;
  CHECK_THROWS(rs.fetch(bad, 2, out.data()), Range);
  // prefetch then fetch: no read after the prefetch finished
  std::vector<int64_t> pf = {2999, 2998, 2997, 1500, 1501};
  rs.prefetch(pf.data(), pf.size());
  for (int i = 0; i < 200 && rs.stats().reads < st2.reads + 5; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const uint64_t r0 = rs.stats().reads;
  rs.fetch(pf.data(), pf.size(), out.data());
  for (size_t i = 0; i < pf.size(); ++i) check_row(S, pf[i], out.data() + i * 128);
  CHECK(rs.stats().reads == r0);
  // every row, including the last (partial) page
  std::vector<int64_t> all(3000);
  for (int i = 0; i < 3000; ++i) all[i] = i;
  std::vector<uint8_t> big(3000 * 128);
  rs.fetch(all.data(), all.size(), big.data());
  for (int i = 0; i < 3000; ++i) check_row(S, i, big.data() + (size_t)i * 128);
  CHECK(rs.host_bytes() > 0);
}

static void test_rowstore_errors() {
  const Synth S = make_checkpoint(g_tmp + "/ckpt_e", 750, 4, 7);
  const std::string path = g_tmp + "/e.sidecar";
  CHECK(build(S, path) == "");
  std::vector<uint8_t> ok_ids_out(128);
  // corrupt data byte: the page CRC fails, so every row of that page fails (nothing in a damaged page is trusted), with the requested row id in
  // the message; rows of other pages still read correctly; a failed row is not cached
  {
    std::vector<uint8_t> f = read_file(path);
    f[4096 + 10 * 4096 + 5 * 128 + 40] ^= 0x01;  // page 10, slot 5 = row 10*31+5 = 315
    const std::string bad = g_tmp + "/e_bad.sidecar";
    std::ofstream(bad, std::ios::binary).write((const char*)f.data(), (std::streamsize)f.size());
    RowStore rs(ropts(bad));
    int64_t id = 315;
    bool thrown = false;
    try {
      rs.fetch(&id, 1, ok_ids_out.data());
    } catch (const RowStoreError& e) {
      thrown = e.kind == RowStoreError::Crc && e.row == 315 && std::string(e.what()).find("row 315") != std::string::npos;
    }
    CHECK(thrown);
    int64_t mixed[3] = {314, 315, 316};  // the same page
    std::vector<uint8_t> o3(3 * 128);
    CHECK_THROWS(rs.fetch(mixed, 3, o3.data()), Crc);
    int64_t good[2] = {9 * 31 + 30, 11 * 31};  // neighbouring pages are fine
    rs.fetch(good, 2, o3.data());
    check_row(S, good[0], o3.data());
    check_row(S, good[1], o3.data() + 128);
    CHECK_THROWS(rs.fetch(&id, 1, ok_ids_out.data()), Crc);
    CHECK(rs.stats().err_crc >= 3);
  }
  // a page with a valid page CRC but a wrong row CRC (a damaged writer): the row CRC catches it, the page's other rows read fine
  {
    std::vector<uint8_t> f = read_file(path);
    f[4096 + 12 * 4096 + 4 * 128 + 1] ^= 0x20;  // page 12 slot 4 = row 376
    fix_page_crc(f, 12);
    const std::string bad = g_tmp + "/e_rowcrc.sidecar";
    std::ofstream(bad, std::ios::binary).write((const char*)f.data(), (std::streamsize)f.size());
    RowStore rs(ropts(bad));
    int64_t id = 12 * 31 + 4;
    CHECK_THROWS(rs.fetch(&id, 1, ok_ids_out.data()), Crc);
    id = 12 * 31 + 5;
    rs.fetch(&id, 1, ok_ids_out.data());
    check_row(S, id, ok_ids_out.data());
  }
  // slots swapped inside a page, and a page copied to another place: both fail (the page CRC binds the page index, the row CRC the id)
  {
    std::vector<uint8_t> f = read_file(path);
    std::swap_ranges(f.begin() + 4096 + 2 * 128, f.begin() + 4096 + 3 * 128, f.begin() + 4096 + 7 * 128);  // slots 2 and 7 of page 0
    const std::string bad = g_tmp + "/e_swap.sidecar";
    std::ofstream(bad, std::ios::binary).write((const char*)f.data(), (std::streamsize)f.size());
    RowStore rs(ropts(bad));
    int64_t id = 2;
    CHECK_THROWS(rs.fetch(&id, 1, ok_ids_out.data()), Crc);
    f = read_file(path);
    std::memcpy(f.data() + 4096 + 4 * 4096, f.data() + 4096 + 3 * 4096, 4096);  // page 3 written over page 4
    const std::string bad2 = g_tmp + "/e_moved.sidecar";
    std::ofstream(bad2, std::ios::binary).write((const char*)f.data(), (std::streamsize)f.size());
    RowStore rs2(ropts(bad2));
    id = 4 * 31 + 1;
    CHECK_THROWS(rs2.fetch(&id, 1, ok_ids_out.data()), Crc);
    id = 3 * 31 + 1;
    rs2.fetch(&id, 1, ok_ids_out.data());
    check_row(S, id, ok_ids_out.data());
  }
  // missing file, truncated file, header damage, wrong identity, not a sidecar
  {
    RowStoreOptions o = ropts(g_tmp + "/does_not_exist.sidecar");
    CHECK_THROWS(RowStore rs(o), Open);
    std::vector<uint8_t> f = read_file(path);
    f.resize(f.size() - 4096 * 3);
    std::ofstream(g_tmp + "/e_trunc.sidecar", std::ios::binary).write((const char*)f.data(), (std::streamsize)f.size());
    CHECK_THROWS(RowStore rs(ropts(g_tmp + "/e_trunc.sidecar")), Open);
    f = read_file(path);
    f[200] ^= 1;
    std::ofstream(g_tmp + "/e_hdr.sidecar", std::ios::binary).write((const char*)f.data(), (std::streamsize)f.size());
    CHECK_THROWS(RowStore rs(ropts(g_tmp + "/e_hdr.sidecar")), Open);
    std::ofstream(g_tmp + "/e_junk.sidecar", std::ios::binary) << std::string(10000, 'x');
    CHECK_THROWS(RowStore rs(ropts(g_tmp + "/e_junk.sidecar")), Open);
    RowStoreOptions oi = ropts(path);
    oi.expect_identity_hex = std::string(64, '0');
    CHECK_THROWS(RowStore rs(oi), Open);
    auto src = PleSource::open(S.dir, 1);
    oi.expect_identity_hex = src->identity_hex();
    RowStore rs(oi);  // the right identity opens
    CHECK(rs.rows() == 3000);
    RowStoreOptions ot = ropts(path);
    ot.threads = 0;
    CHECK_THROWS(RowStore rs2(ot), Open);
  }
  // a short read (file shrinks under the reader: pread returns fewer bytes, then EOF)
  {
    RowStoreOptions o = ropts(path);
    // pages 0..2 and 4+ read normally; the first call at page 3 returns 1000 bytes, the next one EOF
    std::atomic<int> calls{0};
    o.pread_fn = [&calls](int fd, void* b, size_t n, int64_t off) -> ssize_t {
      if (off >= (int64_t)(4096 + 3 * 4096) && off < (int64_t)(4096 + 4 * 4096)) {
        if (calls++ % 2 == 0) return ::pread(fd, b, std::min<size_t>(n, 1000), (off_t)off);
        return 0;  // EOF after a partial read
      }
      return ::pread(fd, b, n, (off_t)off);
    };
    RowStore rs(o);
    int64_t id = 3 * 31;  // page 3
    bool thrown = false;
    try {
      rs.fetch(&id, 1, ok_ids_out.data());
    } catch (const RowStoreError& e) {
      thrown = e.kind == RowStoreError::ShortRead && std::string(e.what()).find("short read") != std::string::npos;
    }
    CHECK(thrown);
    id = 0;  // other pages are fine
    rs.fetch(&id, 1, ok_ids_out.data());
    check_row(S, 0, ok_ids_out.data());
    CHECK(rs.stats().err_short == 1);
  }
  // a partial read that completes on the next call is accepted (pread may return less)
  {
    RowStoreOptions o = ropts(path);
    o.pread_fn = [](int fd, void* b, size_t n, int64_t off) -> ssize_t {
      return ::pread(fd, b, std::min<size_t>(n, 777), (off_t)off);
    };
    RowStore rs(o);
    int64_t id = 1234;
    rs.fetch(&id, 1, ok_ids_out.data());
    check_row(S, 1234, ok_ids_out.data());
  }
  // EIO and EINTR
  {
    RowStoreOptions o = ropts(path);
    std::atomic<int> intr{0};
    o.pread_fn = [&intr](int fd, void* b, size_t n, int64_t off) -> ssize_t {
      if (off >= (int64_t)(4096 + 10 * 4096) && off < (int64_t)(4096 + 11 * 4096)) {
        errno = EIO;
        return -1;
      }
      if (intr++ == 0) {
        errno = EINTR;
        return -1;
      }
      return ::pread(fd, b, n, (off_t)off);
    };
    RowStore rs(o);
    int64_t id = 5;
    rs.fetch(&id, 1, ok_ids_out.data());  // survives the EINTR
    check_row(S, 5, ok_ids_out.data());
    id = 10 * 31 + 1;
    bool thrown = false;
    try {
      rs.fetch(&id, 1, ok_ids_out.data());
    } catch (const RowStoreError& e) {
      thrown = e.kind == RowStoreError::Io && std::string(e.what()).find("Input/output error") != std::string::npos;
    }
    CHECK(thrown);
    CHECK(rs.stats().err_io == 1);
    // a batch where one of many rows fails fails as a whole, never half-filled silently
    std::vector<int64_t> ids;
    for (int i = 0; i < 100; ++i) ids.push_back(i * 7 % 3000);
    ids.push_back(10 * 31 + 2);
    std::vector<uint8_t> out(ids.size() * 128);
    CHECK_THROWS(rs.fetch(ids.data(), ids.size(), out.data()), Io);
  }
  // timeout: a stalled disk fails the request instead of hanging the worker
  {
    RowStoreOptions o = ropts(path);
    o.timeout_ms = 100;
    o.pread_fn = [](int fd, void* b, size_t n, int64_t off) -> ssize_t {
      std::this_thread::sleep_for(std::chrono::milliseconds(600));
      return ::pread(fd, b, n, (off_t)off);
    };
    auto t0 = std::chrono::steady_clock::now();
    {
      RowStore rs(o);
      int64_t id = 77;
      CHECK_THROWS(rs.fetch(&id, 1, ok_ids_out.data()), Timeout);
      CHECK(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 0.5);
      std::this_thread::sleep_for(std::chrono::milliseconds(800));  // the read completes later; the row is then cached
      rs.fetch(&id, 1, ok_ids_out.data());
      check_row(S, 77, ok_ids_out.data());
    }
  }
}

static void test_lru() {
  const Synth S = make_checkpoint(g_tmp + "/ckpt_l", 1500, 4, 8);  // 6000 rows
  const std::string path = g_tmp + "/l.sidecar";
  CHECK(build(S, path) == "");
  RowStoreOptions o = ropts(path);
  o.lru_bytes = 1;  // the minimum: 1024 rows
  RowStore rs(o);
  CHECK(rs.lru_capacity_rows() == 1024);
  std::vector<int64_t> ids(2500);
  for (int i = 0; i < 2500; ++i) ids[i] = i;
  std::vector<uint8_t> out(ids.size() * 128);
  rs.fetch(ids.data(), ids.size(), out.data());
  for (int i = 0; i < 2500; ++i) check_row(S, i, out.data() + (size_t)i * 128);
  RowStoreStats st = rs.stats();
  CHECK(st.evictions >= 2500 - 1024);
  CHECK(st.lru_rows == 1024);
  // some of the 1024 most recently inserted rows hit, evicted ones are read again
  const uint64_t reads0 = st.reads;
  std::vector<int64_t> few = {0, 1, 2, 3};  // evicted
  rs.fetch(few.data(), few.size(), out.data());
  CHECK(rs.stats().reads == reads0 + 4);
  for (int i = 0; i < 4; ++i) check_row(S, i, out.data() + (size_t)i * 128);
  rs.fetch(few.data(), few.size(), out.data());  // now cached
  CHECK(rs.stats().reads == reads0 + 4);
  // recency: touch row 0 repeatedly while inserting others; it must survive
  for (int round = 0; round < 5; ++round) {
    std::vector<int64_t> more;
    for (int i = 0; i < 600; ++i) more.push_back(3000 + round * 600 + i);
    more.push_back(0);
    std::vector<uint8_t> o2(more.size() * 128);
    rs.fetch(more.data(), more.size(), o2.data());
  }
  const uint64_t r1 = rs.stats().reads;
  int64_t z = 0;
  rs.fetch(&z, 1, out.data());
  CHECK(rs.stats().reads == r1);  // row 0 stayed (it was the most recent in every round)
  rs.clear_lru();
  CHECK(rs.stats().lru_rows == 0);
  rs.fetch(&z, 1, out.data());
  check_row(S, 0, out.data());
}

static void test_concurrency() {
  const Synth S = make_checkpoint(g_tmp + "/ckpt_c", 2000, 4, 10);  // 8000 rows
  const std::string path = g_tmp + "/c.sidecar";
  CHECK(build(S, path) == "");
  RowStoreOptions o = ropts(path);
  o.threads = 16;
  o.lru_bytes = 1;  // constant eviction while 12 threads fetch / prefetch overlapping random sets
  RowStore rs(o);
  std::atomic<int> bad{0}, errs{0};
  std::vector<std::thread> th;
  for (int t = 0; t < 12; ++t)
    th.emplace_back([&, t] {
      std::mt19937_64 rng(100 + t);
      std::vector<uint8_t> out;
      for (int it = 0; it < 150; ++it) {
        const size_t n = 1 + rng() % 400;
        std::vector<int64_t> ids(n);
        for (auto& x : ids) x = (int64_t)(rng() % 8000);
        if (it % 3 == 0) {  // prefetch a set, then fetch an overlapping one
          std::vector<int64_t> p(200);
          for (auto& x : p) x = (int64_t)(rng() % 8000);
          rs.prefetch(p.data(), p.size());
          for (size_t i = 0; i < n / 2 && i < p.size(); ++i) ids[i] = p[i];
        }
        out.assign(n * 128, 0);
        try {
          rs.fetch(ids.data(), n, out.data());
        } catch (const std::exception&) {
          ++errs;
          continue;
        }
        for (size_t i = 0; i < n; ++i)
          if (std::memcmp(out.data() + i * 128, S.w.data() + ids[i] * 128, 128)) ++bad;
      }
    });
  for (auto& t : th) t.join();
  CHECK(bad == 0);
  CHECK(errs == 0);
  RowStoreStats st = rs.stats();
  CHECK(st.reads > 0 && st.lru_hits > 0);
  std::printf("  concurrency: %llu fetches, %llu reads, %llu hits, %llu joined, %llu evictions\n", (unsigned long long)st.fetches,
              (unsigned long long)st.reads, (unsigned long long)st.lru_hits, (unsigned long long)st.joined, (unsigned long long)st.evictions);
  // destruction with prefetches still queued must not hang or crash
  {
    RowStore r2(o);
    std::vector<int64_t> p(5000);
    for (int i = 0; i < 5000; ++i) p[i] = i;
    r2.prefetch(p.data(), p.size());
  }
}


// F13/F16: the hardware and the table CRC agree on every length / alignment / chaining
static void test_crc_paths() {
  std::printf("  crc32c hardware path compiled in: %s\n", crc32c_has_hw() ? "yes" : "no (the table is the only path here)");
  CHECK(crc32c_sw("123456789", 9) == 0xE3069283u);
  std::mt19937_64 rng(7);
  std::vector<uint8_t> buf(5000);
  for (auto& b : buf) b = (uint8_t)rng();
  size_t cmp = 0;
  for (size_t off = 0; off < 9; ++off)
    for (size_t n = 0; n < 700; ++n) {
      const uint32_t seed = (uint32_t)rng();
      CHECK(crc32c(buf.data() + off, n, seed) == crc32c_sw(buf.data() + off, n, seed));
      ++cmp;
    }
  CHECK(crc32c(buf.data(), buf.size()) == crc32c_sw(buf.data(), buf.size()));
  uint32_t a = 0, b2 = 0;  // chained pieces of random sizes through both
  for (size_t i = 0; i < buf.size();) {
    const size_t k = std::min<size_t>(1 + rng() % 97, buf.size() - i);
    a = crc32c(buf.data() + i, k, a);
    b2 = crc32c_sw(buf.data() + i, k, b2);
    i += k;
  }
  CHECK(a == b2 && a == crc32c_sw(buf.data(), buf.size()));
  for (uint64_t row : {0ull, 1ull, 160003583ull}) {
    uint8_t d[kRowBytes];
    for (auto& x : d) x = (uint8_t)rng();
    uint8_t id[8];
    std::memcpy(id, &row, 8);
    CHECK(row_crc(row, d) == crc32c_sw(d, kRowBytes, crc32c_sw(id, 8)));
  }
  {  // a whole page through the hardware and the table path
    uint8_t pgb[kPage];
    for (auto& x : pgb) x = (uint8_t)rng();
    uint8_t id[8];
    const uint64_t pg = 5161405;
    std::memcpy(id, &pg, 8);
    CHECK(page_crc(pg, pgb) == crc32c_sw(pgb, kPageCrcOff, crc32c_sw(id, 8)));
  }
  std::printf("  crc32c: %zu (offset, length) cases compared\n", cmp);
}

// F8 / F13: identity changes with the file sizes and sampled pages; the engine's gate (verified flag), stamp, the build lock
static void test_identity_verified_lock() {
  const Synth S = make_checkpoint(g_tmp + "/ckpt_v", 750, 4, 21);
  std::string id1, id2;
  {
    auto src = PleSource::open(S.dir, 1);
    id1 = src->identity_hex();
  }
  // append one byte to a shard file: the file size is part of the identity (the data offsets stay valid)
  {
    const Synth T = make_checkpoint(g_tmp + "/ckpt_v2", 750, 4, 21);
    CHECK(PleSource::open(T.dir, 1)->identity_hex() == id1);  // same content, same identity
    int fd = ::open((T.dir + "/model-00001.safetensors").c_str(), O_WRONLY | O_APPEND);
    CHECK(::write(fd, "x", 1) == 1);
    ::close(fd);
    id2 = PleSource::open(T.dir, 1)->identity_hex();
    CHECK(id2 != id1);
  }
  // a flipped byte in the first page of a plane changes it too
  {
    const Synth T = make_checkpoint(g_tmp + "/ckpt_v3", 750, 4, 21);
    auto src = PleSource::open(T.dir, 1);
    const TensorLoc& w0 = src->w[0];
    int fd = ::open((T.dir + "/" + w0.file).c_str(), O_RDWR);
    uint8_t b = 0;
    CHECK(::pread(fd, &b, 1, (off_t)w0.offset) == 1);
    b ^= 1;
    CHECK(::pwrite(fd, &b, 1, (off_t)w0.offset) == 1);
    ::close(fd);
    CHECK(PleSource::open(T.dir, 1)->identity_hex() != id1);
  }
  // build without the verification: the row store refuses it until it is stamped
  const std::string out = g_tmp + "/nv.sidecar";
  {
    BuildOptions o;
    o.model_dir = S.dir;
    o.out_path = out;
    o.min_free_bytes = 0;
    o.verify_after = false;
    CHECK(build_sidecar(o));
  }
  CHECK(!(read_sidecar_header(out).flags & kFlagVerified));
  {
    bool thrown = false;
    try {
      RowStore rs(ropts(out));
    } catch (const RowStoreError& e) {
      thrown = e.kind == RowStoreError::Open && std::string(e.what()).find("no recorded full verification") != std::string::npos;
    }
    CHECK(thrown);
    bool thrown2 = false;
    try {
      probe_sidecar(ropts(out));
    } catch (const RowStoreError&) {
      thrown2 = true;
    }
    CHECK(thrown2);
  }
  // an old-scheme identity (wrong bytes in the header) is repaired by stamp, which verifies every row first
  {
    std::vector<uint8_t> f = read_file(out);
    SidecarHeader h = header_decode(f.data());
    h.identity[0] ^= 0xFF;
    uint8_t hb[kHeaderBytes];
    header_encode(h, hb);
    std::memcpy(f.data(), hb, kHeaderBytes);
    std::ofstream(out, std::ios::binary | std::ios::trunc).write((const char*)f.data(), (std::streamsize)f.size());
    StampOptions so;
    so.path = out;
    so.model_dir = S.dir;
    CHECK(stamp_sidecar(so));
    const SidecarHeader h2 = read_sidecar_header(out);
    CHECK((h2.flags & kFlagVerified) && hex(h2.identity, 32) == id1);
    RowStoreOptions ro = ropts(out);
    ro.expect_identity_hex = id1;
    RowStore rs(ro);
    int64_t id = 5;
    std::vector<uint8_t> rec(128);
    rs.fetch(&id, 1, rec.data());
    check_row(S, 5, rec.data());
    // stamp refuses a sidecar with a damaged row, and leaves it unchanged
    std::vector<uint8_t> g = read_file(out);
    g[4096 + 3 * 4096 + 2 * 128 + 11] ^= 0x10;
    const std::string bad = g_tmp + "/nv_bad.sidecar";
    std::ofstream(bad, std::ios::binary).write((const char*)g.data(), (std::streamsize)g.size());
    so.path = bad;
    bool thrown = false;
    try {
      stamp_sidecar(so);
    } catch (const SidecarError& e) {
      thrown = std::string(e.what()).find("stamp refused") != std::string::npos;
    }
    CHECK(thrown);
    CHECK(read_file(bad) == g);
  }
  // another checkpoint's identity is refused
  {
    RowStoreOptions ro = ropts(out);
    ro.expect_identity_hex = id2;
    bool thrown = false;
    try {
      RowStore rs(ro);
    } catch (const RowStoreError& e) {
      thrown = std::string(e.what()).find("different checkpoint") != std::string::npos;
    }
    CHECK(thrown);
  }
  // the build lock: a second build / stamp of the same output while one holds it fails at once
  {
    const std::string lk = g_tmp + "/locked.sidecar";
    int fd = ::open((lk + ".lock").c_str(), O_RDWR | O_CREAT, 0644);
    CHECK(fd >= 0 && ::flock(fd, LOCK_EX | LOCK_NB) == 0);
    bool thrown = false;
    try {
      build(S, lk);
    } catch (const SidecarError& e) {
      thrown = std::string(e.what()).find("another ngram_sidecar") != std::string::npos;
    }
    CHECK(thrown);
    ::close(fd);
    CHECK(build(S, lk) == "");  // free again
  }
}

// F9: a pread that never returns must not hold the shutdown (the deadline), and no thread is leaked into the exit
static void test_shutdown_deadline() {
  const Synth S = make_checkpoint(g_tmp + "/ckpt_sd", 500, 4, 31);
  const std::string path = g_tmp + "/sd.sidecar";
  CHECK(build(S, path) == "");
  std::atomic<bool> release{false};
  std::atomic<int> inside{0};
  RowStoreOptions o = ropts(path);
  o.timeout_ms = 200;
  o.pread_fn = [&](int fd, void* buf, size_t n, int64_t off) -> ssize_t {
    if (off >= (int64_t)kHeaderBytes + 4096 * 10) {  // rows of page >= 10 hang until released
      ++inside;
      while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return ::pread(fd, buf, n, (off_t)off);
  };
  auto* rs = new RowStore(o);  // leaked on purpose when the shutdown times out, as PleStage does
  std::vector<int64_t> ids = {31 * 20, 31 * 21};
  std::vector<uint8_t> out(128 * 2);
  CHECK_THROWS(rs->fetch(ids.data(), 2, out.data()), Timeout);  // the fetch deadline fires
  const auto t0 = std::chrono::steady_clock::now();
  const bool clean = rs->shutdown(300);
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  CHECK(!clean);  // the stuck threads did not exit
  CHECK(dt < 2.0);
  release = true;
  CHECK(rs->shutdown(5000));  // once the disk answers, the same call completes
  delete rs;
  // an idle store shuts down at once
  RowStore r2(ropts(path));
  CHECK(r2.shutdown(1000));
}


// review 3 (q10 H4): a foreground fetch (a decode step) is not queued behind a large background read-ahead
static void test_rowstore_priority() {
  const Synth S = make_checkpoint(g_tmp + "/ckpt_pr", 20000, 4, 31);
  const std::string path = g_tmp + "/pr.sidecar";
  CHECK(build(S, path) == "");
  RowStoreOptions o = ropts(path);
  o.threads = 2;
  o.timeout_ms = 20000;
  o.pread_fn = [&](int fd, void* buf, size_t n, int64_t off) -> ssize_t {
    std::this_thread::sleep_for(std::chrono::milliseconds(4));  // a slow disk: 2 threads x 250 reads/s
    return ::pread(fd, buf, n, (off_t)off);
  };
  RowStore rs(o);
  std::vector<int64_t> bg;
  for (int i = 0; i < 600; ++i) bg.push_back(31 * (100 + i));  // 600 distinct pages: about 1.2 s of reads for two threads
  std::atomic<bool> bg_done{false};
  std::thread t([&] {
    std::vector<uint8_t> out(bg.size() * 128);
    rs.fetch(bg.data(), bg.size(), out.data(), 128, true);
    bg_done = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::vector<int64_t> fg = {31 * 2000, 31 * 2001, 31 * 2002};
  std::vector<uint8_t> out(fg.size() * 128);
  const auto t0 = std::chrono::steady_clock::now();
  rs.fetch(fg.data(), fg.size(), out.data());
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const bool still_running = !bg_done.load();
  for (size_t i = 0; i < fg.size(); ++i) check_row(S, fg[i], out.data() + i * 128);
  CHECK(still_running);  // the foreground fetch finished while the background one was still reading
  CHECK(dt < 0.4);       // FIFO would have waited for the rest of the 600 reads (about 1 s)
  t.join();
  CHECK(bg_done.load());
  // the same fetch without the flag is FIFO behind nothing: still correct
}

// review 3 (q10 H5): reads queued when the store shuts down fail with Closed at once (not a 30 s timeout), and the store can be destroyed afterwards
static void test_rowstore_close_wakes_waiters() {
  const Synth S = make_checkpoint(g_tmp + "/ckpt_cw", 2000, 4, 31);
  const std::string path = g_tmp + "/cw.sidecar";
  CHECK(build(S, path) == "");
  std::atomic<bool> release{false};
  RowStoreOptions o = ropts(path);
  o.threads = 1;
  o.timeout_ms = 30000;
  o.pread_fn = [&](int fd, void* buf, size_t n, int64_t off) -> ssize_t {
    if (off >= (int64_t)kHeaderBytes + 4096 * 3)
      while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return ::pread(fd, buf, n, (off_t)off);
  };
  auto* rs = new RowStore(o);
  std::atomic<int> closed{0}, other{0};
  auto run = [&](int64_t row) {
    std::vector<uint8_t> out(128);
    try {
      rs->fetch(&row, 1, out.data());
    } catch (const RowStoreError& e) {
      (e.kind == RowStoreError::Closed ? closed : other)++;
    }
  };
  std::thread a(run, 31 * 10);  // taken by the only worker, hangs in the pread
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::thread b(run, 31 * 11);  // queued behind it
  std::thread c(run, 31 * 12);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const auto t0 = std::chrono::steady_clock::now();
  CHECK(!rs->shutdown(0));  // the worker is stuck: not joined, but the queue is failed
  b.join();
  c.join();
  const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  CHECK(closed.load() == 2);
  CHECK(dt < 2.0);
  // a fetch after the shutdown is refused at once
  int64_t row = 31 * 13;
  std::vector<uint8_t> out(128);
  CHECK_THROWS(rs->fetch(&row, 1, out.data()), Closed);
  release = true;
  a.join();
  CHECK(rs->shutdown(5000));
  delete rs;
}

int main(int argc, char** argv) {
  g_tmp = mkdtemp_dir();
  const char* only = argc > 1 ? argv[1] : nullptr;
  struct T {
    const char* name;
    void (*fn)();
  } tests[] = {{"primitives", test_primitives},       {"header", test_header},         {"hash_vectors", test_hash_vectors},
               {"build_roundtrip", test_build_roundtrip}, {"build_refusals_resume", test_build_refusals_and_resume},
               {"rowstore_basic", test_rowstore_basic}, {"rowstore_errors", test_rowstore_errors}, {"lru", test_lru},
               {"concurrency", test_concurrency}, {"crc_paths", test_crc_paths}, {"identity_verified_lock", test_identity_verified_lock},
               {"shutdown_deadline", test_shutdown_deadline}, {"rowstore_priority", test_rowstore_priority},
               {"rowstore_close_wakes_waiters", test_rowstore_close_wakes_waiters}};
  for (auto& t : tests) {
    if (only && std::strcmp(only, t.name)) continue;
    const int f0 = g_fail;
    const auto t0 = std::chrono::steady_clock::now();
    std::printf("[ RUN  ] %s\n", t.name);
    try {
      t.fn();
    } catch (const std::exception& e) {
      ++g_fail;
      std::fprintf(stderr, "  EXCEPTION in %s: %s\n", t.name, e.what());
    }
    std::printf("[ %s ] %s (%.2fs)\n", g_fail == f0 ? " OK " : "FAIL", t.name,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  rm_rf(g_tmp);
  std::printf("%d checks, %d failed\n", g_checks, g_fail);
  std::printf(g_fail ? "NGRAM TESTS FAIL\n" : "NGRAM TESTS PASS\n");
  return g_fail ? 1 : 0;
}
