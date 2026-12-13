#include "engine_q4m/ngram_q4m/ple_sidecar.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

#include <nlohmann/json.hpp>

namespace dgxi::ngram_q4m {
using nlohmann::json;

#ifndef __linux__
inline int fdatasync(int fd) { return ::fsync(fd); }  // macOS has no fdatasync
#endif

namespace {
std::string errstr(const std::string& what, int e = errno) { return what + ": " + std::strerror(e); }

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw SidecarError("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

void pread_exact(int fd, void* buf, size_t n, uint64_t off, const std::string& what) {
  size_t done = 0;
  while (done < n) {
    const ssize_t r = ::pread(fd, static_cast<char*>(buf) + done, n - done, (off_t)(off + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      throw SidecarError(errstr("read " + what));
    }
    if (r == 0) throw SidecarError("unexpected end of file reading " + what);
    done += (size_t)r;
  }
}

void pwrite_exact(int fd, const void* buf, size_t n, uint64_t off, const std::string& what) {
  size_t done = 0;
  while (done < n) {
    const ssize_t r = ::pwrite(fd, static_cast<const char*>(buf) + done, n - done, (off_t)(off + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      throw SidecarError(errstr("write " + what));
    }
    done += (size_t)r;
  }
}

void advise_dontneed(int fd, uint64_t off, uint64_t len) {
#ifdef __linux__
  ::posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_DONTNEED);
#else
  (void)fd;
  (void)off;
  (void)len;
#endif
}

struct FileHdr {
  int fd = -1;
  uint64_t size = 0, data_start = 0;
  json hdr;
};
}  // namespace

// ---------------------------------------------------------------- PleSource
PleSource::~PleSource() {
  for (auto& kv : fds_)
    if (kv.second >= 0) ::close(kv.second);
}

void PleSource::pread_all(const TensorLoc& t, uint64_t off, void* dst, size_t n) const {
  if (n > t.nbytes || off > t.nbytes - n) throw SidecarError("read past the end of tensor " + t.name);
  pread_exact(t.fd, dst, n, t.offset + off, t.name);
}

std::unique_ptr<PleSource> PleSource::open(const std::string& dir, int layer) {
  std::unique_ptr<PleSource> p(new PleSource());
  p->layer = layer;
  json idx;
  try {
    idx = json::parse(slurp(dir + "/model.safetensors.index.json"));
  } catch (const json::exception& e) {
    throw SidecarError(std::string("bad model.safetensors.index.json: ") + e.what());
  }
  try {
  const json& wm = idx.at("weight_map");
  std::map<std::string, FileHdr> files;
  auto file_of = [&](const std::string& name) -> FileHdr* {
    auto it = wm.find(name);
    if (it == wm.end()) return nullptr;
    const std::string f = it->get<std::string>();
    if (f.empty() || f[0] == '/' || f.find("..") != std::string::npos) throw SidecarError("unsafe shard filename in index: " + f);
    auto fi = files.find(f);
    if (fi == files.end()) {
      FileHdr fh;
      const std::string path = dir + "/" + f;
      fh.fd = ::open(path.c_str(), O_RDONLY);
      if (fh.fd < 0) throw SidecarError(errstr("cannot open " + path));
      p->fds_[f] = fh.fd;
      struct stat st;
      if (::fstat(fh.fd, &st) != 0) throw SidecarError(errstr("fstat " + path));
      fh.size = (uint64_t)st.st_size;
      uint64_t n = 0;
      if (fh.size < 8) throw SidecarError("shard too small: " + path);
      pread_exact(fh.fd, &n, 8, 0, path);
      if (n > (100u << 20) || 8 + n > fh.size) throw SidecarError("bad safetensors header size in " + path);
      std::string h(n, '\0');
      pread_exact(fh.fd, h.data(), n, 8, path);
      try {
        fh.hdr = json::parse(h);
      } catch (const json::exception& e) {
        throw SidecarError("bad safetensors header in " + path + ": " + e.what());
      }
      fh.data_start = 8 + n;
      fi = files.emplace(f, std::move(fh)).first;
    }
    return &fi->second;
  };
  auto locate = [&](const std::string& name, TensorLoc& out) -> bool {
    FileHdr* fh = file_of(name);
    if (!fh) return false;
    const std::string f = wm.at(name).get<std::string>();
    auto it = fh->hdr.find(name);
    if (it == fh->hdr.end()) throw SidecarError("tensor " + name + " is listed in the index but not in " + f);
    out.name = name;
    out.file = f;
    out.fd = fh->fd;
    out.dtype = it->at("dtype").get<std::string>();
    out.shape = it->at("shape").get<std::vector<int64_t>>();
    const auto off = it->at("data_offsets");
    const uint64_t b = off.at(0).get<uint64_t>(), e = off.at(1).get<uint64_t>();
    if (e < b || e > fh->size - fh->data_start) throw SidecarError("tensor " + name + " lies outside " + f + " (truncated file?)");
    out.offset = fh->data_start + b;
    out.nbytes = e - b;
    out.file_size = fh->size;
    return true;
  };

  const std::string base = "model.language_model.layers." + std::to_string(layer) + ".ple.ple_embedding.";
  const std::string emb = base + "ngram_embedding.";
  for (int i = 0;; ++i) {
    TensorLoc w;
    if (!locate(emb + "shard_" + std::to_string(i) + ".weight", w)) break;
    if (w.dtype != "F8_E4M3" || w.shape.size() != 2 || w.shape[0] <= 0 || w.shape[1] != (int64_t)kRowBytes || w.nbytes != (uint64_t)w.shape[0] * kRowBytes)
      throw SidecarError("PLE shard " + std::to_string(i) + ": weight is not F8_E4M3 [rows][128]");
    p->shard_rows.push_back(w.shape[0]);
    p->w.push_back(std::move(w));
  }
  p->shard_count = (int)p->w.size();
  if (p->shard_count == 0) throw SidecarError("no ngram_embedding shards for layer " + std::to_string(layer) + " in " + dir);
  p->rows_per_shard = p->shard_rows[0];
  for (int i = 0; i + 1 < p->shard_count; ++i)
    if (p->shard_rows[i] != p->rows_per_shard) throw SidecarError("PLE shards other than the last must be equal size");
  if (p->shard_rows.back() > p->rows_per_shard) throw SidecarError("the last PLE shard is larger than the others");
  for (int64_t r : p->shard_rows) p->rows += r;
  auto small = [&](const std::string& name, const char* dt, size_t cnt, void* dst) {
    TensorLoc t;
    if (!locate(name, t)) throw SidecarError("missing tensor " + name);
    if (t.dtype != dt || t.nbytes != cnt * (dt[0] == 'F' ? 4 : 8)) throw SidecarError("unexpected dtype / size of " + name);
    pread_exact(t.fd, dst, t.nbytes, t.offset, name);
  };
  small(base + "layer_multipliers", "I64", 3, p->mult);
  small(base + "ngram_heads_vocab_sizes", "I64", kHeads, p->sizes);
  small(base + "ngram_heads_offsets", "I64", kHeads, p->offsets);
  {
    TensorLoc t;
    const std::string nm = emb + "weight_scale";
    if (!locate(nm, t)) throw SidecarError("missing tensor " + nm);
    if (t.dtype != "BF16" || t.nbytes != 2 || t.shape.size() != 1 || t.shape[0] != 1) throw SidecarError(nm + " is not a BF16 scalar [1]");
    pread_exact(t.fd, &p->scale_bits, 2, t.offset, nm);
    const uint32_t u = (uint32_t)p->scale_bits << 16;
    std::memcpy(&p->scale, &u, 4);
    if (!(p->scale > 0.f) || !std::isfinite(p->scale)) throw SidecarError("bad PLE weight_scale");
  }
  for (int h = 0; h < kHeads; ++h)  // review 4 (H15): every head, not only the last one
    if (p->sizes[h] <= 0 || p->offsets[h] < 0 || p->offsets[h] > p->rows || p->sizes[h] > p->rows - p->offsets[h]) throw SidecarError("PLE table is smaller than the hash layout");
  return p;
  } catch (const json::exception& e) {  // review 4 (H15): a malformed index / header is a SidecarError, not an escaping nlohmann exception
    throw SidecarError(std::string("malformed checkpoint metadata: ") + e.what());
  }
}

void PleSource::identity(uint8_t out[32]) {
  Sha256 h;
  auto add = [&](const std::string& s) { h.update(s.data(), s.size()); };
  add("dgxi-ple-q4m-src-v1\n");
  add("layer " + std::to_string(layer) + " shards " + std::to_string(shard_count) + " rows " + std::to_string(rows) + "\n");
  add("scale_bits ");
  h.update(&scale_bits, 2);
  add("\nhash ");
  h.update(mult, sizeof(mult));
  h.update(sizes, sizeof(sizes));
  h.update(offsets, sizeof(offsets));
  std::vector<uint8_t> buf(kPage);
  // v2: the file sizes and offsets plus one 4 KiB page per 64 MiB of every plane (position jittered inside its window), and the
  // first and last page. A replaced or modified checkpoint changes some sampled page with near certainty; the full comparison is
  // `verify --model` / `stamp`, whose success the sidecar header records (kFlagVerified) and the engine requires.
  constexpr uint64_t kStride = 64ull << 20;
  auto plane = [&](const TensorLoc& t) {
    add("\n" + t.name + " " + t.file + " fsize " + std::to_string(t.file_size) + " off " + std::to_string(t.offset) + " n " +
        std::to_string(t.nbytes) + " shape");
    for (int64_t d : t.shape) add(" " + std::to_string(d));
    add(" ");
    std::vector<uint64_t> pos{0};
    if (t.nbytes > kPage) {
      pos.push_back(t.nbytes - kPage);
      for (uint64_t k = 0; k * kStride < t.nbytes; ++k) {
        uint64_t o = k * kStride + (((k + 1) * 2654435761ull) % (kStride / kPage)) * kPage;
        if (o + kPage > t.nbytes) o = t.nbytes - kPage;
        pos.push_back(o);
      }
    }
    std::sort(pos.begin(), pos.end());
    pos.erase(std::unique(pos.begin(), pos.end()), pos.end());
    for (uint64_t o : pos) {
      const size_t n = (size_t)std::min<uint64_t>(kPage, t.nbytes - o);
      pread_all(t, o, buf.data(), n);
      h.update(&o, 8);
      h.update(buf.data(), n);
    }
  };
  for (int i = 0; i < shard_count; ++i) plane(w[i]);
  h.final(out);
}

std::string PleSource::identity_hex() {
  uint8_t d[32];
  identity(d);
  return hex(d, 32);
}

void PleSource::read_rows(int64_t r0, int64_t n, uint8_t* out) {
  if (r0 < 0 || n < 0 || n > rows || r0 > rows - n) throw SidecarError("read_rows out of range");
  while (n > 0) {
    const int sh = (int)std::min<int64_t>(r0 / rows_per_shard, shard_count - 1);
    const int64_t local = r0 - (int64_t)sh * rows_per_shard;
    const int64_t k = std::min<int64_t>(n, shard_rows[sh] - local);
    if (k <= 0) throw SidecarError("shard layout inconsistent");
    pread_all(w[sh], (uint64_t)local * kRowBytes, out, (size_t)k * kRowBytes);
    out += k * kRowBytes;
    r0 += k;
    n -= k;
  }
}

void PleSource::drop_cache(int64_t r0, int64_t n) {
  while (n > 0) {
    const int sh = (int)std::min<int64_t>(r0 / rows_per_shard, shard_count - 1);
    const int64_t local = r0 - (int64_t)sh * rows_per_shard;
    const int64_t k = std::min<int64_t>(n, shard_rows[sh] - local);
    if (k <= 0) return;
    advise_dontneed(w[sh].fd, w[sh].offset + (uint64_t)local * kRowBytes, (uint64_t)k * kRowBytes);
    r0 += k;
    n -= k;
  }
}

// ---------------------------------------------------------------- header file
SidecarHeader read_sidecar_header(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw SidecarError(errstr("cannot open sidecar " + path));
  struct Close {
    int fd;
    ~Close() { ::close(fd); }
  } c{fd};
  struct stat st;
  if (::fstat(fd, &st) != 0) throw SidecarError(errstr("fstat " + path));
  if ((uint64_t)st.st_size < kHeaderBytes) throw SidecarError("sidecar " + path + " is smaller than its header");
  uint8_t b[kHeaderBytes];
  pread_exact(fd, b, kHeaderBytes, 0, path);
  SidecarHeader h = header_decode(b);
  if ((uint64_t)st.st_size != h.file_size)
    throw SidecarError("sidecar " + path + " has " + std::to_string(st.st_size) + " bytes, the header says " +
                       std::to_string(h.file_size) + " (truncated or still being written)");
  if (!(h.flags & kFlagComplete)) throw SidecarError("sidecar " + path + " is marked incomplete");
  return h;
}

// ---------------------------------------------------------------- build
namespace {
// flock(LOCK_EX | LOCK_NB) on a side file: released when the process ends or the object is destroyed.
struct FileLock {
  int fd = -1;
  explicit FileLock(const std::string& path) {
    fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) throw SidecarError(errstr("cannot create the lock file " + path));
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
      const int e = errno;
      ::close(fd);
      fd = -1;
      throw SidecarError(e == EWOULDBLOCK ? "another ngram_sidecar build / stamp is running for this output (lock " + path + " is held)"
                                          : errstr("flock " + path, e));
    }
  }
  ~FileLock() {
    if (fd >= 0) ::close(fd);
  }
  FileLock(const FileLock&) = delete;
  FileLock& operator=(const FileLock&) = delete;
};

std::string real_dir(const std::string& p) {
  char buf[PATH_MAX];
  if (!::realpath(p.c_str(), buf)) return std::string();
  return buf;
}

void write_progress(const std::string& path, const std::string& ident, uint64_t pages, uint32_t crc) {
  const std::string tmp = path + ".w";
  const std::string body = "identity=" + ident + "\npages=" + std::to_string(pages) + "\ncrc=" + std::to_string(crc) + "\n";
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) throw SidecarError(errstr("cannot write " + tmp));
  try {
    pwrite_exact(fd, body.data(), body.size(), 0, tmp);
    if (::fsync(fd) != 0) throw SidecarError(errstr("fsync " + tmp));  // the record must be durable before it is renamed into place
  } catch (...) {
    ::close(fd);
    throw;
  }
  ::close(fd);
  if (::rename(tmp.c_str(), path.c_str()) != 0) throw SidecarError(errstr("rename " + tmp));
  const std::string dir = path.find('/') == std::string::npos ? "." : path.substr(0, path.rfind('/'));
  const int dfd = ::open(dir.empty() ? "/" : dir.c_str(), O_RDONLY);
  if (dfd >= 0) {
    ::fsync(dfd);
    ::close(dfd);
  }
}

bool read_progress(const std::string& path, std::string& ident, uint64_t& pages, uint32_t& crc) {
  std::ifstream f(path);
  if (!f) return false;
  std::string line;
  int got = 0;
  while (std::getline(f, line)) {
    if (line.rfind("identity=", 0) == 0) ident = line.substr(9), ++got;
    else if (line.rfind("pages=", 0) == 0) pages = std::strtoull(line.c_str() + 6, nullptr, 10), ++got;
    else if (line.rfind("crc=", 0) == 0) crc = (uint32_t)std::strtoul(line.c_str() + 4, nullptr, 10), ++got;
  }
  return got == 3;
}
}  // namespace

bool build_sidecar(const BuildOptions& o) {
  auto log = [&](const std::string& s) {
    if (o.log) o.log(s);
  };
  if (o.out_path.empty()) throw SidecarError("no output path");
  // The sidecar must not live in the (read-only) model mount.
  std::string outdir = o.out_path.find('/') == std::string::npos ? "." : o.out_path.substr(0, o.out_path.rfind('/'));
  if (outdir.empty()) outdir = "/";
  const std::string rd_out = real_dir(outdir), rd_model = real_dir(o.model_dir);
  if (rd_out.empty()) throw SidecarError("output directory " + outdir + " does not exist");
  if (!rd_model.empty() && (rd_out == rd_model || rd_out.rfind(rd_model + "/", 0) == 0))
    throw SidecarError("refusing to write the sidecar inside the model directory " + rd_model +
                       " (it is a read-only mount in the container); use another path");
  if (::access(rd_out.c_str(), W_OK) != 0) throw SidecarError(errstr("output directory " + rd_out + " is not writable"));

  // One build (or stamp) at a time per output: a second process would truncate the partial file under the first.
  FileLock lock(o.out_path + ".lock");
  auto src = PleSource::open(o.model_dir, o.layer);
  const uint64_t R = (uint64_t)src->rows, total_pages = pages_for_rows(R);
  uint8_t ident[32];
  src->identity(ident);
  const std::string ident_hex = hex(ident, 32);

  SidecarHeader hd;
  hd.rows = R;
  hd.pages = total_pages;
  hd.file_size = kHeaderBytes + total_pages * kPage;
  hd.scale = src->scale;
  hd.ple_layer = o.layer;
  hd.shard_count = (uint32_t)src->shard_count;
  hd.rows_per_shard = (uint64_t)src->rows_per_shard;
  std::memcpy(hd.identity, ident, 32);
  for (int i = 0; i < 3; ++i) hd.mult[i] = src->mult[i];
  for (int i = 0; i < kHeads; ++i) {
    hd.sizes[i] = src->sizes[i];
    hd.offsets[i] = src->offsets[i];
  }

  // Already built for this very checkpoint: nothing to do.
  try {
    const SidecarHeader ex = read_sidecar_header(o.out_path);
    if (std::memcmp(ex.identity, ident, 32) == 0 && ex.rows == R && (ex.flags & kFlagVerified)) {
      log("sidecar " + o.out_path + " already exists for this checkpoint (identity " + ident_hex.substr(0, 16) + "); nothing to do");
      return true;
    }
  } catch (const SidecarError&) {
  }

  const std::string tmp = o.out_path + ".tmp", prog = o.out_path + ".tmp.progress";
  uint64_t done = 0;
  uint32_t crc = 0;
  struct stat st;
  const bool have_tmp = ::stat(tmp.c_str(), &st) == 0;
  if (o.resume && have_tmp) {
    std::string pid;
    uint64_t pp = 0;
    uint32_t pc = 0;
    if (read_progress(prog, pid, pp, pc) && pid == ident_hex && pp <= total_pages &&
        (uint64_t)st.st_size >= kHeaderBytes + pp * kPage) {
      done = pp;
      crc = pc;
      log("resuming the build at page " + std::to_string(done) + " of " + std::to_string(total_pages));
    } else {
      log("discarding an unusable partial build");
    }
  }
  int fd = ::open(tmp.c_str(), O_RDWR | O_CREAT, 0644);
  if (fd < 0) throw SidecarError(errstr("cannot create " + tmp));
  struct Close {
    int& fd;
    ~Close() {
      if (fd >= 0) ::close(fd);
    }
  } closer{fd};
  if (::ftruncate(fd, (off_t)(kHeaderBytes + done * kPage)) != 0) throw SidecarError(errstr("truncate " + tmp));
  // Free space: what is still to be written must fit with the margin to spare.
  struct statvfs vs;
  if (::statvfs(rd_out.c_str(), &vs) != 0) throw SidecarError(errstr("statvfs " + rd_out));
  const uint64_t avail = (uint64_t)vs.f_bavail * (uint64_t)vs.f_frsize;
  const uint64_t need = (total_pages - done) * kPage + (done == 0 ? kHeaderBytes : 0);
  if (avail < need + o.min_free_bytes) {
    char m[320];
    std::snprintf(m, sizeof(m),
                  "not enough free space in %s: %.2f GiB free, the sidecar needs %.2f GiB more and %.2f GiB must stay free "
                  "(--min-free-gib)",
                  rd_out.c_str(), avail / 1073741824.0, need / 1073741824.0, o.min_free_bytes / 1073741824.0);
    if (done == 0) ::unlink(tmp.c_str());
    throw SidecarError(m);
  }
  if (done == 0) {
    uint8_t hb[kHeaderBytes];
    SidecarHeader ph = hd;  // placeholder: incomplete
    header_encode(ph, hb);
    pwrite_exact(fd, hb, kHeaderBytes, 0, tmp);
    crc = 0;
    write_progress(prog, ident_hex, 0, 0);
  }

  const uint64_t bp = std::max<uint64_t>(1, o.batch_pages);
  std::vector<uint8_t> wbuf, obuf;
  uint64_t since_sync = 0;
  for (uint64_t p0 = done; p0 < total_pages; p0 += bp) {
    const uint64_t p1 = std::min(total_pages, p0 + bp);
    const uint64_t r0 = p0 * kRowsPerPage, r1 = std::min<uint64_t>(R, p1 * kRowsPerPage);
    const size_t n = (size_t)(r1 - r0);
    wbuf.resize(n * kRowBytes);
    src->read_rows((int64_t)r0, (int64_t)n, wbuf.data());
    obuf.assign((size_t)(p1 - p0) * kPage, 0);
    for (uint64_t pg = p0; pg < p1; ++pg) {
      const uint64_t a0 = pg * kRowsPerPage, a1 = std::min<uint64_t>(R, a0 + kRowsPerPage);
      page_encode(pg, wbuf.data() + (size_t)(a0 - r0) * kRowBytes, (size_t)(a1 - a0), obuf.data() + (size_t)(pg - p0) * kPage);
    }
    crc = crc32c(obuf.data(), obuf.size(), crc);
    pwrite_exact(fd, obuf.data(), obuf.size(), kHeaderBytes + p0 * kPage, tmp);
    done = p1;
    since_sync += obuf.size();
    if (o.progress) o.progress(done, total_pages);
    const bool stop = o.stop_after_pages && done >= o.stop_after_pages && done < total_pages;
    if (o.sync && (since_sync >= (256u << 20) || stop)) {
      if (fdatasync(fd) != 0) throw SidecarError(errstr("fdatasync " + tmp));
      advise_dontneed(fd, 0, kHeaderBytes + done * kPage);
      write_progress(prog, ident_hex, done, crc);
      since_sync = 0;
    }
    src->drop_cache((int64_t)r0, (int64_t)n);
    if (stop) {
      if (!o.sync) write_progress(prog, ident_hex, done, crc);
      log("build stopped on request at page " + std::to_string(done));
      return false;
    }
  }
  hd.flags = kFlagComplete;
  hd.data_crc = crc;
  uint8_t hb[kHeaderBytes];
  header_encode(hd, hb);
  pwrite_exact(fd, hb, kHeaderBytes, 0, tmp);
  if (::fsync(fd) != 0) throw SidecarError(errstr("fsync " + tmp));
  ::close(fd);
  fd = -1;
  // The recorded full verification the engine requires: every row CRC, the file CRC and every row against the checkpoint, read
  // back from the disk (not from the page cache the writer filled).
  if (o.verify_after) {
    log("verifying the new sidecar against the checkpoint (full pass)");
    VerifyOptions vo;
    vo.path = tmp;
    vo.model_dir = o.model_dir;
    vo.layer = o.layer;
    vo.progress = o.progress;
    const VerifyResult vr = verify_sidecar(vo);
    if (!vr.ok()) {
      std::string m = "the freshly built sidecar failed its verification (" + std::to_string(vr.crc_errors) + " CRC errors, " +
                      std::to_string(vr.source_mismatches) + " source mismatches); kept as " + tmp;
      for (size_t i = 0; i < vr.errors.size() && i < 3; ++i) m += "; " + vr.errors[i];
      throw SidecarError(m);
    }
    hd.flags = kFlagComplete | kFlagVerified;
    header_encode(hd, hb);
    const int wfd = ::open(tmp.c_str(), O_RDWR);
    if (wfd < 0) throw SidecarError(errstr("reopen " + tmp));
    try {
      pwrite_exact(wfd, hb, kHeaderBytes, 0, tmp);
      if (::fsync(wfd) != 0) throw SidecarError(errstr("fsync " + tmp));
    } catch (...) {
      ::close(wfd);
      throw;
    }
    ::close(wfd);
  }
  if (::rename(tmp.c_str(), o.out_path.c_str()) != 0) throw SidecarError(errstr("rename " + tmp + " -> " + o.out_path));
  const int dfd = ::open(rd_out.c_str(), O_RDONLY);
  if (dfd >= 0) {
    ::fsync(dfd);
    ::close(dfd);
  }
  ::unlink(prog.c_str());
  log("built " + o.out_path + ": " + std::to_string(R) + " rows, " + std::to_string(total_pages) + " pages");
  return true;
}

// ---------------------------------------------------------------- verify
VerifyResult verify_sidecar(const VerifyOptions& o) {
  VerifyResult res;
  auto err = [&](const std::string& m) {
    if (res.errors.size() < 20) res.errors.push_back(m);
  };
  SidecarHeader hd;
  try {
    hd = read_sidecar_header(o.path);
    res.header_ok = true;
    if ((int)hd.ple_layer != o.layer) err("the sidecar was built from PLE layer " + std::to_string(hd.ple_layer) + ", not " + std::to_string(o.layer));  // review 4 (H15)
  } catch (const SidecarError& e) {
    err(e.what());
    return res;
  }
  std::unique_ptr<PleSource> src;
  if (!o.model_dir.empty()) {
    try {
      src = PleSource::open(o.model_dir, hd.ple_layer);
      uint8_t id[32];
      src->identity(id);
      if (!o.skip_identity && std::memcmp(id, hd.identity, 32) != 0) {
        res.identity_ok = false;
        err("the sidecar was built from a different checkpoint than " + o.model_dir);
      }
      if ((uint64_t)src->rows != hd.rows || std::memcmp(&src->scale, &hd.scale, 4) != 0 || src->layer != hd.ple_layer ||
          (uint32_t)src->shard_count != hd.shard_count || (uint64_t)src->rows_per_shard != hd.rows_per_shard ||
          std::memcmp(src->mult, hd.mult, sizeof(hd.mult)) != 0 || std::memcmp(src->sizes, hd.sizes, sizeof(hd.sizes)) != 0 ||
          std::memcmp(src->offsets, hd.offsets, sizeof(hd.offsets)) != 0) {
        res.identity_ok = false;
        err("row count, weight_scale, shard layout or hash parameters differ from the checkpoint");
      }
    } catch (const SidecarError& e) {
      res.identity_ok = false;
      err(std::string("cannot read the checkpoint: ") + e.what());
      src.reset();
    }
  }
  const int fd = ::open(o.path.c_str(), O_RDONLY);
  if (fd < 0) {
    err(errstr("open " + o.path));
    res.header_ok = false;
    return res;
  }
  struct Close {
    int fd;
    ~Close() { ::close(fd); }
  } c{fd};
  // one row of a page read from the file: the page CRC (once per page), the row CRC, and the bytes against the checkpoint
  auto check_row = [&](uint64_t row, const uint8_t* page, const uint8_t* src_row) {
    ++res.rows_checked;
    uint32_t g, wnt;
    if (!row_verify(row, page, &g, &wnt)) {
      ++res.crc_errors;
      err("row " + std::to_string(row) + ": CRC mismatch (stored " + std::to_string(wnt) + ", computed " + std::to_string(g) + ")");
    }
    if (src_row && std::memcmp(page + row_slot_offset(row), src_row, kRowBytes) != 0) {
      ++res.source_mismatches;
      err("row " + std::to_string(row) + ": differs from the checkpoint");
    }
  };
  auto check_page = [&](uint64_t pg, const uint8_t* page) {
    uint32_t g, wnt;
    if (!page_verify(pg, page, &g, &wnt)) {
      ++res.crc_errors;
      err("page " + std::to_string(pg) + ": CRC mismatch (stored " + std::to_string(wnt) + ", computed " + std::to_string(g) + ")");
    }
  };
  if (o.sample_rows == 0) {  // every row, sequentially
    const uint64_t bp = 2048;
    std::vector<uint8_t> buf, wbuf;
    uint32_t crc = 0;
    for (uint64_t p0 = 0; p0 < hd.pages; p0 += bp) {
      const uint64_t p1 = std::min(hd.pages, p0 + bp);
      buf.resize((size_t)(p1 - p0) * kPage);
      pread_exact(fd, buf.data(), buf.size(), kHeaderBytes + p0 * kPage, o.path);
      crc = crc32c(buf.data(), buf.size(), crc);
      const uint64_t r0 = p0 * kRowsPerPage, r1 = std::min<uint64_t>(hd.rows, p1 * kRowsPerPage);
      if (src) {
        wbuf.resize((size_t)(r1 - r0) * kRowBytes);
        src->read_rows((int64_t)r0, (int64_t)(r1 - r0), wbuf.data());
      }
      for (uint64_t pg = p0; pg < p1; ++pg) check_page(pg, buf.data() + (size_t)(pg - p0) * kPage);
      for (uint64_t r = r0; r < r1; ++r)
        check_row(r, buf.data() + (size_t)(r / kRowsPerPage - p0) * kPage, src ? wbuf.data() + (size_t)(r - r0) * kRowBytes : nullptr);
      advise_dontneed(fd, kHeaderBytes + p0 * kPage, buf.size());
      if (src) src->drop_cache((int64_t)r0, (int64_t)(r1 - r0));
      if (o.progress) o.progress(p1, hd.pages);
    }
    res.file_crc_ok = crc == hd.data_crc;
    if (!res.file_crc_ok) err("file CRC mismatch (data pages changed since the build)");
  } else {  // sampled rows
    std::mt19937_64 rng(o.seed);
    std::vector<uint8_t> page(kPage), w(kRowBytes);
    for (uint64_t i = 0; i < o.sample_rows && hd.rows; ++i) {
      const uint64_t row = rng() % hd.rows;
      pread_exact(fd, page.data(), kPage, row_page_offset(hd, row), o.path);
      if (src) src->read_rows((int64_t)row, 1, w.data());
      check_page(row_page(row), page.data());
      check_row(row, page.data(), src ? w.data() : nullptr);
    }
    res.file_crc_ok = true;  // not checked in a sampled run
  }
  return res;
}

bool stamp_sidecar(const StampOptions& o) {
  auto log = [&](const std::string& m) {
    if (o.log) o.log(m);
  };
  FileLock lock(o.path + ".lock");
  VerifyOptions vo;
  vo.path = o.path;
  vo.model_dir = o.model_dir;
  vo.progress = o.progress;
  vo.layer = read_sidecar_header(o.path).ple_layer;  // the layer the sidecar was built from (VerifyOptions::layer is checked since q10 M5)
  vo.skip_identity = true;  // the identity is about to be recomputed; what must hold is that every row equals the checkpoint's
  if (o.model_dir.empty()) throw SidecarError("stamp needs the checkpoint (--model)");
  log("stamp: full verification of every row against the checkpoint");
  const VerifyResult vr = verify_sidecar(vo);
  if (!vr.ok()) {
    std::string m = "stamp refused: the sidecar does not match the checkpoint (" + std::to_string(vr.crc_errors) + " CRC errors, " +
                    std::to_string(vr.source_mismatches) + " source mismatches, file crc " + (vr.file_crc_ok ? "ok" : "BAD") + ")";
    for (size_t i = 0; i < vr.errors.size() && i < 3; ++i) m += "; " + vr.errors[i];
    throw SidecarError(m);
  }
  SidecarHeader hd = read_sidecar_header(o.path);
  auto src = PleSource::open(o.model_dir, hd.ple_layer);
  src->identity(hd.identity);
  hd.flags |= kFlagComplete | kFlagVerified;
  uint8_t hb[kHeaderBytes];
  header_encode(hd, hb);
  const int fd = ::open(o.path.c_str(), O_RDWR);
  if (fd < 0) throw SidecarError(errstr("cannot open " + o.path + " for writing"));
  try {
    pwrite_exact(fd, hb, kHeaderBytes, 0, o.path);
    if (::fsync(fd) != 0) throw SidecarError(errstr("fsync " + o.path));
  } catch (...) {
    ::close(fd);
    throw;
  }
  ::close(fd);
  log("stamp: header rewritten (identity " + hex(hd.identity, 8) + "..., verified)");
  return true;
}

}  // namespace dgxi::ngram_q4m
