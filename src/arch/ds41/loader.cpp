// Xenithium · ds41 loader: the converted format -> buffers. See loader.hpp. Host code only; no device is opened here.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include "xenithium/arch/ds41/loader.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "xenithium/util/json.hpp"

namespace xenithium::arch::ds41 {

namespace fs = std::filesystem;
namespace m = xenithium::model;
using m::DType;

namespace {

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("ds41 loader: " + what); }

std::string read_text(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) fail("cannot read " + p);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

xenithium::json::Value read_json(const std::string &p) {
  xenithium::json::Value v;
  std::string err;
  if (!json::parse(read_text(p), v, &err)) fail(p + ": " + err);
  return v;
}

constexpr uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

std::string shape_str(const std::vector<int64_t> &s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}

DType dtype_of(const std::string &s) { return m::dtype_from_string(s); }

}  // namespace

// ---- allocator -------------------------------------------------------------------------------------------------------
void *HostAllocator::alloc(size_t bytes, size_t align) {
  if (align < 64) align = 64;
  void *p = std::aligned_alloc(align, align_up(bytes ? bytes : 1, align));
  if (!p) throw std::bad_alloc();
  return p;
}
void HostAllocator::release(void *p) noexcept { std::free(p); }
void HostAllocator::copy_in(void *dst, const void *src, size_t bytes) { std::memcpy(dst, src, bytes); }

Buffer &Buffer::operator=(Buffer &&o) noexcept {
  if (this != &o) {
    reset();
    a_ = o.a_; p_ = o.p_; bytes_ = o.bytes_;
    o.p_ = nullptr; o.bytes_ = 0;
  }
  return *this;
}
void Buffer::reset() noexcept {
  if (p_ && a_) a_->release(p_);
  p_ = nullptr;
  bytes_ = 0;
}

int64_t LoadedTensor::numel() const {
  int64_t n = 1;
  for (int64_t d : shape) n *= d;
  return n;
}

const LoadedTensor &TrunkLayer::at(const std::string &name) const {
  auto it = t.find(name);
  if (it == t.end()) fail("trunk layer " + std::to_string(layer) + " has no tensor " + name);
  return it->second;
}

// ---- names -----------------------------------------------------------------------------------------------------------
std::string expert_prefix(const deepseek41::Config &c, int layer, int expert) {
  const std::string base = layer < c.layers ? "model.language_model.layers." + std::to_string(layer) : "model.language_model.mtp." + std::to_string(layer - c.layers);
  return base + ".mlp.experts." + std::to_string(expert) + ".";
}

static std::string layer_stem(const deepseek41::Config &c, int layer) {
  if (layer < c.layers) {
    char b[16];
    std::snprintf(b, sizeof b, "L%02d", layer);
    return b;
  }
  return "mtp" + std::to_string(layer - c.layers);
}
std::string trunk_file_stem(const deepseek41::Config &c, int layer) { return "trunk-" + layer_stem(c, layer); }

// ---- store -----------------------------------------------------------------------------------------------------------
Store Store::open(const std::vector<std::string> &dirs) {
  if (dirs.empty()) fail("no directory given");
  Store s;
  bool have_cfg = false;
  std::vector<std::pair<std::string, uint32_t>> dups;
  for (const std::string &d : dirs) {
    if (!fs::is_directory(d)) fail("not a directory: " + d);
    if (!have_cfg && fs::exists(d + "/config.json")) {
      s.cfg_ = deepseek41::Config::parse(read_json(d + "/config.json"));
      have_cfg = true;
    }
    Dir dir{d, m::Checkpoint::open(d, false), {}};
    const uint32_t di = static_cast<uint32_t>(s.dirs_.size());
    for (size_t i = 0; i < dir.ck.tensors().size(); ++i) {
      const std::string &n = dir.ck.tensors()[i].name;
      auto ins = s.index_.emplace(n, std::make_pair(di, static_cast<uint32_t>(i)));
      if (!ins.second) dups.emplace_back(n, ins.first->second.first);  // judged below, once this directory's manifest is read
    }
    std::map<std::string, std::string> local_sha;
    if (fs::exists(d + "/manifest.json")) {
      const xenithium::json::Value man = read_json(d + "/manifest.json");
      const xenithium::json::Value *files = man.get("files");
      if (!files || !files->is_object()) fail(d + "/manifest.json has no files object");
      for (const auto &[fn, fv] : files->obj) {
        const xenithium::json::Value *bytes = fv.get("bytes");
        const std::string *scheme = fv.get_string("scheme");
        const xenithium::json::Value *tens = fv.get("tensors");
        if (!tens || !tens->is_object()) continue;
        std::error_code ec;
        const auto sz = fs::file_size(d + "/" + fn, ec);
        if (ec) fail(d + ": manifest lists " + fn + " but it is missing");
        if (bytes && bytes->is_number() && static_cast<uint64_t>(bytes->num) != sz) fail(d + "/" + fn + ": size " + std::to_string(sz) + " != manifest " + std::to_string(static_cast<uint64_t>(bytes->num)));
        for (const auto &[tn, tv] : tens->obj) {
          const m::TensorInfo *ti = dir.ck.find(tn);
          if (!ti) fail(d + "/" + fn + ": manifest lists " + tn + " but the header does not");
          const std::string *dt = tv.get_string("dtype");
          const xenithium::json::Value *sh = tv.get("shape");
          if (dt && dtype_of(*dt) != ti->dtype) fail(fn + ": " + tn + " dtype " + *dt + " in the manifest, " + std::string(m::dtype_name(ti->dtype)) + " in the header");
          if (sh && sh->is_array()) {
            std::vector<int64_t> want;
            for (const auto &x : sh->arr) want.push_back(static_cast<int64_t>(x.num));
            if (want != ti->shape) fail(fn + ": " + tn + " shape " + shape_str(ti->shape) + " in the header, " + shape_str(want) + " in the manifest");
          }
          if (const std::string *h = tv.get_string("sha256")) { s.sha_.emplace(tn, *h); local_sha[tn] = *h; }
          if (scheme) s.scheme_[tn] = *scheme;
        }
      }
    }
    // A tensor in two directories (e.g. norm.weight in two conversion runs) is fine when both manifests give the same sha256 (the same bytes)
    // and the shapes agree; anything else is a conflict we cannot choose between. The first directory's copy is the one read.
    for (const auto &[n, first] : dups) {
      const auto ia = s.dirs_[first].sha.find(n), ib = local_sha.find(n);
      const m::TensorInfo *ta = s.dirs_[first].ck.find(n), *tb = dir.ck.find(n);
      if (ia == s.dirs_[first].sha.end() || ib == local_sha.end() || ia->second != ib->second || ta->shape != tb->shape || ta->dtype != tb->dtype) fail("tensor " + n + " appears in two places (" + s.dirs_[first].path + " and " + d + ") with different or unverifiable contents");
    }
    dups.clear();
    dir.sha = std::move(local_sha);
    s.dirs_.push_back(std::move(dir));
  }
  if (!have_cfg) fail("no config.json in any directory");
  return s;
}

const m::TensorInfo *Store::find(const std::string &name) const {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : &dirs_[it->second.first].ck.tensors()[it->second.second];
}
const m::TensorInfo &Store::at(const std::string &name) const {
  const m::TensorInfo *t = find(name);
  if (!t) fail("no tensor " + name);
  return *t;
}
std::string Store::shard_path(const m::TensorInfo &t) const {
  for (const Dir &d : dirs_)
    if (!d.ck.tensors().empty() && &t >= d.ck.tensors().data() && &t < d.ck.tensors().data() + d.ck.tensors().size()) return d.ck.shards().at(t.shard).path;
  fail("tensor " + t.name + " is not from this store");
}
size_t Store::tensor_count() const { return index_.size(); }
static bool file_in_store(const std::vector<std::string> &dirs, const std::string &file) {
  for (const auto &d : dirs)
    if (fs::exists(d + "/" + file)) return true;
  return false;
}
bool Store::has_layer(int layer) const {
  std::vector<std::string> ds;
  for (const Dir &d : dirs_) ds.push_back(d.path);
  return file_in_store(ds, trunk_file_stem(cfg_, layer) + ".safetensors");
}
bool Store::has_experts(int layer) const {
  std::vector<std::string> ds;
  for (const Dir &d : dirs_) ds.push_back(d.path);
  return file_in_store(ds, "experts-" + layer_stem(cfg_, layer) + ".safetensors");
}
bool Store::has_experts_xf4(int layer) const {
  std::vector<std::string> ds;
  for (const Dir &d : dirs_) ds.push_back(d.path);
  return file_in_store(ds, "experts-xf4-" + layer_stem(cfg_, layer) + ".safetensors");
}
std::string Store::manifest_sha(const std::string &t) const {
  auto it = sha_.find(t);
  return it == sha_.end() ? "" : it->second;
}
std::string Store::manifest_scheme(const std::string &t) const {
  auto it = scheme_.find(t);
  return it == scheme_.end() ? "" : it->second;
}

// ---- loader ----------------------------------------------------------------------------------------------------------
namespace {
// pread the whole range, retrying short reads and EINTR; never returns fewer bytes than asked.
void pread_full(int fd, void *dst, uint64_t n, uint64_t off, const std::string &what) {
  uint8_t *p = static_cast<uint8_t *>(dst);
  while (n) {
    const ssize_t r = ::pread(fd, p, n, static_cast<off_t>(off));
    if (r < 0) {
      if (errno == EINTR) continue;
      fail(what + ": read error " + std::strerror(errno));
    }
    if (r == 0) fail(what + ": file ends before the tensor does");
    p += r; off += static_cast<uint64_t>(r); n -= static_cast<uint64_t>(r);
  }
}
}  // namespace

// Reads tensor bytes into `dst` (a buffer of the loader's allocator), through a host staging chunk when the allocator is not
// host-visible. Hashes the bytes on the way when the manifest has a sha and verify_sha is on.
void Loader::read_into(const m::TensorInfo &ti, void *dst, bool) {
  const std::string path = s_.shard_path(ti);
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) fail("cannot open " + path);
  struct Closer { int fd; ~Closer() { ::close(fd); } } closer{fd};
  const std::string want = o_.verify_sha ? s_.manifest_sha(ti.name) : std::string();
  Sha256 h;
  if (a_.host_visible()) {
    pread_full(fd, dst, ti.bytes, ti.offset, ti.name);
    if (!want.empty()) h.update(dst, ti.bytes);
  } else {
    std::vector<uint8_t> stage(std::min<uint64_t>(o_.staging_bytes, std::max<uint64_t>(ti.bytes, 1)));
    for (uint64_t done = 0; done < ti.bytes;) {
      const uint64_t n = std::min<uint64_t>(stage.size(), ti.bytes - done);
      pread_full(fd, stage.data(), n, ti.offset + done, ti.name);
      if (!want.empty()) h.update(stage.data(), n);
      a_.copy_in(static_cast<uint8_t *>(dst) + done, stage.data(), n);
      done += n;
    }
  }
  if (!want.empty()) {
    const std::string got = h.hex();
    if (got != want) fail(ti.name + ": sha256 " + got + " != manifest " + want);
    ++st_.hashed;
  }
  ++st_.tensors;
  st_.bytes += ti.bytes;
}

LoadedTensor Loader::load(const std::string &name) {
  const m::TensorInfo &ti = s_.at(name);
  if (ti.dtype == DType::unknown) fail(name + ": unknown dtype " + ti.dtype_str);
  LoadedTensor t;
  t.name = name;
  t.dtype = ti.dtype;
  t.shape = ti.shape;
  t.buf = Buffer(&a_, a_.alloc(ti.bytes, 256), ti.bytes);
  read_into(ti, t.buf.data(), false);
  return t;
}

TrunkLayer Loader::load_trunk(int layer) {
  const deepseek41::Config &c = s_.config();
  if (layer < 0 || layer >= c.total_layers()) fail("layer " + std::to_string(layer) + " is out of range");
  const std::string file = trunk_file_stem(c, layer) + ".safetensors";
  TrunkLayer out;
  out.layer = layer;
  for (const Store::Dir &d : s_.dirs_)
    for (const m::TensorInfo &ti : d.ck.tensors())
      if (d.ck.shards().at(ti.shard).file == file) {
        if (ti.dtype != DType::bf16 && ti.dtype != DType::f32) fail(ti.name + ": a trunk tensor must be BF16 or F32, found " + ti.dtype_str);
        out.t.emplace(ti.name, load(ti.name));
      }
  if (out.t.empty()) fail(file + " is not in the store");
  return out;
}

ExpertBlob Loader::load_expert(int layer, int expert) {
  const deepseek41::Config &c = s_.config();
  if (layer < 0 || layer >= c.total_layers()) fail("layer " + std::to_string(layer) + " is out of range");
  if (expert < 0 || expert >= c.experts_of(layer)) fail("expert " + std::to_string(expert) + " is out of range for layer " + std::to_string(layer));
  const std::string pre = expert_prefix(c, layer, expert);
  const int64_t D = c.hidden, I = c.moe_inter;
  struct Part { const char *proj; int64_t n, k; };
  const Part parts[3] = {{"gate_proj", I, D}, {"up_proj", I, D}, {"down_proj", D, I}};
  const m::TensorInfo *ti[3][3];
  uint64_t off[3][3], total = 0;
  for (int p = 0; p < 3; ++p) {
    const int64_t n = parts[p].n, k = parts[p].k;
    if (k % 128 || n % 8) fail("expert shape " + std::to_string(n) + "x" + std::to_string(k) + " is not a multiple of 8 x 128");
    const char *kind[3] = {"qweight", "qzeros", "scales"};
    const DType dt[3] = {DType::i32, DType::i32, DType::f16};
    const std::vector<int64_t> sh[3] = {{k / 8, n}, {k / 128, n / 8}, {k / 128, n}};
    for (int q = 0; q < 3; ++q) {
      const std::string nm = pre + parts[p].proj + "." + kind[q];
      ti[p][q] = s_.find(nm);
      if (!ti[p][q]) fail("missing " + nm);
      if (ti[p][q]->dtype != dt[q]) fail(nm + ": dtype " + ti[p][q]->dtype_str + ", expected " + std::string(m::dtype_name(dt[q])));
      if (ti[p][q]->shape != sh[q]) fail(nm + ": shape " + shape_str(ti[p][q]->shape) + ", expected " + shape_str(sh[q]));
      total = align_up(total, 256);
      off[p][q] = total;
      total += ti[p][q]->bytes;
    }
  }
  total = align_up(total, 256);
  ExpertBlob e;
  e.layer = layer;
  e.expert = expert;
  e.blob = Buffer(&a_, a_.alloc(total, 256), total);
  uint8_t *base = static_cast<uint8_t *>(e.blob.data());
  for (int p = 0; p < 3; ++p)
    for (int q = 0; q < 3; ++q) read_into(*ti[p][q], base + off[p][q], false);
  // qzeros must be the uniform zero point 8 the format promises (the kernels rely on it): read it back only when the buffer is host-visible
  if (a_.host_visible())
    for (int p = 0; p < 3; ++p) {
      const uint32_t *z = reinterpret_cast<const uint32_t *>(base + off[p][1]);
      const size_t nz = ti[p][1]->bytes / 4;
      for (size_t i = 0; i < nz; ++i)
        if (z[i] != 0x77777777u) fail(ti[p][1]->name + ": qzeros is not the uniform zero point 8 (word " + std::to_string(i) + ")");
    }
  W4View *views[3] = {&e.gate, &e.up, &e.down};
  uint64_t *offs[3] = {e.gate_off, e.up_off, e.down_off};
  for (int p = 0; p < 3; ++p) {
    views[p]->n = parts[p].n;
    views[p]->k = parts[p].k;
    views[p]->qweight = reinterpret_cast<const uint32_t *>(base + off[p][0]);
    views[p]->qzeros = reinterpret_cast<const uint32_t *>(base + off[p][1]);
    views[p]->scales = reinterpret_cast<const uint16_t *>(base + off[p][2]);
    for (int q = 0; q < 3; ++q) offs[p][q] = off[p][q];
  }
  return e;
}

ExpertBlobXF4 Loader::load_expert_xf4(int layer, int expert) {
  const deepseek41::Config &c = s_.config();
  if (layer < 0 || layer >= c.total_layers()) fail("layer " + std::to_string(layer) + " is out of range");
  if (expert < 0 || expert >= c.experts_of(layer)) fail("expert " + std::to_string(expert) + " is out of range for layer " + std::to_string(layer));
  const std::string pre = expert_prefix(c, layer, expert);
  const int64_t D = c.hidden, I = c.moe_inter;
  struct Part { const char *proj; int64_t n, k; };
  const Part parts[3] = {{"gate_proj", I, D}, {"up_proj", I, D}, {"down_proj", D, I}};
  const m::TensorInfo *ti[3][2];
  uint64_t off[3][2], total = 0;
  for (int p = 0; p < 3; ++p) {
    const int64_t n = parts[p].n, k = parts[p].k;
    if (k % 128 || n % 16) fail("expert shape " + std::to_string(n) + "x" + std::to_string(k) + " is not a multiple of 16 x 128");
    const char *kind[2] = {"fp4_weight", "fp4_scale"};
    const DType dt[2] = {DType::i8, DType::f8_e8m0};
    const std::vector<int64_t> sh[2] = {{n, k / 2}, {n, k / 32}};
    for (int q = 0; q < 2; ++q) {
      const std::string nm = pre + parts[p].proj + "." + kind[q];
      ti[p][q] = s_.find(nm);
      if (!ti[p][q]) fail("missing " + nm);
      if (ti[p][q]->dtype != dt[q]) fail(nm + ": dtype " + ti[p][q]->dtype_str + ", expected " + std::string(m::dtype_name(dt[q])));
      if (ti[p][q]->shape != sh[q]) fail(nm + ": shape " + shape_str(ti[p][q]->shape) + ", expected " + shape_str(sh[q]));
      total = align_up(total, 256);
      off[p][q] = total;
      total += ti[p][q]->bytes;
    }
  }
  total = align_up(total, 256);
  ExpertBlobXF4 e;
  e.layer = layer;
  e.expert = expert;
  e.blob = Buffer(&a_, a_.alloc(total, 256), total);
  uint8_t *base = static_cast<uint8_t *>(e.blob.data());
  for (int p = 0; p < 3; ++p)
    for (int q = 0; q < 2; ++q) read_into(*ti[p][q], base + off[p][q], false);
  Xf4View *views[3] = {&e.gate, &e.up, &e.down};
  for (int p = 0; p < 3; ++p) {
    views[p]->n = parts[p].n;
    views[p]->k = parts[p].k;
    views[p]->w = base + off[p][0];
    views[p]->s = base + off[p][1];
  }
  return e;
}

}  // namespace xenithium::arch::ds41
