// Xenithium · ds41 compact experts upload. See iq_experts.hpp. Our port on Xenithium (Niluthon, Apache-2.0).
#include "iq_experts.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>

#include "xenithium/util/json.hpp"

namespace xenithium::arch::ds41 {
namespace kd = xenithium::kernels::ds41;

namespace {
[[noreturn]] void fail(const std::string &w) { throw std::runtime_error("ds41 iq upload: " + w); }
constexpr int64_t up256(int64_t v) { return (v + 255) / 256 * 256; }
struct TensorRef { int64_t n = 0, rowbytes = 0, begin = 0, end = 0; };
}  // namespace

int64_t IqExpertSet::bytes() const {
  int64_t b = static_cast<int64_t>(table_buf.bytes());
  for (const Buffer &x : blobs) b += static_cast<int64_t>(x.bytes());
  return b;
}

int iq_format_of_row_bytes(int64_t row_bytes, int64_t k) {
  if (k % 256) return -1;
  const int64_t nb = k / 256;
  if (row_bytes % nb) return -1;
  const int64_t bb = row_bytes / nb;
  for (int f = 0; f < 4; ++f)
    if (bb == kd::kIqBlockBytes[f]) return f;
  return -1;
}

IqExpertSet upload_iq_experts(const std::string &dir, int layer, int n_experts, int hidden, int inter, DeviceAllocator &dst, int64_t blob_bytes) {
  char fn[64];
  std::snprintf(fn, sizeof fn, "experts-iq-L%02d.safetensors", layer);
  const std::string path = dir + "/" + fn;
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open " + path);
  uint64_t hlen = 0;
  f.read(reinterpret_cast<char *>(&hlen), 8);
  if (!f || hlen == 0 || hlen > (1ull << 30)) fail(path + ": bad safetensors header length");
  std::string htxt(hlen, '\0');
  f.read(htxt.data(), static_cast<std::streamsize>(hlen));
  if (!f) fail(path + ": short header");
  xenithium::json::Value hv;
  std::string err;
  if (!xenithium::json::parse(htxt, hv, &err)) fail(path + ": header json: " + err);
  const int64_t data0 = 8 + static_cast<int64_t>(hlen);
  auto ref = [&](int e, const char *mat) {
    const std::string name = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(e) + "." + mat + ".iq_blocks";
    const xenithium::json::Value *t = hv.get(name);
    if (!t) fail(path + ": missing tensor " + name);
    const xenithium::json::Value *dt = t->get("dtype"), *sh = t->get("shape"), *off = t->get("data_offsets");
    if (!dt || !sh || !off || dt->str != "U8" || sh->arr.size() != 2 || off->arr.size() != 2) fail(path + ": " + name + ": not U8 [N][rowbytes] with data_offsets");
    TensorRef r;
    r.n = static_cast<int64_t>(sh->arr[0].num);
    r.rowbytes = static_cast<int64_t>(sh->arr[1].num);
    r.begin = static_cast<int64_t>(off->arr[0].num);
    r.end = static_cast<int64_t>(off->arr[1].num);
    if (r.end - r.begin != r.n * r.rowbytes) fail(path + ": " + name + ": data_offsets do not match the shape");
    return r;
  };
  // layout: every expert = gu (gate rows then up rows) | dn, each 256-aligned; experts packed into blobs of <= blob_bytes
  struct One { TensorRef g, u, d; IqExpertLayout lay; int blob = 0; };
  std::vector<One> ex(static_cast<size_t>(n_experts));
  std::vector<int64_t> blob_size(1, 0);
  for (int e = 0; e < n_experts; ++e) {
    One &o = ex[static_cast<size_t>(e)];
    o.g = ref(e, "gate_proj"); o.u = ref(e, "up_proj"); o.d = ref(e, "down_proj");
    if (o.g.n != inter || o.u.n != inter || o.d.n != hidden) fail(path + ": expert " + std::to_string(e) + ": row counts do not match the config");
    if (o.g.rowbytes != o.u.rowbytes) fail(path + ": expert " + std::to_string(e) + ": gate and up must share a format");
    o.lay.gu_fmt = iq_format_of_row_bytes(o.g.rowbytes, hidden);
    o.lay.dn_fmt = iq_format_of_row_bytes(o.d.rowbytes, inter);
    if (o.lay.gu_fmt < 0 || o.lay.dn_fmt < 0) fail(path + ": expert " + std::to_string(e) + ": row bytes match no IQ block format");
    const int64_t gu_bytes = o.g.n * o.g.rowbytes + o.u.n * o.u.rowbytes, dn_bytes = o.d.n * o.d.rowbytes;
    o.lay.gu_off = 0; o.lay.dn_off = up256(gu_bytes); o.lay.bytes = up256(o.lay.dn_off + dn_bytes);
    if (blob_size.back() > 0 && blob_size.back() + o.lay.bytes > blob_bytes) blob_size.push_back(0);
    o.blob = static_cast<int>(blob_size.size()) - 1;
    o.lay.gu_off += blob_size.back(); o.lay.dn_off += blob_size.back();
    blob_size.back() += o.lay.bytes;
  }
  IqExpertSet es;
  es.layer = layer;
  es.count = n_experts;
  for (int64_t sz : blob_size) es.blobs.emplace_back(&dst, dst.alloc(static_cast<size_t>(sz), 256), static_cast<size_t>(sz));
  std::vector<uint8_t> stage;
  const size_t piece = 1u << 30;  // device copies in <= 1 GiB pieces (copy engine hang on larger ones)
  auto put_matrix = [&](const TensorRef &t, uint8_t *to) {
    const size_t total = static_cast<size_t>(t.end - t.begin);
    for (size_t off = 0; off < total; off += piece) {
      const size_t n = std::min(piece, total - off);
      stage.resize(n);
      f.seekg(data0 + t.begin + static_cast<int64_t>(off));
      f.read(reinterpret_cast<char *>(stage.data()), static_cast<std::streamsize>(n));
      if (!f) fail(path + ": short tensor data");
      dst.copy_in(to + off, stage.data(), n);
    }
  };
  std::vector<const uint8_t *> gu_p(static_cast<size_t>(n_experts)), dn_p(static_cast<size_t>(n_experts));
  std::vector<uint8_t> gf(static_cast<size_t>(n_experts)), df(static_cast<size_t>(n_experts));
  for (int e = 0; e < n_experts; ++e) {
    const One &o = ex[static_cast<size_t>(e)];
    uint8_t *base = static_cast<uint8_t *>(es.blobs[static_cast<size_t>(o.blob)].data());
    // o.lay offsets include the blob-local base already
    uint8_t *gu = base + o.lay.gu_off, *dn = base + o.lay.dn_off;
    put_matrix(o.g, gu);
    put_matrix(o.u, gu + o.g.n * o.g.rowbytes);
    put_matrix(o.d, dn);
    gu_p[static_cast<size_t>(e)] = gu; dn_p[static_cast<size_t>(e)] = dn;
    gf[static_cast<size_t>(e)] = static_cast<uint8_t>(o.lay.gu_fmt); df[static_cast<size_t>(e)] = static_cast<uint8_t>(o.lay.dn_fmt);
  }
  const size_t pb = static_cast<size_t>(n_experts) * sizeof(void *), fb = (static_cast<size_t>(n_experts) + 15) / 16 * 16;
  std::vector<uint8_t> tb(2 * pb + 2 * fb, 0);
  std::memcpy(tb.data(), gu_p.data(), pb);
  std::memcpy(tb.data() + pb, dn_p.data(), pb);
  std::memcpy(tb.data() + 2 * pb, gf.data(), gf.size());
  std::memcpy(tb.data() + 2 * pb + fb, df.data(), df.size());
  es.table_buf = Buffer(&dst, dst.alloc(tb.size(), 256), tb.size());
  dst.copy_in(es.table_buf.data(), tb.data(), tb.size());
  uint8_t *t0 = static_cast<uint8_t *>(es.table_buf.data());
  es.table.gu = reinterpret_cast<const uint8_t *const *>(t0);
  es.table.dn = reinterpret_cast<const uint8_t *const *>(t0 + pb);
  es.table.gu_fmt = t0 + 2 * pb;
  es.table.dn_fmt = t0 + 2 * pb + fb;
  return es;
}

}  // namespace xenithium::arch::ds41
