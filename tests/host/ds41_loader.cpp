// ds41 loader host gate. No device code, no GPU. Parts:
//   [numbers]    sha256 vectors, the number formats (bf16 f16 e4m3 e8m0 e2m1), w4 / fp8-block / mxfp4 dequant on hand-built matrices
//   [synthetic]  a small converter-shaped directory written here: loads, sha check, every refusal (dtype, shape, qzeros, sha, size, range),
//                a not-host-visible allocator (chunked staging path)
//   [real]       the converted layers 0 and 2, head, norm and embed (layers 0,1 in m1, layer 2 + head in m2): header audit, the tensor set of
//                layers 0 and 2 equals the M1 arch plan (names, dtypes, shapes), sha256 of every tensor read against manifest.json, trunk
//                BF16 and expert dequant against the converter's golden (tests/data/ds41/loader_golden.tsv, made by loader_golden_gen.py
//                from the SOURCE shards / the converter's own unpack), every one of the 384 experts of layers 0 and 2 read and hashed
// Data directories: DS41_LOADER_DIRS (colon separated) or the two default octoserver-tests directories; missing data = SKIP.
// DS41_LOADER_FULL=0 skips the all-experts sweep.
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>

#include "ds41_common.hpp"
#include "xenithium/arch/deepseek41/names.hpp"
#include "xenithium/arch/ds41/loader.hpp"
#include "xenithium/util/json.hpp"

namespace fs = std::filesystem;
namespace d41 = xenithium::arch::deepseek41;
namespace ld = xenithium::arch::ds41;
namespace json = xenithium::json;
namespace m = xenithium::model;
using ds41test::Tally;

static std::string src_dir() {
#ifdef XENITHIUM_SOURCE_DIR
  return XENITHIUM_SOURCE_DIR;
#else
  return ".";
#endif
}
static std::string read_all(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}
static uint32_t fbits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
static std::string sha_f32(const std::vector<float> &v) { return ld::sha256_hex(v.data(), v.size() * 4); }
template <class F>
static bool throws_with(F &&f, const std::string &needle) {
  try {
    f();
  } catch (const std::exception &e) {
    return std::string(e.what()).find(needle) != std::string::npos;
  }
  return false;
}

// ---- numbers -------------------------------------------------------------------------------------------------------------
static void numbers(Tally &t) {
  std::printf("[numbers]\n");
  t.check(ld::sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 empty");
  t.check(ld::sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
  const std::string two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  t.check(ld::sha256_hex(two.data(), two.size()) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "sha256 448-bit message");
  {
    ld::Sha256 s;
    const std::string a(1000, 'a');
    for (int i = 0; i < 1000; ++i) s.update(a.data(), a.size());  // 1 000 000 x 'a', fed in blocks that straddle 64
    t.check(s.hex() == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "sha256 million a");
  }
  {
    ld::Sha256 s;  // odd chunk sizes give the same digest as one call
    std::string x(1000, 0);
    for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<char>(i * 7);
    for (size_t i = 0; i < x.size(); i += 37) s.update(x.data() + i, std::min<size_t>(37, x.size() - i));
    t.check(s.hex() == ld::sha256_hex(x.data(), x.size()), "sha256 chunked == one shot");
  }
  t.check(ld::bf16_to_f32(0x3f80) == 1.0f && ld::bf16_to_f32(0xc000) == -2.0f && fbits(ld::bf16_to_f32(0x8000)) == 0x80000000u, "bf16");
  t.check(ld::f16_to_f32(0x3c00) == 1.0f && ld::f16_to_f32(0x0001) == std::ldexp(1.0f, -24) && ld::f16_to_f32(0x7bff) == 65504.0f && ld::f16_to_f32(0xfc00) == -INFINITY &&
              ld::f16_to_f32(0x0400) == std::ldexp(1.0f, -14) && ld::f16_to_f32(0x03ff) == 1023.0f * std::ldexp(1.0f, -24) && std::isnan(ld::f16_to_f32(0x7e00)),
          "f16 (normal, subnormal, max, inf, nan)");
  t.check(ld::e4m3_to_f32(0x38) == 1.0f && ld::e4m3_to_f32(0x7e) == 448.0f && ld::e4m3_to_f32(0x01) == std::ldexp(1.0f, -9) && ld::e4m3_to_f32(0xb8) == -1.0f &&
              ld::e4m3_to_f32(0x08) == std::ldexp(1.0f, -6) && ld::e4m3_to_f32(0x07) == 7 * std::ldexp(1.0f, -9) && std::isnan(ld::e4m3_to_f32(0x7f)) && std::isnan(ld::e4m3_to_f32(0xff)),
          "e4m3 (1, 448, min subnormal, sign, nan)");
  t.check(ld::e8m0_to_f32(127) == 1.0f && ld::e8m0_to_f32(0) == std::ldexp(1.0f, -127) && ld::e8m0_to_f32(254) == std::ldexp(1.0f, 127) && std::isnan(ld::e8m0_to_f32(255)), "e8m0");
  {
    const float want[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    bool ok = true;
    for (int i = 0; i < 16; ++i) ok = ok && fbits(ld::e2m1_to_f32(static_cast<uint8_t>(i))) == fbits(want[i]);
    t.check(ok, "e2m1 table");
  }
  std::mt19937 rng(7);
  {  // w4: build qweight from chosen codes (independent of dequant_w4), include a non-uniform zero point
    const int64_t n = 24, k = 384;
    std::vector<int> code(static_cast<size_t>(n * k));  // stored nibble 0..15
    for (auto &c : code) c = static_cast<int>(rng() % 16);
    std::vector<uint32_t> qw(static_cast<size_t>(k / 8 * n)), qz(static_cast<size_t>(k / 128 * n / 8), 0x77777777u);
    std::vector<uint16_t> sc(static_cast<size_t>(k / 128 * n));
    for (int64_t kk = 0; kk < k; ++kk)
      for (int64_t nn = 0; nn < n; ++nn) qw[static_cast<size_t>(kk / 8 * n + nn)] |= static_cast<uint32_t>(code[static_cast<size_t>(nn * k + kk)]) << (4 * (kk % 8));
    const uint16_t halves[6] = {0x3c00, 0x3800, 0x2c00, 0x4200, 0x0001, 0xb400};  // 1, .5, 2^-4, 3, 2^-24, -.25
    for (auto &s : sc) s = halves[rng() % 6];
    ld::W4View w{n, k, qw.data(), qz.data(), sc.data()};
    std::vector<float> out(static_cast<size_t>(n * k));
    ld::dequant_w4(w, out.data());
    bool ok = true;
    for (int64_t nn = 0; nn < n; ++nn)
      for (int64_t kk = 0; kk < k; ++kk)
        ok = ok && out[static_cast<size_t>(nn * k + kk)] == static_cast<float>(code[static_cast<size_t>(nn * k + kk)] - 8) * ld::f16_to_f32(sc[static_cast<size_t>(kk / 128 * n + nn)]);
    t.check(ok, "w4 dequant == (stored - 8) * scale[k/128][n], layout [n][k]");
    qz[1 * (n / 8) + 1] = 0x77777776u;  // column 8 of group 1 gets zero point 7: only its values move
    std::vector<float> out2(out.size());
    ld::dequant_w4(w, out2.data());
    bool moved = true, rest = true;
    for (int64_t nn = 0; nn < n; ++nn)
      for (int64_t kk = 0; kk < k; ++kk) {
        const size_t i = static_cast<size_t>(nn * k + kk);
        const bool hit = (kk / 128 == 1) && nn == 8;
        (hit ? moved : rest) = (hit ? moved : rest) && (hit ? out2[i] != out[i] : out2[i] == out[i]);
      }
    t.check(moved && rest, "w4 dequant honours qzeros (nibble + 1 is the zero point)");
  }
  {  // fp8 block: n, k not multiples of 32
    const int64_t n = 45, k = 70, b = 32;
    std::vector<uint8_t> w(static_cast<size_t>(n * k)), s(static_cast<size_t>(2 * 3));
    for (auto &x : w) x = static_cast<uint8_t>(rng());
    for (auto &x : s) x = static_cast<uint8_t>(120 + rng() % 12);
    std::vector<float> out(w.size());
    ld::dequant_fp8_block(w.data(), s.data(), n, k, 32, out.data());
    bool ok = true;
    for (int64_t r = 0; r < n; ++r)
      for (int64_t c = 0; c < k; ++c) {
        const float a = ld::e4m3_to_f32(w[static_cast<size_t>(r * k + c)]) * std::ldexp(1.0f, s[static_cast<size_t>((r / b) * 3 + c / b)] - 127), o = out[static_cast<size_t>(r * k + c)];
        ok = ok && (std::isnan(a) ? std::isnan(o) : fbits(a) == fbits(o));
      }
    t.check(ok, "fp8 e4m3 x e8m0 32x32 block dequant");
  }
  {  // mxfp4: low nibble = even k
    const int64_t n = 3, k = 64;
    std::vector<uint8_t> w(static_cast<size_t>(n * k / 2)), s(static_cast<size_t>(n * k / 32));
    for (auto &x : w) x = static_cast<uint8_t>(rng());
    for (auto &x : s) x = static_cast<uint8_t>(124 + rng() % 6);
    std::vector<float> out(static_cast<size_t>(n * k));
    ld::dequant_mxfp4(w.data(), s.data(), n, k, out.data());
    const float tab[16] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    bool ok = true;
    for (int64_t r = 0; r < n; ++r)
      for (int64_t c = 0; c < k; ++c) {
        const uint8_t byte = w[static_cast<size_t>(r * k / 2 + c / 2)];
        const float want = tab[(c % 2 == 0) ? byte & 15 : byte >> 4] * std::ldexp(1.0f, s[static_cast<size_t>(r * k / 32 + c / 32)] - 127);
        ok = ok && fbits(want) == fbits(out[static_cast<size_t>(r * k + c)]);
      }
    t.check(ok, "mxfp4 dequant, low nibble = even index");
  }
}

// ---- synthetic directory -------------------------------------------------------------------------------------------------
struct SynthTensor {
  std::string name, dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> data;
};

static void write_st(const std::string &path, const std::vector<SynthTensor> &ts, std::string scheme) {
  std::string h = "{\"__metadata__\":{\"format\":\"pt\",\"xenithium_scheme\":\"" + scheme + "\"}";
  uint64_t off = 0;
  for (const auto &t : ts) {
    h += ",\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i) h += (i ? "," : "") + std::to_string(t.shape[i]);
    h += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.data.size()) + "]}";
    off += t.data.size();
  }
  h += "}";
  while (h.size() % 8) h += ' ';
  std::ofstream f(path, std::ios::binary);
  const uint64_t n = h.size();
  f.write(reinterpret_cast<const char *>(&n), 8);
  f.write(h.data(), static_cast<std::streamsize>(h.size()));
  for (const auto &t : ts) f.write(reinterpret_cast<const char *>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
}

static std::string manifest_for(const std::map<std::string, std::pair<std::string, std::vector<SynthTensor>>> &files, const std::string &dir) {
  std::string s = "{\"format\":\"ds41-w4\",\"files\":{";
  bool first = true;
  for (const auto &[fn, v] : files) {
    s += (first ? "" : ",") + std::string("\"") + fn + "\":{\"bytes\":" + std::to_string(fs::file_size(dir + "/" + fn)) + ",\"scheme\":\"" + v.first + "\",\"tensors\":{";
    first = false;
    bool f2 = true;
    for (const auto &t : v.second) {
      s += (f2 ? "" : ",") + std::string("\"") + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
      f2 = false;
      for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? "," : "") + std::to_string(t.shape[i]);
      s += "],\"sha256\":\"" + ld::sha256_hex(t.data.data(), t.data.size()) + "\"}";
    }
    s += "}}";
  }
  return s + "}}";
}

// An allocator that is NOT host visible: the loader must go through its staging chunks and copy_in.
class FarAllocator final : public ld::DeviceAllocator {
 public:
  void *alloc(size_t b, size_t a) override { ++allocs; return host.alloc(b, a); }
  void release(void *p) noexcept override { host.release(p); }
  void copy_in(void *d, const void *s, size_t b) override { ++copies; host.copy_in(d, s, b); }
  const char *name() const override { return "far"; }
  ld::HostAllocator host;
  int allocs = 0, copies = 0;
};

static std::vector<uint8_t> rnd_bytes(std::mt19937 &r, size_t n) {
  std::vector<uint8_t> v(n);
  for (auto &b : v) b = static_cast<uint8_t>(r());
  return v;
}

static void synthetic(Tally &t) {
  std::printf("[synthetic directory]\n");
  const std::string dir = (fs::temp_directory_path() / ("ds41-loader-test-" + std::to_string(getpid()))).string();
  fs::remove_all(dir);
  fs::create_directories(dir);
  struct Cleanup { std::string d; ~Cleanup() { std::error_code ec; fs::remove_all(d, ec); } } cleanup{dir};
  fs::copy_file(src_dir() + "/tests/data/ds41/config.json", dir + "/config.json");
  std::mt19937 rng(11);
  const d41::Config c = d41::Config::parse([&] { json::Value v; json::parse(read_all(dir + "/config.json"), v); return v; }());
  const int64_t D = c.hidden, I = c.moe_inter;
  std::vector<SynthTensor> ex, tr;
  const std::string pre = ld::expert_prefix(c, 0, 3);
  t.check(pre == "model.language_model.layers.0.mlp.experts.3." && ld::expert_prefix(c, c.layers + 1, 5) == "model.language_model.mtp.1.mlp.experts.5." && ld::trunk_file_stem(c, 2) == "trunk-L02" &&
              ld::trunk_file_stem(c, c.layers) == "trunk-mtp0",
          "names: expert prefix (backbone, MTP), trunk file stem");
  struct P { const char *proj; int64_t n, k; } ps[3] = {{"gate_proj", I, D}, {"up_proj", I, D}, {"down_proj", D, I}};
  for (const P &p : ps) {
    ex.push_back({pre + p.proj + ".qweight", "I32", {p.k / 8, p.n}, rnd_bytes(rng, static_cast<size_t>(p.k / 8 * p.n * 4))});
    std::vector<uint8_t> z(static_cast<size_t>(p.k / 128 * p.n / 8 * 4));
    for (size_t i = 0; i < z.size(); i += 4) { z[i] = z[i + 1] = z[i + 2] = z[i + 3] = 0x77; }
    ex.push_back({pre + p.proj + ".qzeros", "I32", {p.k / 128, p.n / 8}, z});
    std::vector<uint8_t> s(static_cast<size_t>(p.k / 128 * p.n * 2));
    for (size_t i = 0; i < s.size(); i += 2) { s[i] = static_cast<uint8_t>(rng()); s[i + 1] = 0x2c;  /* 2^-4-ish positive normals */ }
    ex.push_back({pre + p.proj + ".scales", "F16", {p.k / 128, p.n}, s});
  }
  tr.push_back({"layers.0.attn_norm.weight", "BF16", {D}, rnd_bytes(rng, static_cast<size_t>(D * 2))});
  tr.push_back({"layers.0.hc_attn_scale", "F32", {3}, rnd_bytes(rng, 12)});
  write_st(dir + "/experts-L00.safetensors", ex, "w4g128-sym-rtn");
  write_st(dir + "/trunk-L00.safetensors", tr, "trunk-bf16");
  std::map<std::string, std::pair<std::string, std::vector<SynthTensor>>> files = {{"experts-L00.safetensors", {"w4g128-sym-rtn", ex}}, {"trunk-L00.safetensors", {"trunk-bf16", tr}}};
  { std::ofstream(dir + "/manifest.json") << manifest_for(files, dir); }

  ld::Store st = ld::Store::open({dir});
  t.check(st.tensor_count() == 11 && st.has_layer(0) && !st.has_layer(1) && st.has_experts(0) && !st.has_experts(2) && st.config().hidden == 5120, "store: 11 tensors, layer 0 trunk + experts present, layer 1 absent");
  t.check(st.manifest_sha(ex[0].name) == ld::sha256_hex(ex[0].data.data(), ex[0].data.size()) && st.manifest_scheme(tr[0].name) == "trunk-bf16", "store: manifest sha and scheme per tensor");
  ld::HostAllocator ha;
  {
    ld::Loader L(st, ha);
    ld::ExpertBlob e = L.load_expert(0, 3);
    bool same = true;
    for (int p = 0; p < 3; ++p) {
      const ld::W4View &w = p == 0 ? e.gate : p == 1 ? e.up : e.down;
      same = same && w.n == ps[p].n && w.k == ps[p].k && !std::memcmp(w.qweight, ex[static_cast<size_t>(3 * p)].data.data(), ex[static_cast<size_t>(3 * p)].data.size()) &&
             !std::memcmp(w.qzeros, ex[static_cast<size_t>(3 * p + 1)].data.data(), ex[static_cast<size_t>(3 * p + 1)].data.size()) &&
             !std::memcmp(w.scales, ex[static_cast<size_t>(3 * p + 2)].data.data(), ex[static_cast<size_t>(3 * p + 2)].data.size()) && reinterpret_cast<uintptr_t>(w.qweight) % 256 == 0;
    }
    t.check(same, "expert blob: shapes and all nine tensors byte-equal to what was written, 256-aligned");
    t.check(L.stats().tensors == 9 && L.stats().hashed == 9, "stats: 9 tensors read, 9 hashed");
    ld::LoadedTensor n = L.load("layers.0.attn_norm.weight");
    t.check(n.dtype == m::DType::bf16 && n.shape == std::vector<int64_t>{D} && !std::memcmp(n.buf.data(), tr[0].data.data(), tr[0].data.size()), "single tensor: dtype, shape, bytes");
    ld::TrunkLayer tl = L.load_trunk(0);
    t.check(tl.t.size() == 2 && tl.at("layers.0.hc_attn_scale").dtype == m::DType::f32, "trunk layer: both tensors, dtype kept");
    t.check(throws_with([&] { tl.at("nope"); }, "no tensor nope") && throws_with([&] { L.load("nope"); }, "no tensor nope"), "absent tensor refused");
    t.check(throws_with([&] { L.load_expert(0, 384); }, "out of range") && throws_with([&] { L.load_expert(0, -1); }, "out of range") && throws_with([&] { L.load_expert(99, 0); }, "out of range") &&
                throws_with([&] { L.load_trunk(40 + 3); }, "out of range"),
            "expert / layer out of range refused");
    t.check(throws_with([&] { L.load_expert(0, 4); }, "missing"), "expert not in the files refused");
    t.check(throws_with([&] { L.load_trunk(1); }, "not in the store"), "trunk file absent refused");
  }
  {  // not host visible: staging chunks of 1000 bytes
    FarAllocator fa;
    ld::LoadOptions o;
    o.staging_bytes = 1000;
    ld::Loader L(st, fa, o);
    ld::LoadedTensor n = L.load("layers.0.attn_norm.weight");
    t.check(!std::memcmp(n.buf.data(), tr[0].data.data(), tr[0].data.size()) && fa.copies == 11, "far allocator: staged through 1000-byte chunks (11 copies for 10240 bytes), same bytes");
    ld::ExpertBlob e = L.load_expert(0, 3);  // qzeros check is skipped for a buffer the host cannot see, sha still checked
    t.check(e.gate.n == I && L.stats().hashed == 10, "far allocator: expert loads, sha checked");
  }
  // refusals: copies of the directory with one thing wrong
  auto variant = [&](const std::string &tag, auto &&mutate) {
    const std::string d2 = dir + "-" + tag;
    fs::remove_all(d2);
    fs::copy(dir, d2, fs::copy_options::recursive);
    mutate(d2);
    return d2;
  };
  auto flip_byte = [&](const std::string &d, const std::string &file, uint64_t from_end) {
    std::fstream f(d + "/" + file, std::ios::in | std::ios::out | std::ios::binary);
    f.seekg(-static_cast<std::streamoff>(from_end), std::ios::end);
    char ch;
    f.get(ch);
    f.seekp(-static_cast<std::streamoff>(from_end), std::ios::end);
    f.put(static_cast<char>(ch ^ 1));
  };
  {
    const std::string d2 = variant("badsha", [&](const std::string &d) { flip_byte(d, "trunk-L00.safetensors", 3); });
    t.check(throws_with([&] { ld::Store s2 = ld::Store::open({d2}); ld::Loader(s2, ha).load("layers.0.hc_attn_scale"); }, "sha256"), "a flipped byte fails the sha check");
    ld::Store s2 = ld::Store::open({d2});
    ld::LoadOptions o;
    o.verify_sha = false;
    t.check(ld::Loader(s2, ha, o).load("layers.0.hc_attn_scale").numel() == 3, "verify_sha=false reads it anyway");
    fs::remove_all(d2);
  }
  {
    const std::string d2 = variant("zeros", [&](const std::string &d) {
      // change one qzeros word of the up projection, fix the manifest so only the qzeros check can catch it
      auto ex2 = ex;
      ex2[4].data[8] = 0x78;
      write_st(d + "/experts-L00.safetensors", ex2, "w4g128-sym-rtn");
      auto f2 = files;
      f2["experts-L00.safetensors"].second = ex2;
      std::ofstream(d + "/manifest.json") << manifest_for(f2, d);
    });
    ld::Store s2 = ld::Store::open({d2});
    t.check(throws_with([&] { ld::Loader(s2, ha).load_expert(0, 3); }, "uniform zero point"), "qzeros other than 0x77777777 refused");
    fs::remove_all(d2);
  }
  // a rewritten directory: the given tensors, a consistent manifest (so only the loader's own checks can object)
  auto rewrite = [&](const std::string &d, const std::vector<SynthTensor> &ex2, const std::vector<SynthTensor> &tr2) {
    write_st(d + "/experts-L00.safetensors", ex2, "w4g128-sym-rtn");
    write_st(d + "/trunk-L00.safetensors", tr2, "trunk-bf16");
    std::map<std::string, std::pair<std::string, std::vector<SynthTensor>>> f2 = {{"experts-L00.safetensors", {"w4g128-sym-rtn", ex2}}, {"trunk-L00.safetensors", {"trunk-bf16", tr2}}};
    std::ofstream(d + "/manifest.json") << manifest_for(f2, d);
  };
  {
    const std::string d2 = variant("shape", [&](const std::string &d) { auto e2 = ex; std::swap(e2[0].shape[0], e2[0].shape[1]); rewrite(d, e2, tr); });
    t.check(throws_with([&] { ld::Store s2 = ld::Store::open({d2}); ld::Loader(s2, ha).load_expert(0, 3); }, "shape"), "transposed qweight shape refused");
    fs::remove_all(d2);
  }
  {
    const std::string d2 = variant("dtype", [&](const std::string &d) { auto e2 = ex; e2[2].dtype = "BF16"; rewrite(d, e2, tr); });
    t.check(throws_with([&] { ld::Store s2 = ld::Store::open({d2}); ld::Loader(s2, ha).load_expert(0, 3); }, "dtype"), "scales stored as BF16 instead of F16 refused");
    fs::remove_all(d2);
  }
  {
    const std::string d2 = variant("trunkdt", [&](const std::string &d) { auto t2 = tr; t2[0].dtype = "F16"; rewrite(d, ex, t2); });
    t.check(throws_with([&] { ld::Store s2 = ld::Store::open({d2}); ld::Loader(s2, ha).load_trunk(0); }, "BF16 or F32"), "an F16 trunk tensor refused");
    fs::remove_all(d2);
  }
  {
    const std::string d2 = variant("mandtype", [&](const std::string &d) {
      auto f2 = files;
      f2["trunk-L00.safetensors"].second[1].dtype = "BF16";  // the manifest claims something the header does not
      std::ofstream(d + "/manifest.json") << manifest_for(f2, d);
    });
    t.check(throws_with([&] { ld::Store::open({d2}); }, "in the manifest"), "manifest / header dtype mismatch refused at open");
    fs::remove_all(d2);
  }
  {
    const std::string d2 = variant("trunc", [&](const std::string &d) { fs::resize_file(d + "/experts-L00.safetensors", fs::file_size(d + "/experts-L00.safetensors") - 100); });
    t.check(throws_with([&] { ld::Store::open({d2}); }, ""), "a truncated expert file refused at open");
    fs::remove_all(d2);
  }
  {
    const std::string d2 = variant("gone", [&](const std::string &d) { fs::remove(d + "/trunk-L00.safetensors"); });
    t.check(throws_with([&] { ld::Store::open({d2}); }, "missing"), "a file the manifest lists but the directory lacks refused");
    fs::remove_all(d2);
  }
  {
    const std::string d2 = variant("nocfg", [&](const std::string &d) { fs::remove(d + "/config.json"); });
    t.check(throws_with([&] { ld::Store::open({d2}); }, "config.json"), "no config.json refused");
    fs::remove_all(d2);
  }
  t.check(ld::Store::open({dir, dir}).tensor_count() == 11, "the same tensor (same sha in both manifests) in two directories is accepted once");
  {
    const std::string d2 = variant("dupdiff", [&](const std::string &d) { auto t2 = tr; t2[1].data[0] ^= 1; write_st(d + "/trunk-L00.safetensors", t2, "trunk-bf16"); auto f2 = files; f2["trunk-L00.safetensors"].second = t2; std::ofstream(d + "/manifest.json") << manifest_for(f2, d); });
    t.check(throws_with([&] { ld::Store::open({dir, d2}); }, "two places"), "the same tensor name with different contents in two directories refused");
    fs::remove_all(d2);
  }
  t.check(throws_with([&] { ld::Store::open({}); }, "no directory") && throws_with([&] { ld::Store::open({dir + "/absent"}); }, "not a directory"), "no / absent directory refused");
}

// ---- real data -----------------------------------------------------------------------------------------------------------
struct GoldenRow {
  std::vector<std::string> f;
};

static std::vector<GoldenRow> read_golden(const std::string &path) {
  std::vector<GoldenRow> rows;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    GoldenRow r;
    std::stringstream ss(line);
    std::string x;
    while (std::getline(ss, x, '\t')) r.f.push_back(x);
    if (!r.f.empty()) rows.push_back(r);
  }
  return rows;
}

static std::vector<std::string> data_dirs() {
  std::vector<std::string> d;
  if (const char *e = std::getenv("DS41_LOADER_DIRS")) {
    std::stringstream ss(e);
    std::string x;
    while (std::getline(ss, x, ':'))
      if (!x.empty()) d.push_back(x);
    return d;
  }
  const std::string h = std::getenv("HOME") ? std::getenv("HOME") : "";
  return {h + "/octoserver-tests/xenithium-upgrades/xen-ds41-data/m1", h + "/octoserver-tests/xenithium-upgrades/xen-ds41-data/m2"};
}

// the set of trunk tensors the M1 arch plan expects for a layer, as the converter writes them: fp8 weights become bf16, scales are dropped
static std::map<std::string, std::pair<m::DType, std::vector<int64_t>>> plan_trunk(const d41::Config &c, int layer, int *n_fp8 = nullptr) {
  std::map<std::string, std::pair<m::DType, std::vector<int64_t>>> out;
  for (const d41::TensorSpec &s : d41::layer_tensors(c, d41::role_table(c), layer)) {
    if (s.name.size() > 6 && s.name.compare(s.name.size() - 6, 6, ".scale") == 0 && s.dtype == m::DType::f8_e8m0) continue;
    if (s.dtype == m::DType::f8_e4m3 && n_fp8) ++*n_fp8;
    out[s.name] = {s.dtype == m::DType::f8_e4m3 ? m::DType::bf16 : s.dtype, s.shape};
  }
  return out;
}

static void real(Tally &tally) {
  struct V { Tally &t; void check(bool ok, const std::string &w) { t.check(ok, w); if (ok) std::printf("  ok  %s\n", w.c_str()); } } t{tally};
  std::printf("[real converted data]\n");
  const std::vector<std::string> dirs = data_dirs();
  for (const auto &d : dirs)
    if (!fs::exists(d + "/manifest.json")) {
      std::printf("SKIP  %s has no manifest.json (set DS41_LOADER_DIRS); real-data checks not run\n", d.c_str());
      return;
    }
  const std::string golden_path = src_dir() + "/tests/data/ds41/loader_golden.tsv";
  if (!fs::exists(golden_path)) {
    std::printf("SKIP  %s missing\n", golden_path.c_str());
    return;
  }
  auto tstart = std::chrono::steady_clock::now();
  ld::Store st = ld::Store::open(dirs);
  const d41::Config &c = st.config();
  std::printf("  store: %zu tensors from %zu dirs, open %.1f s\n", st.tensor_count(), dirs.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - tstart).count());
  t.check(st.has_layer(0) && st.has_experts(0) && st.has_layer(2) && st.has_experts(2) && !st.has_layer(3), "store holds layers 0 and 2 (trunk + experts) and not layer 3");
  ld::HostAllocator ha;
  ld::Loader L(st, ha);
  const auto golden = read_golden(golden_path);
  std::map<std::string, std::string> g_trunk32, g_raw, g_top;
  for (const auto &r : golden) {
    if (r.f[0] == "trunk32") g_trunk32[r.f[1]] = r.f[3];
    if (r.f[0] == "trunkraw") g_raw[r.f[1]] = r.f[3];
    if (r.f[0] == "top") g_top[r.f[1]] = r.f[3];
  }
  for (int layer : {0, 2}) {
    const std::string tag = "layer " + std::to_string(layer) + ": ";
    ld::TrunkLayer tl = L.load_trunk(layer);
    int plan_fp8 = 0;
    const auto plan = plan_trunk(c, layer, &plan_fp8);
    bool names = tl.t.size() == plan.size(), types = true;
    std::string why;
    for (const auto &[n, v] : plan) {
      auto it = tl.t.find(n);
      if (it == tl.t.end()) { names = false; why += " missing " + n; continue; }
      if (it->second.dtype != v.first || it->second.shape != v.second) { types = false; why += " type/shape " + n; }
    }
    t.check(names && types, tag + "trunk tensors = the M1 arch plan (names, dtype, shape; fp8 -> bf16, scales dropped)" + why);
    int n32 = 0, nraw = 0;
    bool ok32 = true, okraw = true;
    for (const auto &[n, lt] : tl.t) {
      if (auto g = g_trunk32.find(n); g != g_trunk32.end()) {
        std::vector<float> f(static_cast<size_t>(lt.numel()));
        ld::dequant_bf16(static_cast<const uint16_t *>(lt.buf.data()), f.data(), lt.numel());
        const bool same = sha_f32(f) == g->second;
        ok32 = ok32 && same;
        if (!same) std::printf("FAIL  %s dequant sha differs from golden\n", n.c_str());
        ++n32;
      } else if (auto g2 = g_raw.find(n); g2 != g_raw.end()) {
        okraw = okraw && ld::sha256_hex(lt.buf.data(), lt.buf.bytes()) == g2->second;
        ++nraw;
      }
    }
    t.check(n32 == plan_fp8 && n32 >= 8 && ok32, tag + std::to_string(n32) + " fp8-derived trunk tensors: bf16 -> f32 equals the converter's exact dequant of the SOURCE (golden sha)");
    t.check(nraw == static_cast<int>(plan.size()) - plan_fp8 && okraw, tag + std::to_string(nraw) + " verbatim trunk tensors equal the SOURCE bytes (golden sha)");
    // experts: golden dequant sha
    int ne = 0;
    bool oke = true;
    std::map<std::pair<int, std::string>, std::vector<const GoldenRow *>> by;
    for (const auto &r : golden)
      if (r.f[0] == "expert" && std::stoi(r.f[1]) == layer) by[{std::stoi(r.f[2]), r.f[3]}].push_back(&r);
    std::set<int> ids;
    for (const auto &[k, v] : by) ids.insert(k.first);
    for (int e : ids) {
      ld::ExpertBlob b = L.load_expert(layer, e);
      const ld::W4View *w[3] = {&b.gate, &b.up, &b.down};
      const char *pn[3] = {"gate_proj", "up_proj", "down_proj"};
      for (int p = 0; p < 3; ++p) {
        auto it = by.find({e, pn[p]});
        if (it == by.end()) { oke = false; continue; }
        const GoldenRow &g = *it->second[0];
        std::vector<float> f(static_cast<size_t>(w[p]->n * w[p]->k));
        ld::dequant_w4(*w[p], f.data());
        const bool same = std::stoll(g.f[4]) == w[p]->n && std::stoll(g.f[5]) == w[p]->k && sha_f32(f) == g.f[6];
        oke = oke && same;
        if (!same) std::printf("FAIL  layer %d expert %d %s dequant differs from golden\n", layer, e, pn[p]);
        ++ne;
      }
    }
    t.check(ne >= 15 && oke, tag + std::to_string(ne) + " expert matrices (n x k from the config): w4 dequant == the converter's unpack + dequant (golden sha of the f32 matrix)");
    // the expert file: every expert, sha-verified against the manifest
    const char *full = std::getenv("DS41_LOADER_FULL");
    if (!full || std::string(full) != "0") {
      auto s0 = std::chrono::steady_clock::now();
      ld::Loader L2(st, ha);
      bool all = true;
      std::string err;
      try {
        for (int e = 0; e < c.experts_of(layer); ++e) ld::ExpertBlob b = L2.load_expert(layer, e);
      } catch (const std::exception &x) {
        all = false;
        err = x.what();
      }
      t.check(all && L2.stats().tensors == static_cast<uint64_t>(9 * c.experts_of(layer)) && L2.stats().hashed == L2.stats().tensors,
              tag + "all " + std::to_string(c.experts_of(layer)) + " experts read, " + std::to_string(L2.stats().hashed) + " tensors sha-verified, " + std::to_string(L2.stats().bytes >> 20) + " MiB, " +
                  std::to_string(static_cast<int>(std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count())) + " s " + err);
    }
  }
  // head, final norm, embed
  {
    ld::LoadedTensor head = L.load_top("head.weight"), norm = L.load_top("norm.weight"), emb = L.load_top("embed.weight");
    t.check(head.dtype == m::DType::bf16 && head.shape == std::vector<int64_t>({c.vocab, c.hidden}) && norm.dtype == m::DType::bf16 && norm.shape == std::vector<int64_t>({c.hidden}) &&
                emb.shape == std::vector<int64_t>({c.vocab, c.hidden}),
            "head.weight [vocab,hidden], norm.weight [hidden], embed.weight [vocab,hidden], all bf16");
    t.check(ld::sha256_hex(head.buf.data(), head.buf.bytes()) == g_top["head.weight"] && ld::sha256_hex(norm.buf.data(), norm.buf.bytes()) == g_top["norm.weight"] &&
                ld::sha256_hex(emb.buf.data(), emb.buf.bytes()) == g_top["embed.weight"],
            "head, norm, embed bytes equal the SOURCE (golden sha)");
    // a few logit-shaped sanity values: the bf16 rows widen without surprises (no NaN / inf in the first 4096 head rows' first 64 columns)
    bool fin = true;
    const uint16_t *h = static_cast<const uint16_t *>(head.buf.data());
    for (int r = 0; r < 4096; ++r)
      for (int cc = 0; cc < 64; ++cc) fin = fin && std::isfinite(ld::bf16_to_f32(h[static_cast<size_t>(r) * static_cast<size_t>(c.hidden) + static_cast<size_t>(cc)]));
    t.check(fin, "head rows are finite");
  }
  // refusals on the real store
  t.check(throws_with([&] { L.load_expert(5, 0); }, "missing") && throws_with([&] { L.load_trunk(5); }, "not in the store"), "a layer that was not converted (5) is refused by name");
}

int main() {
  Tally t;
  try {
    numbers(t);
    synthetic(t);
    real(t);
  } catch (const std::exception &e) {
    t.check(false, std::string("uncaught: ") + e.what());
  }
  return t.finish("ds41-loader");
}
