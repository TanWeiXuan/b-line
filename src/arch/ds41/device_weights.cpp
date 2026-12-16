// Xenithium · ds41 runtime: weights -> device buffers. See device_weights.hpp. Host code; nothing here opens a device.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include "device_weights.hpp"
#include "engram_flow.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "xenithium/arch/deepseek41/names.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xf4_v8.hpp"
#include "gemv_fast.hpp"
#include "tp4_dense.hpp"  // c542: trunk_gemm_fp8_supported follows XEN_DS41_GEMV
#include "attn_core.hpp"  // ds-15: the reference's e4m3 rounding and scale (q_e4m3 / round_scale) for the on-the-fly fp8 recovery
#include <cmath>
#include <cstdlib>
#include <unordered_map>

namespace xenithium::arch::ds41 {

namespace d = xenithium::arch::deepseek41;
namespace m = xenithium::model;
namespace A = xenithium::ds41::attn;
using m::DType;

namespace {
[[noreturn]] void fail(const std::string &w) { throw std::runtime_error("ds41 upload: " + w); }
constexpr int64_t up256(int64_t v) { return (v + 255) / 256 * 256; }
std::string shape_of(const model::TensorInfo &t) {
  std::string s = "[";
  for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? "][" : "") + std::to_string(t.shape[i]);
  return s + "]";
}

Buffer put(DeviceAllocator &a, const void *host, size_t bytes) {
  Buffer b(&a, a.alloc(bytes ? bytes : 1, 256), bytes);
  a.copy_in(b.data(), host, bytes);
  return b;
}

// ds-15: a bf16 [n][k] tensor that IS the exact product e4m3 x 2^k of a checkpoint Linear -> e4m3 codes [n][k] + e8m0 scales
// [ceil(n / block)][ceil(k / block)], one scale per block x block, the scale DeepSeek's own act_quant picks (2^ceil(log2(amax / 448))
// over the block). Returns how many elements do NOT come back bit for bit: 0 means the fp8 trunk holds the same numbers as the
// bf16 one, which is what makes the dequantize-inside-the-GEMM path equal to the bf16 path.
int64_t quantize_bf16_to_fp8(const uint16_t *src, int64_t n, int64_t k, int block, std::vector<uint8_t> &codes, std::vector<uint8_t> &scales) {
  const int64_t sr = (n + block - 1) / block, sc = (k + block - 1) / block;
  codes.assign(static_cast<size_t>(n) * static_cast<size_t>(k), 0);
  scales.assign(static_cast<size_t>(sr) * static_cast<size_t>(sc), 0);
  std::unordered_map<uint32_t, uint8_t> grid;  // bits of an e4m3 value -> its code (the loader's e4m3_to_f32 is the decoder)
  for (int i = 0; i < 256; ++i) {
    const float v = e4m3_to_f32(static_cast<uint8_t>(i));
    uint32_t b;
    std::memcpy(&b, &v, 4);
    grid.emplace(b, static_cast<uint8_t>(i));
  }
  // c542: the block rows are independent: split them over threads (single-threaded this took ~228 s of a 4-card load)
  const int64_t nrb = sr;
  const int nth = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(12, nrb)));
  std::vector<int64_t> bad_t(static_cast<size_t>(nth), 0);
  std::atomic<int> bad_scale{0};
  auto work = [&](int t) {
  int64_t &bad = bad_t[static_cast<size_t>(t)];
  for (int64_t rb = t; rb < nrb; rb += nth) {
    const int64_t r0 = rb * block;
    for (int64_t c0 = 0; c0 < k; c0 += block) {
      const int64_t r1 = std::min(n, r0 + block), c1 = std::min(k, c0 + block);
      float amax = 0.f;
      for (int64_t r = r0; r < r1; ++r)
        for (int64_t c = c0; c < c1; ++c) amax = std::fmax(amax, std::fabs(bf16_to_f32(src[r * k + c])));
      const float S = A::round_scale(std::fmax(amax, 1e-4f), 1.0f / 448.0f);
      uint32_t su;
      std::memcpy(&su, &S, 4);
      const int e = static_cast<int>((su >> 23) & 0xff) - 127;
      if (e < -126 || e > 127) {  // c542: inside a worker thread: report after the join, never throw here
        bad_scale.store(e, std::memory_order_relaxed);
        continue;
      }
      uint8_t *srow = scales.data() + static_cast<size_t>(r0 / block) * static_cast<size_t>(sc) + static_cast<size_t>(c0 / block);
      *srow = static_cast<uint8_t>(e + 127);
      for (int64_t r = r0; r < r1; ++r)
        for (int64_t c = c0; c < c1; ++c) {
          const uint16_t sb = src[r * k + c];
          float t = bf16_to_f32(sb) / S;
          t = t > 448.f ? 448.f : (t < -448.f ? -448.f : t);
          const float q = A::q_e4m3(t);
          uint32_t qb;
          std::memcpy(&qb, &q, 4);
          const auto it = grid.find(qb);
          if (it == grid.end()) {
            ++bad;
            continue;
          }
          // q_e4m3 returns +0 for any zero, so a negative zero weight would come back as +0: keep the sign (the value is the
          // same, but the bf16 oracle comparison is bit for bit and -0 has its own bits)
          uint8_t code = it->second;
          if (code == 0 && std::signbit(t)) code = 0x80;
          codes[static_cast<size_t>(r) * static_cast<size_t>(k) + static_cast<size_t>(c)] = code;
          if (A::f2bf(e4m3_to_f32(code) * S) != sb) ++bad;  // the round trip must be exact, element by element
        }
    }
  }
  };
  std::vector<std::thread> th;
  for (int t = 1; t < nth; ++t) th.emplace_back(work, t);
  work(0);
  for (auto &x : th) x.join();
  if (bad_scale.load() != 0) fail("fp8 trunk: a block scale of 2^" + std::to_string(bad_scale.load()) + " has no e8m0 code");
  int64_t bad = 0;
  for (int64_t b : bad_t) bad += b;
  return bad;
}
}  // namespace

const char *expert_fmt_name(ExpertFmt f) { return f == ExpertFmt::xf4 ? "xf4" : "int4"; }
bool parse_expert_fmt(const std::string &s, ExpertFmt &out) {
  if (s == "int4") out = ExpertFmt::int4;
  else if (s == "xf4") out = ExpertFmt::xf4;
  else return false;
  return true;
}

// ---- ds-15: the dense trunk in the checkpoint's own fp8 ----------------------------------------------------------------------
const char *trunk_fmt_name(TrunkFmt f) { return f == TrunkFmt::fp8 ? "fp8" : "bf16"; }
bool parse_trunk_fmt(const std::string &s, TrunkFmt &out) {
  if (s == "bf16") out = TrunkFmt::bf16;
  else if (s == "fp8") out = TrunkFmt::fp8;
  else return false;
  return true;
}

// ds-15 sub-5: THE one place DS41_TRUNK is read. Unset -> bf16: the switch is OFF by default and the old bf16 trunk is the only
// path that runs unless the environment says otherwise. An exact "bf16" / "fp8" (parse_trunk_fmt) selects that format; anything
// else, an empty string included, throws here -- a typo must never silently run the wrong trunk format.
TrunkFmt trunk_fmt_from_env() {
  const char *e = std::getenv("DS41_TRUNK");
  if (e == nullptr) return TrunkFmt::bf16;
  TrunkFmt f;
  if (!parse_trunk_fmt(e, f)) fail("DS41_TRUNK must be \"bf16\" or \"fp8\", got \"" + std::string(e) + "\"");
  return f;
}

bool trunk_gemm_fp8_supported(const std::string &name) {
  // the plain [n][k] GEMM call sites of forward.cpp that sub-5 dispatches to gemm_fp8 (attn wq_a / wq_b / wkv / wo_b, the
  // indexer's wq_b), plus (c542, XEN_DS41_GEMV on) grouped attn.wo_a and ffn.shared_experts.w1/w2/w3. Anything else DeepSeek releases as
  // fp8 in the trunk would run through a bf16-only kernel and is refused by forward.cpp.
  if (name == "attn.wq_a" || name == "attn.wq_b" || name == "attn.wkv" || name == "attn.wo_b" || name == "attn.indexer.wq_b") return true;
  // c542: the grouped wo_a and the shared expert have fp8 GEMV kernels (src/kernels/ds41/gemv.cpp, bit identical to the bf16 ones), but
  // only the sub-group path exists: with XEN_DS41_GEMV=0 they stay unwired (refused).
  if (name == "attn.wo_a" || name == "ffn.shared_experts.w1" || name == "ffn.shared_experts.w2" || name == "ffn.shared_experts.w3")
    return xenithium::ds41::gemv_fast::enabled();
  return false;
}

std::vector<std::string> trunk_fp8_unwired_linears(const LayerWeights &w) {
  std::vector<std::string> v;
  for (const Fp8Mat &x : w.trunk_fp8)
    if (!trunk_gemm_fp8_supported(x.name)) v.push_back(x.name);
  return v;
}

const Fp8Mat *LayerWeights::fp8_mat(const std::string &name) const {
  for (const Fp8Mat &x : trunk_fp8)
    if (x.name == name) return &x;
  return nullptr;
}

std::vector<std::string> trunk_fp8_linears(const d::Config &c, int layer) {
  const auto roles = d::role_table(c);
  const std::string pre = d::layer_prefix(c, layer);
  std::vector<std::string> v;
  for (const d::TensorSpec &t : d::layer_tensors(c, roles, layer)) {
    if (t.dtype != model::DType::f8_e4m3) continue;
    const std::string suf = ".weight";
    if (t.name.size() <= pre.size() + suf.size() || t.name.compare(t.name.size() - suf.size(), suf.size(), suf) != 0)
      fail(t.name + ": an fp8 trunk tensor must be named <linear>.weight");
    v.push_back(t.name.substr(pre.size(), t.name.size() - pre.size() - suf.size()));
  }
  return v;
}

void fp8_to_bf16_bits(const uint8_t *w, const uint8_t *s, int64_t n, int64_t k, int block, uint16_t *out) {
  if (block < 1 || n < 1 || k < 1) fail("fp8 trunk: n, k and the scale block must all be positive");
  std::vector<float> f(static_cast<size_t>(n) * static_cast<size_t>(k));
  dequant_fp8_block(w, s, n, k, block, f.data());  // the loader's reference: the same numbers the GEMM dequantizes in the kernel
  for (int64_t i = 0; i < n * k; ++i) out[i] = A::f2bf(f[i]);  // e4m3 x 2^k is exactly a bf16, so this rounding loses nothing
}

ExpertSlot ExpertSlot::make(int hidden, int inter, ExpertFmt fmt) {
  ExpertSlot s;
  if (fmt == ExpertFmt::xf4) {  // codes: k * n / 2 bytes in tiles (same size as int4); e8m0: one byte per 32 k per column
    const int64_t gu_c = static_cast<int64_t>(hidden) * inter, gu_e = static_cast<int64_t>(hidden / 32) * 2 * inter;
    const int64_t dn_c = static_cast<int64_t>(inter) * hidden / 2, dn_e = static_cast<int64_t>(inter / 32) * hidden;
    s.gu_codes = 0;
    s.gu_s8 = up256(gu_c);
    s.dn_codes = s.gu_s8 + up256(gu_e);
    s.dn_s8 = s.dn_codes + up256(dn_c);
    s.bytes = s.dn_s8 + up256(dn_e);
    return s;
  }
  const int64_t gu_c = static_cast<int64_t>(hidden) * inter;       // k = hidden, n = 2 * inter: k * n / 2
  const int64_t gu_s = static_cast<int64_t>(hidden / 128) * 2 * inter * 2;
  const int64_t dn_c = static_cast<int64_t>(inter) * hidden / 2;   // k = inter, n = hidden
  const int64_t dn_s = static_cast<int64_t>(inter / 128) * hidden * 2;
  s.gu_codes = 0;
  s.gu_scales = up256(gu_c);
  s.dn_codes = s.gu_scales + up256(gu_s);
  s.dn_scales = s.dn_codes + up256(dn_c);
  s.bytes = s.dn_scales + up256(dn_s);
  return s;
}

int64_t ExpertSet::bytes() const {
  int64_t b = static_cast<int64_t>(table_buf.bytes());
  for (const Buffer &x : blobs) b += static_cast<int64_t>(x.bytes());
  return b;
}

void repack_expert(const W4View &gate, const W4View &up, const W4View &down, int hidden, int inter, const ExpertSlot &slot, uint8_t *out) {
  // loader: n = output columns, k = reduction; gate / up: n = inter, k = hidden; down: n = hidden, k = inter
  if (gate.n != inter || gate.k != hidden || up.n != inter || up.k != hidden || down.n != hidden || down.k != inter) fail("expert matrix shapes do not match the config");
  kernels::pack_w4_gptq_cat(gate.qweight, up.qweight, inter, 2 * inter, hidden, out + slot.gu_codes);
  uint16_t *gs = reinterpret_cast<uint16_t *>(out + slot.gu_scales);
  const int groups = hidden / 128;
  for (int g = 0; g < groups; ++g) {
    std::memcpy(gs + static_cast<int64_t>(g) * 2 * inter, gate.scales + static_cast<int64_t>(g) * inter, static_cast<size_t>(inter) * 2);
    std::memcpy(gs + static_cast<int64_t>(g) * 2 * inter + inter, up.scales + static_cast<int64_t>(g) * inter, static_cast<size_t>(inter) * 2);
  }
  kernels::pack_w4_gptq(down.qweight, hidden, inter, out + slot.dn_codes);
  std::memcpy(out + slot.dn_scales, down.scales, static_cast<size_t>(inter / 128) * hidden * 2);
}

void repack_expert_xf4(const Xf4View &gate, const Xf4View &up, const Xf4View &down, int hidden, int inter, const ExpertSlot &slot, uint8_t *out, int v8) {
  if (gate.n != inter || gate.k != hidden || up.n != inter || up.k != hidden || down.n != hidden || down.k != inter) fail("xf4 expert matrix shapes do not match the config");
  if (hidden % 128 || inter % 128 || (2 * inter) % 16 || hidden % 16) fail("xf4 expert shape is not tileable");
  // row-major fp4 [n][k/2] (low nibble = even k) + e8m0 [n][k/32]  ->  tiles [k/128][n_total/16][1024] (byte (kg/2) * 16 + lane) + s8 [k/32][n_total]
  // XEN_DS41_XF4_V8 (xf4_v8.hpp): the e8m0 scales are written re-laid [k/128][n_total][4] (same bytes, permuted) instead of [k/32][n_total]
  const bool relayout = xenithium::ds41::xf4_v8::resolve(v8);
  auto pack = [&](const Xf4View &v, int col0, int n_total, uint8_t *codes, uint8_t *s8) {
    const int ntile = n_total / 16;
    const int64_t k = v.k;
    for (int64_t c = 0; c < v.n; ++c) {
      const int64_t col = col0 + c, tile = col / 16, lane = col % 16;
      const uint8_t *wr = v.w + c * (k / 2);
      for (int64_t kx = 0; kx < k; kx += 2) {
        const int64_t g = kx / 128, kg = kx % 128;
        codes[(g * ntile + tile) * 1024 + (kg / 2) * 16 + lane] = wr[kx / 2];  // the source packing is already the tile packing
      }
      const uint8_t *sr = v.s + c * (k / 32);
      if (relayout) {
        for (int64_t b = 0; b < k / 32; ++b) s8[((b / 4) * n_total + col) * 4 + b % 4] = sr[b];
      } else {
        for (int64_t b = 0; b < k / 32; ++b) s8[b * n_total + col] = sr[b];
      }
    }
  };
  pack(gate, 0, 2 * inter, out + slot.gu_codes, out + slot.gu_s8);
  pack(up, inter, 2 * inter, out + slot.gu_codes, out + slot.gu_s8);
  pack(down, 0, hidden, out + slot.dn_codes, out + slot.dn_s8);
}

// ---- layers -----------------------------------------------------------------------------------------------------------------------------
LayerWeights DeviceWeights::upload_layer(int layer) {
  const d::Config &c = s_.config();
  HostAllocator host;
  LoadOptions lo;
  lo.verify_sha = o_.verify_sha;
  Loader L(s_, host, lo);
  const TrunkLayer tl = L.load_trunk(layer);
  const auto roles = d::role_table(c);
  const d::LayerRole &role = roles.at(static_cast<size_t>(layer));
  const std::string pre = d::layer_prefix(c, layer);
  LayerWeights w;
  w.layer = layer;
  w.role = role;
  // ds-15: the trunk format of this layer. bf16 (the default) runs exactly the code below it; fp8 adds the e4m3 / e8m0 buffers.
  const bool fp8_trunk = o_.trunk == TrunkFmt::fp8;
  std::vector<Fp8Mat> fp8mats;

  auto raw = [&](const std::string &rel, DType want) -> const uint8_t * {
    const LoadedTensor &t = tl.at(pre + rel);
    if (t.dtype != want) fail(pre + rel + ": dtype " + std::string(m::dtype_name(t.dtype)) + ", expected " + std::string(m::dtype_name(want)));
    return static_cast<const uint8_t *>(t.buf.data());
  };
  auto keep = [&](Buffer &&b) -> const void * {
    w.bytes += static_cast<int64_t>(b.bytes());
    w.bufs.push_back(std::move(b));
    return w.bufs.back().data();
  };
  auto bf16_ptr = [&](const std::string &rel) -> const uint16_t * {
    if (fp8_trunk) {  // ds-15: a Linear that is on the card as fp8 has no bf16 copy (the GEMM dequantizes the fp8 one)
      const std::string lin = rel.substr(0, rel.size() - 7);  // "attn.wq_a.weight" -> "attn.wq_a"
      for (const Fp8Mat &x : fp8mats)
        if (x.name == lin) return nullptr;
    }
    const LoadedTensor &t = tl.at(pre + rel);
    return static_cast<const uint16_t *>(keep(put(dst_, raw(rel, DType::bf16), static_cast<size_t>(t.numel()) * 2)));
  };
  auto f32_ptr = [&](const std::string &rel) -> const float * {
    const LoadedTensor &t = tl.at(pre + rel);
    return static_cast<const float *>(keep(put(dst_, raw(rel, DType::f32), static_cast<size_t>(t.numel()) * 4)));
  };
  auto norm_ptr = [&](const std::string &rel) -> const float * {  // bf16 norm weight -> f32 on the card
    const LoadedTensor &t = tl.at(pre + rel);
    const uint16_t *src = reinterpret_cast<const uint16_t *>(raw(rel, DType::bf16));
    std::vector<float> f(static_cast<size_t>(t.numel()));
    for (size_t i = 0; i < f.size(); ++i) f[i] = bf16_to_f32(src[i]);
    return static_cast<const float *>(keep(put(dst_, f.data(), f.size() * 4)));
  };
  auto scale3 = [&](const std::string &rel, float out[3]) {
    const LoadedTensor &t = tl.at(pre + rel);
    if (t.numel() != 3) fail(pre + rel + ": expected 3 values");
    std::memcpy(out, raw(rel, DType::f32), 12);
  };

  // ---- ds-15: the fp8 trunk ----------------------------------------------------------------------------------------------------
  // The Linears the checkpoint releases as block-scaled fp8 stay fp8 on the card. Two file sets reach here:
  //   * the converter's fp8 trunk set (F8_E4M3 codes + F8_E8M0 scales in their own file, never inside trunk-LNN.safetensors,
  //     which Loader::load_trunk only takes as BF16 / F32): uploaded as they are;
  //   * a store that only has the bf16 of their exact product: the codes are recovered on the fly and the round trip is checked
  //     element by element, so a trunk that would not be exact is refused instead of silently changing the model's numbers.
  if (fp8_trunk) {
    const int block = o_.trunk_fp8_block;
    if (block < 1) fail("trunk_fp8_block must be at least 1");
    for (const std::string &lin : trunk_fp8_linears(c, layer)) {
      Fp8Mat x;
      x.name = lin;
      x.block = block;
      const model::TensorInfo *tiw = s_.find(pre + lin + ".weight");
      const model::TensorInfo *tis = s_.find(pre + lin + ".scale");
      if (!tiw) fail(pre + lin + ": the fp8 trunk needs " + pre + lin + ".weight in the store");
      if (tiw->shape.size() != 2) fail(tiw->name + ": must be [n][k], found " + shape_of(*tiw));
      const int64_t n = tiw->shape[0], k = tiw->shape[1];
      const int64_t sr = (n + block - 1) / block, sc = (k + block - 1) / block;
      if (tis && (tis->shape.size() != 2 || tis->shape[0] != sr || tis->shape[1] != sc))
        fail(tis->name + ": " + shape_of(*tis) + " is not [" + std::to_string(sr) + "][" + std::to_string(sc) +
             "] = ceil(n / " + std::to_string(block) + ") x ceil(k / " + std::to_string(block) + ") for n x k " +
             std::to_string(n) + " x " + std::to_string(k) + " (set UploadOptions::trunk_fp8_block to the file's block)");
      x.n = n;
      x.rows = n;
      x.k = k;
      if (tiw->dtype == DType::f8_e4m3 && tis && tis->dtype == DType::f8_e8m0) {
        const LoadedTensor wt = L.load(tiw->name), st = L.load(tis->name);
        const int64_t wb = static_cast<int64_t>(wt.numel()), sb = static_cast<int64_t>(st.numel());  // e4m3 / e8m0: one byte each
        x.w = static_cast<const uint8_t *>(keep(put(dst_, wt.buf.data(), static_cast<size_t>(wt.numel()))));
        x.s = static_cast<const uint8_t *>(keep(put(dst_, st.buf.data(), static_cast<size_t>(st.numel()))));
        x.bytes = wb + sb;
      } else if (tiw->dtype == DType::bf16 && !tis) {
        const LoadedTensor bt = L.load(tiw->name);
        std::vector<uint8_t> codes, scales;
        const int64_t bad = quantize_bf16_to_fp8(static_cast<const uint16_t *>(bt.buf.data()), n, k, block, codes, scales);
        if (bad && !o_.fp8_allow_lossy)
          fail(pre + lin + ": recovering the fp8 codes from the bf16 trunk tensor is not exact for " + std::to_string(bad) +
               " of " + std::to_string(n * k) + " elements at block " + std::to_string(block) +
               " (the fp8 trunk is only allowed when the GEMM sees the same numbers as the bf16 one: use a block that is exact," +
               " or the converter's own fp8 file set)");
        x.w = static_cast<const uint8_t *>(keep(put(dst_, codes.data(), codes.size())));
        x.s = static_cast<const uint8_t *>(keep(put(dst_, scales.data(), scales.size())));
        x.bytes = static_cast<int64_t>(codes.size()) + static_cast<int64_t>(scales.size());
      } else {
        fail(tiw->name + ": dtype " + std::string(m::dtype_name(tiw->dtype)) + ", expected F8_E4M3 (the fp8 trunk file set) or" +
             " BF16 without a sibling .scale (recovered on the fly)");
      }
      fp8mats.push_back(x);
    }
  }

  w.attn_norm = norm_ptr("attn_norm.weight");
  w.ffn_norm = norm_ptr("ffn_norm.weight");
  w.hc_attn_fn = f32_ptr("hc_attn_fn");
  w.hc_attn_base = f32_ptr("hc_attn_base");
  w.hc_ffn_fn = f32_ptr("hc_ffn_fn");
  w.hc_ffn_base = f32_ptr("hc_ffn_base");
  scale3("hc_attn_scale", w.hc_attn_scale);
  scale3("hc_ffn_scale", w.hc_ffn_scale);
  AttnWeights &a = w.attn;
  a.wq_a = bf16_ptr("attn.wq_a.weight");
  a.q_norm = norm_ptr("attn.q_norm.weight");
  a.wq_b = bf16_ptr("attn.wq_b.weight");
  a.wkv = bf16_ptr("attn.wkv.weight");
  a.kv_norm = norm_ptr("attn.kv_norm.weight");
  a.wo_a = bf16_ptr("attn.wo_a.weight");
  a.wo_b = bf16_ptr("attn.wo_b.weight");
  a.attn_sink = f32_ptr("attn.attn_sink");
  if (role.kv_owner) {
    a.comp_wkv = bf16_ptr("attn.compressor.wkv.weight");
    if (role.has_gate) a.comp_wgate = bf16_ptr("attn.compressor.wgate.weight");
    a.comp_norm = norm_ptr("attn.compressor.norm.weight");
  }
  if (role.index_source) {
    a.idx_wq_b = bf16_ptr("attn.indexer.wq_b.weight");
    a.idx_weights_proj = bf16_ptr("attn.indexer.weights_proj.weight");
    if (role.index_keys) {
      a.idx_wk = bf16_ptr("attn.indexer.wk.weight");
      a.idx_k_norm = norm_ptr("attn.indexer.k_norm.weight");
    }
  }
  w.gate_w = bf16_ptr("ffn.gate.weight");
  w.gate_bias = f32_ptr("ffn.gate.bias");
  w.sh_w1 = bf16_ptr("ffn.shared_experts.w1.weight");
  w.sh_w3 = bf16_ptr("ffn.shared_experts.w3.weight");
  w.sh_w2 = bf16_ptr("ffn.shared_experts.w2.weight");
  if (role.engram && xenithium::ds41::engram::enabled()) {  // c360: engram-small.safetensors is a top-level file (not in the trunk shard of the layer)
    auto top = [&](const std::string &name, DType want, size_t es, int64_t numel) -> const void * {
      const LoadedTensor t = L.load_top(name);
      if (t.dtype != want) fail(name + ": dtype " + std::string(m::dtype_name(t.dtype)) + ", expected " + std::string(m::dtype_name(want)));
      if (t.numel() != numel) fail(name + ": " + std::to_string(t.numel()) + " elements, expected " + std::to_string(numel));
      return keep(put(dst_, t.buf.data(), static_cast<size_t>(t.numel()) * es));
    };
    const int64_t emb = static_cast<int64_t>(c.engram_max_ngram - 1) * c.engram_heads * c.engram_head_dim, kvn = static_cast<int64_t>(c.hc_mult + 1) * c.hidden;
    w.eng_wkv = static_cast<const uint16_t *>(top("layers." + std::to_string(layer) + ".engram.wkv.weight", DType::bf16, 2, kvn * emb));
    w.eng_q = static_cast<const float *>(top("layers." + std::to_string(layer) + ".engram.q_weight", DType::f32, 4, static_cast<int64_t>(c.hc_mult) * c.hidden));
    w.eng_k = static_cast<const float *>(top("layers." + std::to_string(layer) + ".engram.k_weight", DType::f32, 4, static_cast<int64_t>(c.hc_mult) * c.hidden));
  }
  w.fmt = o_.trunk;
  w.trunk_fp8 = std::move(fp8mats);
  uploaded_ += static_cast<uint64_t>(w.bytes);
  return w;
}

// ---- c693 TP4 sliced dense trunk ---------------------------------------------------------------------------------------------------------
LayerWeights DeviceWeights::upload_layer_tp4(int layer, int rank, int ranks) {
  if (ranks < 2 || rank < 0 || rank >= ranks) fail("upload_layer_tp4: bad rank / ranks");
  const d::Config &c = s_.config();
  HostAllocator host;
  LoadOptions lo;
  lo.verify_sha = o_.verify_sha;
  Loader L(s_, host, lo);
  const TrunkLayer tl = L.load_trunk(layer);
  const auto roles = d::role_table(c);
  const d::LayerRole &role = roles.at(static_cast<size_t>(layer));
  const std::string pre = d::layer_prefix(c, layer);
  LayerWeights w;
  w.layer = layer;
  w.role = role;
  const bool fp8_trunk = o_.trunk == TrunkFmt::fp8;
  std::vector<Fp8Mat> fp8mats;

  auto raw = [&](const std::string &rel, DType want) -> const uint8_t * {
    const LoadedTensor &t = tl.at(pre + rel);
    if (t.dtype != want) fail(pre + rel + ": dtype " + std::string(m::dtype_name(t.dtype)) + ", expected " + std::string(m::dtype_name(want)));
    return static_cast<const uint8_t *>(t.buf.data());
  };
  auto keep = [&](Buffer &&b) -> const void * {
    w.bytes += static_cast<int64_t>(b.bytes());
    w.bufs.push_back(std::move(b));
    return w.bufs.back().data();
  };
  auto is_fp8_name = [&](const std::string &rel) {
    if (!fp8_trunk) return false;
    const std::string lin = rel.substr(0, rel.size() - 7);
    for (const Fp8Mat &x : fp8mats)
      if (x.name == lin) return true;
    return false;
  };
  // row-sliced bf16 Linear / weight [n][k] -> [n / ranks][k], this rank's contiguous output rows
  auto bf16_rows = [&](const std::string &rel) -> const uint16_t * {
    if (is_fp8_name(rel)) return nullptr;
    const LoadedTensor &t = tl.at(pre + rel);
    if (t.dtype != DType::bf16 || t.shape.size() != 2) fail(pre + rel + ": expected a 2-D bf16 tensor");
    const int64_t n = t.shape[0], k = t.shape[1];
    if (n % ranks) fail(pre + rel + ": " + std::to_string(n) + " rows are not divisible by " + std::to_string(ranks) + " TP ranks");
    const int64_t nrs = n / ranks, r0 = static_cast<int64_t>(rank) * nrs;
    const uint8_t *src = raw(rel, DType::bf16) + static_cast<size_t>(r0) * static_cast<size_t>(k) * 2;
    return static_cast<const uint16_t *>(keep(put(dst_, src, static_cast<size_t>(nrs) * static_cast<size_t>(k) * 2)));
  };
  // c726 (Qwen layout): K-sliced bf16 Linear [n][k] -> [n][k / ranks], this rank's contiguous input columns (row-parallel projection)
  auto bf16_cols = [&](const std::string &rel) -> const uint16_t * {
    if (is_fp8_name(rel)) return nullptr;
    const LoadedTensor &t = tl.at(pre + rel);
    if (t.dtype != DType::bf16 || t.shape.size() != 2) fail(pre + rel + ": expected a 2-D bf16 tensor");
    const int64_t n = t.shape[0], k = t.shape[1];
    if (k % ranks) fail(pre + rel + ": " + std::to_string(k) + " columns are not divisible by " + std::to_string(ranks) + " TP ranks");
    const int64_t ks = k / ranks;
    const uint16_t *src = reinterpret_cast<const uint16_t *>(raw(rel, DType::bf16));
    std::vector<uint16_t> cut(static_cast<size_t>(n * ks));
    tp4::col_slice<uint16_t>(src, n, k, rank, ranks, cut.data());
    return static_cast<const uint16_t *>(keep(put(dst_, cut.data(), cut.size() * 2)));
  };
  const int qwb = (layer < c.layers) ? tp4::qwen_bits() : 0;  // c777: the drafter blocks (mtp_block_tp4) keep the exact layout
  const bool qwen_lay = (qwb & 32) != 0;  // wo_b K slice
  auto bf16_full = [&](const std::string &rel) -> const uint16_t * {
    if (is_fp8_name(rel)) return nullptr;
    const LoadedTensor &t = tl.at(pre + rel);
    return static_cast<const uint16_t *>(keep(put(dst_, raw(rel, DType::bf16), static_cast<size_t>(t.numel()) * 2)));
  };
  auto f32_full = [&](const std::string &rel) -> const float * {
    const LoadedTensor &t = tl.at(pre + rel);
    return static_cast<const float *>(keep(put(dst_, raw(rel, DType::f32), static_cast<size_t>(t.numel()) * 4)));
  };
  auto f32_rows = [&](const std::string &rel) -> const float * {  // [n][k] rows sliced (hc_*_fn)
    const LoadedTensor &t = tl.at(pre + rel);
    if (t.shape.size() != 2 || t.shape[0] % ranks) fail(pre + rel + ": expected [n][k] with n divisible by the TP ranks");
    const int64_t n = t.shape[0], k = t.shape[1];
    const int64_t nrs = n / ranks, r0 = static_cast<int64_t>(rank) * nrs;
    const uint8_t *src = raw(rel, DType::f32) + static_cast<size_t>(r0) * static_cast<size_t>(k) * 4;
    return static_cast<const float *>(keep(put(dst_, src, static_cast<size_t>(nrs) * static_cast<size_t>(k) * 4)));
  };
  auto f32_head_slice = [&](const std::string &rel) -> const float * {  // attn_sink [heads] -> heads / ranks floats
    const LoadedTensor &t = tl.at(pre + rel);
    if (t.numel() % ranks) fail(pre + rel + ": " + std::to_string(t.numel()) + " elements are not divisible by the TP ranks");
    const int64_t cnt = t.numel() / ranks;
    const uint8_t *src = raw(rel, DType::f32) + static_cast<size_t>(rank) * static_cast<size_t>(cnt) * 4;
    return static_cast<const float *>(keep(put(dst_, src, static_cast<size_t>(cnt) * 4)));
  };
  auto norm_ptr = [&](const std::string &rel) -> const float * {  // full replicated f32 norm (the norms are never sliced)
    const LoadedTensor &t = tl.at(pre + rel);
    const uint16_t *src = reinterpret_cast<const uint16_t *>(raw(rel, DType::bf16));
    std::vector<float> f(static_cast<size_t>(t.numel()));
    for (size_t i = 0; i < f.size(); ++i) f[i] = bf16_to_f32(src[i]);
    return static_cast<const float *>(keep(put(dst_, f.data(), f.size() * 4)));
  };
  auto scale3 = [&](const std::string &rel, float out[3]) {
    const LoadedTensor &t = tl.at(pre + rel);
    if (t.numel() != 3) fail(pre + rel + ": expected 3 values");
    std::memcpy(out, raw(rel, DType::f32), 12);
  };

  // fp8 trunk Linears: load as upload_layer does, then keep this rank's rows and its (re-based) 32-row scale blocks
  if (fp8_trunk) {
    const int block = o_.trunk_fp8_block;
    if (block < 1) fail("trunk_fp8_block must be at least 1");
    for (const std::string &lin : trunk_fp8_linears(c, layer)) {
      Fp8Mat x;
      x.name = lin;
      x.block = block;
      const model::TensorInfo *tiw = s_.find(pre + lin + ".weight");
      const model::TensorInfo *tis = s_.find(pre + lin + ".scale");
      if (!tiw) fail(pre + lin + ": the fp8 trunk needs " + pre + lin + ".weight in the store");
      if (tiw->shape.size() != 2) fail(tiw->name + ": must be [n][k], found " + shape_of(*tiw));
      const int64_t n = tiw->shape[0], k = tiw->shape[1];
      const int64_t sr = (n + block - 1) / block, sc = (k + block - 1) / block;
      if (tis && (tis->shape.size() != 2 || tis->shape[0] != sr || tis->shape[1] != sc))
        fail(tis->name + ": " + shape_of(*tis) + " is not [" + std::to_string(sr) + "][" + std::to_string(sc) + "] for n x k " +
             std::to_string(n) + " x " + std::to_string(k));
      x.n = n;
      if (n % ranks) fail(pre + lin + ": " + std::to_string(n) + " rows are not divisible by " + std::to_string(ranks) + " TP ranks");
      x.rows = n / ranks;  // c750: the card holds a row slice
      x.k = k;
      std::vector<uint8_t> full_w, full_s;
      if (tiw->dtype == DType::f8_e4m3 && tis && tis->dtype == DType::f8_e8m0) {
        const LoadedTensor wt = L.load(tiw->name), st = L.load(tis->name);
        full_w.assign(reinterpret_cast<const uint8_t *>(wt.buf.data()), reinterpret_cast<const uint8_t *>(wt.buf.data()) + wt.numel());
        full_s.assign(reinterpret_cast<const uint8_t *>(st.buf.data()), reinterpret_cast<const uint8_t *>(st.buf.data()) + st.numel());
      } else if (tiw->dtype == DType::bf16 && !tis) {
        const LoadedTensor bt = L.load(tiw->name);
        const int64_t bad = quantize_bf16_to_fp8(static_cast<const uint16_t *>(bt.buf.data()), n, k, block, full_w, full_s);
        if (bad && !o_.fp8_allow_lossy)
          fail(pre + lin + ": recovering the fp8 codes from the bf16 trunk tensor is not exact for " + std::to_string(bad) + " elements");
      } else {
        fail(tiw->name + ": dtype " + std::string(m::dtype_name(tiw->dtype)) + ", expected F8_E4M3 or BF16 without .scale");
      }
      if (qwen_lay && lin == "attn.wo_b") {  // c726: column (K) slice: codes [n][k / ranks], scales [sr][sc / ranks]
        if (k % (static_cast<int64_t>(block) * ranks)) fail(pre + lin + ": K " + std::to_string(k) + " is not a multiple of block x ranks");
        const int64_t ks = k / ranks, sks = ks / block;
        std::vector<uint8_t> cw(static_cast<size_t>(n * ks)), cs(static_cast<size_t>(sr * sks));
        tp4::col_slice<uint8_t>(full_w.data(), n, k, rank, ranks, cw.data());
        tp4::col_slice<uint8_t>(full_s.data(), sr, sc, rank, ranks, cs.data());
        x.w = static_cast<const uint8_t *>(keep(put(dst_, cw.data(), cw.size())));
        x.s = static_cast<const uint8_t *>(keep(put(dst_, cs.data(), cs.size())));
        x.k = ks;
        x.rows = n;  // c777: the K slice holds ALL n output rows
        x.bytes = static_cast<int64_t>(cw.size() + cs.size());
        fp8mats.push_back(x);
        continue;
      }
      const tp4::Fp8RowSlice sl = tp4::fp8_row_slice(n, k, block, rank, ranks);
      if (sl.row0 != rank * (n / ranks) || sl.rows != n / ranks) fail(pre + lin + ": TP slice mismatch");
      const uint8_t *wsrc = full_w.data() + sl.w_off;
      const uint8_t *ssrc = full_s.data() + sl.s_off;
      x.w = static_cast<const uint8_t *>(keep(put(dst_, wsrc, static_cast<size_t>(sl.rows * sl.k))));
      x.s = static_cast<const uint8_t *>(keep(put(dst_, ssrc, static_cast<size_t>(sl.scale_rows * sl.scale_cols))));
      x.bytes = sl.rows * sl.k + sl.scale_rows * sl.scale_cols;
      fp8mats.push_back(x);
    }
  }

  w.attn_norm = norm_ptr("attn_norm.weight");
  w.ffn_norm = norm_ptr("ffn_norm.weight");
  // c777: HC_NORM (hc_norm_fused) already needs the FULL fn on every card; with the Qwen layout bit 1 the sliced-path pointers alias those same uploads (no second 2 MB copy per mixer and layer: the c777 window 1 spilled one layer of experts to the host without this)
  const bool hc_norm_w = [] { const char *e = std::getenv("XEN_DS41_HC_NORM"); return e && *e && std::strcmp(e, "0") != 0; }();  // the same predicate as kernels hc_norm_enabled()  // c738: +2 MB per layer
  if (hc_norm_w) {
    w.hc_attn_fn_full = f32_full("hc_attn_fn");
    w.hc_ffn_fn_full = f32_full("hc_ffn_fn");
  }
  w.hc_attn_fn = (qwb & 1) ? (hc_norm_w ? w.hc_attn_fn_full : f32_full("hc_attn_fn")) : f32_rows("hc_attn_fn");  // c726: full mixes on every card (no gather)
  w.hc_attn_base = f32_full("hc_attn_base");
  w.hc_ffn_fn = (qwb & 1) ? (hc_norm_w ? w.hc_ffn_fn_full : f32_full("hc_ffn_fn")) : f32_rows("hc_ffn_fn");  // c726
  w.hc_ffn_base = f32_full("hc_ffn_base");
  scale3("hc_attn_scale", w.hc_attn_scale);
  scale3("hc_ffn_scale", w.hc_ffn_scale);
  AttnWeights &a = w.attn;
  a.wq_a = bf16_rows("attn.wq_a.weight");
  a.q_norm = norm_ptr("attn.q_norm.weight");
  a.wq_b = bf16_rows("attn.wq_b.weight");
  a.wkv = bf16_rows("attn.wkv.weight");
  a.kv_norm = norm_ptr("attn.kv_norm.weight");
  a.wo_a = bf16_rows("attn.wo_a.weight");
  a.wo_b = qwen_lay ? bf16_cols("attn.wo_b.weight") : bf16_rows("attn.wo_b.weight");
  a.attn_sink = f32_head_slice("attn.attn_sink");
  if (role.kv_owner) {
    a.comp_wkv = bf16_rows("attn.compressor.wkv.weight");
    if (role.has_gate) a.comp_wgate = bf16_rows("attn.compressor.wgate.weight");
    a.comp_norm = norm_ptr("attn.compressor.norm.weight");
  }
  if (role.index_source) {
    a.idx_wq_b = bf16_rows("attn.indexer.wq_b.weight");
    a.idx_weights_proj = bf16_full("attn.indexer.weights_proj.weight");
    if (role.index_keys) {
      a.idx_wk = bf16_full("attn.indexer.wk.weight");
      a.idx_k_norm = norm_ptr("attn.indexer.k_norm.weight");
    }
  }
  w.gate_w = (qwb & 2) ? bf16_full("ffn.gate.weight") : bf16_rows("ffn.gate.weight");  // c726: full router on every card
  w.gate_bias = f32_full("ffn.gate.bias");
  w.sh_w1 = bf16_rows("ffn.shared_experts.w1.weight");
  w.sh_w3 = bf16_rows("ffn.shared_experts.w3.weight");
  w.sh_w2 = bf16_rows("ffn.shared_experts.w2.weight");
  if (role.engram && xenithium::ds41::engram::enabled()) {
    auto top = [&](const std::string &name, DType want, size_t es, int64_t numel) -> const void * {
      const LoadedTensor t = L.load_top(name);
      if (t.dtype != want) fail(name + ": dtype " + std::string(m::dtype_name(t.dtype)) + ", expected " + std::string(m::dtype_name(want)));
      if (t.numel() != numel) fail(name + ": " + std::to_string(t.numel()) + " elements, expected " + std::to_string(numel));
      return keep(put(dst_, t.buf.data(), static_cast<size_t>(t.numel()) * es));
    };
    const int64_t emb = static_cast<int64_t>(c.engram_max_ngram - 1) * c.engram_heads * c.engram_head_dim, kvn = static_cast<int64_t>(c.hc_mult + 1) * c.hidden;
    {  // c743: wkv bf16 [kvn][emb] row-sliced over the ranks (kvn = 25600 rows, 315 MB a layer replicated before): this card's contiguous output rows; the forward gathers them
      const std::string wn = "layers." + std::to_string(layer) + ".engram.wkv.weight";
      const LoadedTensor t = L.load_top(wn);
      if (t.dtype != DType::bf16) fail(wn + ": dtype " + std::string(m::dtype_name(t.dtype)) + ", expected bf16");
      if (t.numel() != kvn * emb) fail(wn + ": " + std::to_string(t.numel()) + " elements, expected " + std::to_string(kvn * emb));
      if (kvn % ranks) fail(wn + ": " + std::to_string(kvn) + " rows are not divisible by " + std::to_string(ranks) + " TP ranks");
      const char *lean = std::getenv("XEN_DS41_TP4_LEAN");  // default: the replicated copy of before c743; "1" = sliced over the ranks (A/B)
      const int sr = (lean && lean[0] == '1') ? ranks : 1;
      const int64_t nrs = kvn / sr, r0 = static_cast<int64_t>(sr == 1 ? 0 : rank) * nrs;
      w.eng_wkv = static_cast<const uint16_t *>(keep(put(dst_, static_cast<const uint8_t *>(t.buf.data()) + static_cast<size_t>(r0) * static_cast<size_t>(emb) * 2, static_cast<size_t>(nrs) * static_cast<size_t>(emb) * 2)));
      w.eng_wkv_ranks = sr;
    }
    w.eng_q = static_cast<const float *>(top("layers." + std::to_string(layer) + ".engram.q_weight", DType::f32, 4, static_cast<int64_t>(c.hc_mult) * c.hidden));
    w.eng_k = static_cast<const float *>(top("layers." + std::to_string(layer) + ".engram.k_weight", DType::f32, 4, static_cast<int64_t>(c.hc_mult) * c.hidden));
  }
  w.fmt = o_.trunk;
  w.trunk_fp8 = std::move(fp8mats);
  uploaded_ += static_cast<uint64_t>(w.bytes);
  return w;
}

// ---- experts ----------------------------------------------------------------------------------------------------------------------------
ExpertSet DeviceWeights::upload_experts(int layer, int first, int count, DeviceAllocator *to) {
  const d::Config &c = s_.config();
  DeviceAllocator &dst = to ? *to : dst_;
  if (first < 0 || count < 1 || first + count > c.experts_of(layer)) fail("expert range outside the layer");
  ExpertSet es;
  es.layer = layer;
  es.first = first;
  es.count = count;
  const bool xf4 = o_.experts == ExpertFmt::xf4;
  if (xf4 && !s_.has_experts_xf4(layer)) fail("layer " + std::to_string(layer) + ": --experts xf4 but the store has no experts-xf4 file (convert with --experts-format xf4)");
  if (!xf4 && !s_.has_experts(layer)) fail("layer " + std::to_string(layer) + ": no int4 expert file in the store");
  es.fmt = o_.experts;
  es.slot = ExpertSlot::make(c.hidden, c.moe_inter, es.fmt);
  const int per_blob = static_cast<int>(std::max<int64_t>(1, o_.blob_bytes / es.slot.bytes));
  const int nblobs = (count + per_blob - 1) / per_blob;
  for (int b = 0; b < nblobs; ++b) {
    const int n = std::min(per_blob, count - b * per_blob);
    const size_t bytes = static_cast<size_t>(n) * static_cast<size_t>(es.slot.bytes);
    es.blobs.emplace_back(&dst, dst.alloc(bytes, 256), bytes);
  }
  auto slot_ptr = [&](int i) { return static_cast<uint8_t *>(es.blobs[static_cast<size_t>(i / per_blob)].data()) + static_cast<int64_t>(i % per_blob) * es.slot.bytes; };

  std::atomic<int> next{0};
  std::mutex mu;
  std::exception_ptr err;
  const int nthreads = std::max(1, std::min({o_.threads, 16, count}));
  auto worker = [&] {
    try {
      HostAllocator host;
      LoadOptions lo;
      lo.verify_sha = o_.verify_sha;
      Loader L(s_, host, lo);
      std::vector<uint8_t> stage(static_cast<size_t>(es.slot.bytes));
      for (;;) {
        const int i = next.fetch_add(1);
        if (i >= count) break;
        if (xf4) {
          const ExpertBlobXF4 eb = L.load_expert_xf4(layer, first + i);
          repack_expert_xf4(eb.gate, eb.up, eb.down, c.hidden, c.moe_inter, es.slot, stage.data());
        } else {
          const ExpertBlob eb = L.load_expert(layer, first + i);
          repack_expert(eb.gate, eb.up, eb.down, c.hidden, c.moe_inter, es.slot, stage.data());
        }
        std::lock_guard<std::mutex> g(mu);  // one copy at a time into the allocator
        dst.copy_in(slot_ptr(i), stage.data(), stage.size());
      }
    } catch (...) {
      std::lock_guard<std::mutex> g(mu);
      if (!err) err = std::current_exception();
      next.store(count);
    }
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < nthreads; ++t) pool.emplace_back(worker);
  worker();
  for (std::thread &t : pool) t.join();
  if (err) std::rethrow_exception(err);

  // pointer tables (their values are the final addresses of the pieces). int4: gu codes | gu scales | dn codes | dn scales;
  // xf4 (c220 m6): gu codes | dn codes | gu s8 | dn s8 (the fp16 pointers stay null).
  const size_t tb = static_cast<size_t>(count) * sizeof(void *);
  std::vector<uint8_t> host_tbl(4 * tb);
  auto put_arr = [&](int a, auto fn) {
    std::vector<const void *> v(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) v[static_cast<size_t>(i)] = fn(slot_ptr(i));
    std::memcpy(host_tbl.data() + static_cast<size_t>(a) * tb, v.data(), tb);
  };
  if (!xf4) {
    put_arr(0, [&](const uint8_t *p) { return p + es.slot.gu_codes; });
    put_arr(1, [&](const uint8_t *p) { return p + es.slot.gu_scales; });
    put_arr(2, [&](const uint8_t *p) { return p + es.slot.dn_codes; });
    put_arr(3, [&](const uint8_t *p) { return p + es.slot.dn_scales; });
  } else {
    put_arr(0, [&](const uint8_t *p) { return p + es.slot.gu_codes; });
    put_arr(1, [&](const uint8_t *p) { return p + es.slot.dn_codes; });
    put_arr(2, [&](const uint8_t *p) { return p + es.slot.gu_s8; });
    put_arr(3, [&](const uint8_t *p) { return p + es.slot.dn_s8; });
  }
  es.table_buf = put(dst, host_tbl.data(), host_tbl.size());
  uint8_t *t0 = static_cast<uint8_t *>(es.table_buf.data());
  if (!xf4) {
    es.table.gu_codes = reinterpret_cast<const uint8_t *const *>(t0);
    es.table.gu_scales = reinterpret_cast<const uint16_t *const *>(t0 + tb);
    es.table.dn_codes = reinterpret_cast<const uint8_t *const *>(t0 + 2 * tb);
    es.table.dn_scales = reinterpret_cast<const uint16_t *const *>(t0 + 3 * tb);
  } else {
    es.table.gu_codes = reinterpret_cast<const uint8_t *const *>(t0);
    es.table.dn_codes = reinterpret_cast<const uint8_t *const *>(t0 + tb);
    es.table.gu_s8 = reinterpret_cast<const uint8_t *const *>(t0 + 2 * tb);
    es.table.dn_s8 = reinterpret_cast<const uint8_t *const *>(t0 + 3 * tb);
  }
  uploaded_ += static_cast<uint64_t>(es.bytes());
  return es;
}

// ---- model ---------------------------------------------------------------------------------------------------------------------------
const LayerWeights &ModelWeights::layer(int id) const {
  for (const LayerWeights &l : layers)
    if (l.layer == id) return l;
  fail("layer " + std::to_string(id) + " is not uploaded");
}
const ExpertSet &ModelWeights::expert_set(int id) const {
  for (const ExpertSet &e : experts)
    if (e.layer == id) return e;
  fail("experts of layer " + std::to_string(id) + " are not uploaded");
}
const IqExpertSet *ModelWeights::find_iq(int id) const {
  for (const IqExpertSet &e : iq)
    if (e.layer == id) return &e;
  return nullptr;
}
uint64_t ModelWeights::bytes() const {
  uint64_t b = top.embed.bytes() + top.head.bytes() + top.norm.bytes();
  for (const LayerWeights &l : layers) b += static_cast<uint64_t>(l.bytes);
  for (const ExpertSet &e : experts) b += static_cast<uint64_t>(e.bytes());
  for (const IqExpertSet &e : iq) b += static_cast<uint64_t>(e.bytes());
  return b;
}

ModelWeights DeviceWeights::upload_model(const std::vector<int> &layers, bool embed, bool head, DeviceAllocator *expert_dst, DeviceAllocator *embed_dst) {
  const d::Config &c = s_.config();
  ModelWeights mw;
  std::vector<int> ls = layers;
  std::sort(ls.begin(), ls.end());
  for (int l : ls) {
    if (!s_.has_layer(l)) fail("layer " + std::to_string(l) + ": no trunk file in the store");
    if (!o_.iq_dir.empty()) {  // c677 XEN_DS41_IQ: compact experts straight from the quantiser's files; the ExpertSet is an empty placeholder
      mw.layers.push_back(upload_layer(l));
      ExpertSet ph;
      ph.layer = l;
      mw.experts.push_back(std::move(ph));
      IqExpertSet ie = upload_iq_experts(o_.iq_dir, l, c.experts_of(l), c.hidden, c.moe_inter, expert_dst ? *expert_dst : dst_, o_.blob_bytes);
      uploaded_ += static_cast<uint64_t>(ie.bytes());
      mw.iq.push_back(std::move(ie));
      continue;
    }
    if (!(o_.experts == ExpertFmt::xf4 ? s_.has_experts_xf4(l) : s_.has_experts(l))) fail("layer " + std::to_string(l) + ": no " + expert_fmt_name(o_.experts) + " expert file in the store");
    mw.layers.push_back(upload_layer(l));
    mw.experts.push_back(upload_experts(l, 0, c.experts_of(l), expert_dst));
  }
  mw.top = upload_top(embed, head, embed_dst);
  return mw;
}

// ---- top ---------------------------------------------------------------------------------------------------------------------------------
TopWeights DeviceWeights::upload_top(bool embed, bool head, DeviceAllocator *embed_dst) {
  const d::Config &c = s_.config();
  HostAllocator host;
  LoadOptions lo;
  lo.verify_sha = o_.verify_sha;
  Loader L(s_, host, lo);
  TopWeights t;
  t.vocab = c.vocab;
  auto bf16_big = [&](const char *name, DeviceAllocator &a) {
    const LoadedTensor lt = L.load(name);
    if (lt.dtype != DType::bf16 || lt.shape.size() != 2 || lt.shape[0] != c.vocab || lt.shape[1] != c.hidden) fail(std::string(name) + ": not bf16 [vocab][hidden]");
    Buffer b(&a, a.alloc(lt.buf.bytes(), 256), lt.buf.bytes());
    // in 256 MiB pieces so a staging copy stays small
    const size_t piece = 256u << 20;
    for (size_t off = 0; off < lt.buf.bytes(); off += piece)
      a.copy_in(static_cast<uint8_t *>(b.data()) + off, static_cast<const uint8_t *>(lt.buf.data()) + off, std::min(piece, lt.buf.bytes() - off));
    uploaded_ += lt.buf.bytes();
    return b;
  };
  if (embed) {
    t.embed = bf16_big("embed.weight", embed_dst ? *embed_dst : dst_);
    t.embed_p = static_cast<const uint16_t *>(t.embed.data());
  }
  if (head) {
    t.head = bf16_big("head.weight", dst_);
    t.head_p = static_cast<const uint16_t *>(t.head.data());
  }
  const LoadedTensor nt = L.load("norm.weight");
  if (nt.dtype != DType::bf16 || nt.numel() != c.hidden) fail("norm.weight: not bf16 [hidden]");
  std::vector<float> f(static_cast<size_t>(c.hidden));
  const uint16_t *src = static_cast<const uint16_t *>(nt.buf.data());
  for (size_t i = 0; i < f.size(); ++i) f[i] = bf16_to_f32(src[i]);
  t.norm = put(dst_, f.data(), f.size() * 4);
  t.norm_p = static_cast<const float *>(t.norm.data());
  return t;
}


TopWeights DeviceWeights::upload_top_tp4(bool embed, bool head, int rank, int ranks) {
  if (ranks < 2 || rank < 0 || rank >= ranks) fail("upload_top_tp4: bad rank / ranks");
  const d::Config &c = s_.config();
  HostAllocator host;
  LoadOptions lo;
  lo.verify_sha = o_.verify_sha;
  Loader L(s_, host, lo);
  TopWeights t;
  t.vocab = c.vocab;
  if (c.vocab % ranks) fail("upload_top_tp4: vocab " + std::to_string(c.vocab) + " is not divisible by " + std::to_string(ranks));
  const int64_t vs = c.vocab / ranks, r0 = static_cast<int64_t>(rank) * vs;
  auto bf16_big_slice = [&](const char *name, DeviceAllocator &a) {
    const LoadedTensor lt = L.load(name);
    if (lt.dtype != DType::bf16 || lt.shape.size() != 2 || lt.shape[0] != c.vocab || lt.shape[1] != c.hidden) fail(std::string(name) + ": not bf16 [vocab][hidden]");
    const size_t row_bytes = static_cast<size_t>(c.hidden) * 2;
    const size_t bytes = static_cast<size_t>(vs) * row_bytes;
    Buffer b(&a, a.alloc(bytes, 256), bytes);
    const size_t piece = 256u << 20;
    const uint8_t *src = static_cast<const uint8_t *>(lt.buf.data()) + static_cast<size_t>(r0) * row_bytes;
    for (size_t off = 0; off < bytes; off += piece)
      a.copy_in(static_cast<uint8_t *>(b.data()) + off, src + off, std::min(piece, bytes - off));
    uploaded_ += bytes;
    return b;
  };
  if (embed) {
    t.embed = bf16_big_slice("embed.weight", dst_);
    t.embed_p = static_cast<const uint16_t *>(t.embed.data());
  }
  if (head) {
    t.head = bf16_big_slice("head.weight", dst_);
    t.head_p = static_cast<const uint16_t *>(t.head.data());
  }
  const LoadedTensor nt = L.load("norm.weight");
  if (nt.dtype != DType::bf16 || nt.numel() != c.hidden) fail("norm.weight: not bf16 [hidden]");
  std::vector<float> f(static_cast<size_t>(c.hidden));
  const uint16_t *src = static_cast<const uint16_t *>(nt.buf.data());
  for (size_t i = 0; i < f.size(); ++i) f[i] = bf16_to_f32(src[i]);
  t.norm = put(dst_, f.data(), f.size() * 4);
  t.norm_p = static_cast<const float *>(t.norm.data());
  return t;
}

}  // namespace xenithium::arch::ds41
