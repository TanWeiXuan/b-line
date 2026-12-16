// Xenithium · ds41 ds-15 sub-6: HOST-TWIN BIT-EXACT GATE of the fp8 trunk path against the bf16 trunk path.
// Plain g++, no SYCL, no Level Zero, never opens a device: this proves the arithmetic of DS41_TRUNK=fp8 on the host, not the card.
//
// The gate: for every dense trunk Linear of the given layers, on ONE identical activation buffer, it runs
//   path A  ops::gemm_bf16            on the bf16 trunk weights uploaded by DeviceWeights (the unchanged path, the oracle)
//   path B  ops::gemm_fp8<B,REF=false> on the e4m3 codes + e8m0 block scales uploaded by DeviceWeights (dequant inside the GEMM)
// and requires the two outputs to be BIT FOR BIT equal -- checked three ways: the 128 per-lane fp32 partials (memcmp),
// the bf16 output bits, and a byte-exact memcmp of the whole output buffer, which is also written to a file so the
// build script can `cmp` the two files independently of this program.
//
// Why it must hold: the fp8 trunk stores the SAME numbers as the bf16 trunk (e4m3 x 2^k is exact in fp32 and, inside
// bf16's normal range, exactly a bf16 -- docs/ds41/FORMAT.md, measured by sub-2 / sub-3 / sub-4), so path B multiplies the
// same addends as path A in the same order. The folded accumulation order (gemm_fp8's kRefBlockAccum = false) is what makes
// the grouping identical; the reference's block-scaled order groups the fp32 adds per scale block and is MEASURED here too,
// not assumed equal (sub-4 measured a handful of differing bf16 outputs for it).
//
// What this does NOT prove: anything on a card. No SYCL queue, no device, no /dev/dri, no device compiler. The GEMM twins
// copy the lane structure of the device kernels (one work-group of 128 lanes per output element, lane li takes k = li,
// li + 128, ..., fp32 accumulate, one group reduction) and emulate sycl::reduce_over_group with a fixed binary tree so the
// host is deterministic; the device's reduction order is unspecified but is the same call for both kernels, and the
// per-lane partial check is what makes the two bit identical whatever order it picks. The weights are synthetic (fixed
// seed) on the real per-layer shapes of tests/data/ds41/config.json, not the real checkpoint.
//
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 reference (MIT).
#include "device_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "attn_core.hpp"
#include "device_arena.hpp"
#include "runtime_plan.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/arch/deepseek41/names.hpp"
#include "xenithium/arch/ds41/loader.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/quant/export.hpp"

namespace fs = std::filesystem;
namespace r = xenithium::arch::ds41;
namespace d = xenithium::arch::deepseek41;
namespace m = xenithium::model;
namespace A = xenithium::ds41::attn;
namespace q = xenithium::quant;

static int g_checks = 0, g_fails = 0;
static void check(bool ok, const std::string &what) {
  ++g_checks;
  if (!ok) ++g_fails;
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
}
static std::string src_dir() {
#ifdef XENITHIUM_SOURCE_DIR
  return XENITHIUM_SOURCE_DIR;
#endif
  return fs::current_path().string();
}
static std::string env_or(const char *name, const char *dflt) {
  const char *v = std::getenv(name);
  return (v && *v) ? std::string(v) : std::string(dflt);
}

// ---- the fp8 path's decoders, copied from src/arch/ds41/forward_ops.cpp. Check 1 proves them against the loader's own ones. -------
static inline float e4m3f(uint8_t b) {
  const int e = static_cast<int>((b >> 3) & 15), m = static_cast<int>(b & 7);
  if (e == 15 && m == 7) return __builtin_nanf("");
  const float v = (e == 0) ? static_cast<float>(m) * 0.125f * A::pow2i(-6)  // subnormal: m / 8 * 2^-6
                           : (1.0f + static_cast<float>(m) * 0.125f) * A::pow2i(e - 7);
  return (b & 0x80) ? -v : v;
}
static inline float e8m0f(uint8_t b) {  // 2^(b - 127)
  if (b == 255) return __builtin_nanf("");
  const int e = static_cast<int>(b) - 127;
  if (e >= -126) return A::pow2i(e);
  return __builtin_bit_cast(float, 1u << (e + 149));  // 2^-127 is an fp32 subnormal (smallest normal is 2^-126)
}

// ---- the fixture's e4m3 encoder (the converter's weight rule); check 2 proves it against the production quantiser -----------------
static uint8_t q_e4m3_code(float v) {
  const float ax = std::fabs(v);
  const uint32_t sgn = (__builtin_bit_cast(uint32_t, v) >> 31) & 1u;
  if (ax == 0.f) return static_cast<uint8_t>(sgn << 7);
  const int be = static_cast<int>((__builtin_bit_cast(uint32_t, ax) >> 23) & 0xFF) - 127;
  uint32_t e, mm;
  if (be < -6) {
    mm = static_cast<uint32_t>(ax * 512.f + 0.5f);  // subnormal: ax = mm / 8 * 2^-6 = mm * 2^-9
    e = 0;
  } else {
    mm = static_cast<uint32_t>((ax / A::pow2i(be) - 1.f) * 8.f + 0.5f);
    e = static_cast<uint32_t>(be + 7);
  }
  if (mm > 7u) { mm = 0; ++e; }  // 1.9375 rounds up into the next binade
  return static_cast<uint8_t>((sgn << 7) | (e << 3) | mm);
}

// ---- deterministic pseudo-random source: no <random>, no time, no pid, so every run on every machine produces the same bits ------
static uint64_t g_rs = 0x243F6A8885A308D3ull;
static uint32_t rnd32() {
  g_rs ^= g_rs << 13;
  g_rs ^= g_rs >> 7;
  g_rs ^= g_rs << 17;
  return static_cast<uint32_t>(g_rs >> 32);
}
static float gauss() {  // Box-Muller on two uniforms
  const double u1 = static_cast<double>(rnd32() % 16777216u + 1u) / 16777217.0;
  const double u2 = static_cast<double>(rnd32()) / 4294967296.0;
  return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}

// ---- fixed binary tree over kWg floats: the host-deterministic stand-in for sycl::reduce_over_group ------------------------------
static const int kWg = 128;  // forward_ops.cpp's work-group size
static float tree_reduce(float p[kWg]) {
  for (int s = 1; s < kWg; s <<= 1)
    for (int i = 0; i + s < kWg; i += 2 * s) p[i] += p[i + s];
  return p[0];
}

// ---- the two GEMM twins: the lane structure of forward_ops.cpp's GemmK and GemmFp8K, one output element at a time ---------------
// path A: gemm_bf16<X = uint16_t, O = uint16_t> -- a += bf16f(x[i]) * bf16f(w[j][i]), one reduce, store_f rounds to bf16.
static void gemm_bf16_twin(const uint16_t *x, const uint16_t *w, int rows, int n, int k, std::vector<uint16_t> &out, std::vector<float> *partials) {
  out.assign(static_cast<size_t>(rows) * static_cast<size_t>(n), 0);
  if (partials) partials->assign(static_cast<size_t>(rows) * static_cast<size_t>(n) * kWg, 0.f);
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < n; ++j) {
      float p[kWg] = {0.f};
      for (int li = 0; li < kWg; ++li)
        for (int i = li; i < k; i += kWg) p[li] += A::bf16f(x[static_cast<int64_t>(r) * k + i]) * A::bf16f(w[static_cast<int64_t>(j) * k + i]);
      if (partials) std::memcpy(&(*partials)[(static_cast<size_t>(r) * n + static_cast<size_t>(j)) * kWg], p, sizeof(p));
      out[static_cast<size_t>(r) * n + static_cast<size_t>(j)] = A::f2bf(tree_reduce(p));  // store_f<uint16_t>
    }
}

// path B: gemm_fp8<X = uint16_t, O = uint16_t, B, REF>. REF = false is the folded order the gate requires; REF = true is the
// reference's block-scaled order, measured but not required to be equal.
static void gemm_fp8_twin(const uint16_t *x, const uint8_t *w, const uint8_t *ws, int B, bool REF, int rows, int n, int k,
                          std::vector<uint16_t> &out, std::vector<float> *partials) {
  const int sk = k / B;
  out.assign(static_cast<size_t>(rows) * static_cast<size_t>(n), 0);
  if (partials) partials->assign(static_cast<size_t>(rows) * static_cast<size_t>(n) * kWg, 0.f);
  for (int r = 0; r < rows; ++r)
    for (int j = 0; j < n; ++j) {
      const uint8_t *sr = ws + static_cast<size_t>(j / B) * static_cast<size_t>(sk);  // this output row's e8m0 scales
      float a = 0.f;
      if (REF) {
        // kernel.py fp8_gemm_kernel: a fp32 partial per kScaleBlock-wide k block, scaled by the block's e8m0, added to the accumulator
        for (int b = 0; b < sk; ++b) {
          float p[kWg] = {0.f};
          for (int li = 0; li < kWg; ++li)
            for (int i = li; i < B; i += kWg) p[li] += A::bf16f(x[static_cast<int64_t>(r) * k + b * B + i]) * e4m3f(w[static_cast<int64_t>(j) * k + b * B + i]);
          a += tree_reduce(p) * e8m0f(sr[b]);
        }
      } else {
        // the scale is a power of two, so folding it into the product is exact: the same addends as gemm_bf16, in the same order
        float p[kWg] = {0.f};
        for (int li = 0; li < kWg; ++li)
          for (int i = li; i < k; i += kWg)
            p[li] += A::bf16f(x[static_cast<int64_t>(r) * k + i]) * (e4m3f(w[static_cast<int64_t>(j) * k + i]) * e8m0f(sr[i / B]));
        if (partials) std::memcpy(&(*partials)[(static_cast<size_t>(r) * n + static_cast<size_t>(j)) * kWg], p, sizeof(p));
        a = tree_reduce(p);
      }
      out[static_cast<size_t>(r) * n + static_cast<size_t>(j)] = A::f2bf(a);
    }
}

// ---- ops::fq_fp8_rows_bf16's twin (forward_ops.cpp: bf16f, fq_fp8_block(32, 32), f2bf): the reference's act_quant ---------------
static void fq_rows_bf16_twin(uint16_t *x, int64_t rows, int n) {
  for (int64_t rr = 0; rr < rows; ++rr)
    for (int b = 0; b < n; b += 32) {
      float t[32];
      for (int i = 0; i < 32; ++i) t[i] = A::bf16f(x[static_cast<size_t>(rr) * static_cast<size_t>(n) + static_cast<size_t>(b) + static_cast<size_t>(i)]);
      A::fq_fp8_block(t, 32, 32);
      for (int i = 0; i < 32; ++i) x[static_cast<size_t>(rr) * static_cast<size_t>(n) + static_cast<size_t>(b) + static_cast<size_t>(i)] = A::f2bf(t[i]);
    }
}

// ---- one Linear's fp8 data the way the checkpoint stores it (sub-3's fixture, e8m0 in the range sub-2 measured on the real trunk) --
struct Fp8Src {
  int64_t n = 0, k = 0;
  std::vector<uint8_t> code;   // [n][k]
  std::vector<uint8_t> scale;  // [ceil(n / B)][ceil(k / B)]
  std::vector<uint16_t> bf16;  // [n][k], the bf16 of the exact product: today's trunk-LNN.safetensors content
};

static Fp8Src make_fp8(int64_t n, int64_t k, int B, int emin, int emax, std::mt19937_64 &rng) {
  Fp8Src s;
  s.n = n;
  s.k = k;
  const int64_t sr = (n + B - 1) / B, sc = (k + B - 1) / B;
  s.code.assign(static_cast<size_t>(n) * static_cast<size_t>(k), 0);
  s.scale.assign(static_cast<size_t>(sr) * static_cast<size_t>(sc), 0);
  s.bf16.assign(static_cast<size_t>(n) * static_cast<size_t>(k), 0);
  std::uniform_int_distribution<int> exp_d(emin, emax), code_d(0, 254);
  for (int64_t r0 = 0; r0 < n; r0 += B)
    for (int64_t c0 = 0; c0 < k; c0 += B) {
      const int e = exp_d(rng);
      s.scale[static_cast<size_t>(r0 / B) * static_cast<size_t>(sc) + static_cast<size_t>(c0 / B)] = static_cast<uint8_t>(e + 127);
      const float S = r::e8m0_to_f32(static_cast<uint8_t>(e + 127));
      for (int64_t rr = r0; rr < std::min(n, r0 + B); ++rr)
        for (int64_t cc = c0; cc < std::min(k, c0 + B); ++cc) {
          int code = code_d(rng);
          if (code == 0x7f || code == 0xff) code = 0;  // e4m3fn NaN is not a weight
          const size_t i = static_cast<size_t>(rr) * static_cast<size_t>(k) + static_cast<size_t>(cc);
          s.code[i] = static_cast<uint8_t>(code);
          s.bf16[i] = A::f2bf(r::e4m3_to_f32(s.code[i]) * S);  // exact: every e4m3 x 2^k is a bf16 in this range
        }
    }
  return s;
}

// ---- a synthetic converted store (sub-3's harness): trunk-LNN.safetensors, plus its own fp8 file set when `split` ---------------
static size_t elem_bytes(m::DType t) {
  if (t == m::DType::f32) return 4;
  if (t == m::DType::bf16 || t == m::DType::f16) return 2;
  return 1;  // f8_e4m3 / f8_e8m0 / i8
}

static void write_trunk(const fs::path &dir, const d::Config &c, int layer, const std::vector<std::pair<std::string, Fp8Src>> &fp8, int B, bool split,
                        std::mt19937_64 &rng) {
  const auto roles = d::role_table(c);
  const std::string pre = d::layer_prefix(c, layer);
  std::vector<q::StTensor> plain, fp8t;
  std::vector<std::vector<uint8_t>> keep;
  std::uniform_real_distribution<float> u(-0.05f, 0.05f);
  auto add = [&](std::vector<q::StTensor> &into, const std::string &name, const char *dt, std::vector<int64_t> shape, std::vector<uint8_t> payload) {
    q::StTensor t;
    t.name = name;
    t.dtype = dt;
    t.shape = std::move(shape);
    t.bytes = payload.size();
    into.push_back(std::move(t));
    into.back().data = payload.data();
    keep.push_back(std::move(payload));  // a moved vector keeps its buffer, so the pointer above stays valid
  };
  for (const d::TensorSpec &t : d::layer_tensors(c, roles, layer)) {
    int64_t nn = 1;
    for (int64_t x : t.shape) nn *= x;
    if (t.dtype == m::DType::f8_e4m3) {
      const std::string lin = t.name.substr(pre.size(), t.name.size() - pre.size() - 7);
      const auto it = std::find_if(fp8.begin(), fp8.end(), [&](const auto &p) { return p.first == lin; });
      if (it == fp8.end()) throw std::runtime_error("write_trunk: no fp8 source for " + t.name);
      const Fp8Src &s = it->second;
      if (split) {
        add(fp8t, t.name, "F8_E4M3", {t.shape[0], t.shape[1]}, s.code);
        add(fp8t, t.name.substr(0, t.name.size() - 7) + ".scale", "F8_E8M0", {(t.shape[0] + B - 1) / B, (t.shape[1] + B - 1) / B}, s.scale);
        continue;
      }
      std::vector<uint8_t> buf(static_cast<size_t>(nn) * 2);
      std::memcpy(buf.data(), s.bf16.data(), buf.size());
      add(plain, t.name, "BF16", t.shape, std::move(buf));
      continue;
    }
    if (t.dtype == m::DType::f8_e8m0) continue;  // the scale sibling lives in the fp8 file set (split) or is folded into the product
    std::vector<uint8_t> buf(static_cast<size_t>(nn) * elem_bytes(t.dtype));
    if (t.dtype == m::DType::f32) {
      float *f = reinterpret_cast<float *>(buf.data());
      for (int64_t i = 0; i < nn; ++i) f[i] = u(rng);
    } else if (t.dtype == m::DType::bf16 || t.dtype == m::DType::f16) {
      uint16_t *b = reinterpret_cast<uint16_t *>(buf.data());
      for (int64_t i = 0; i < nn; ++i) {  // any bf16 bits that are not inf / nan
        uint16_t v = static_cast<uint16_t>(rng() & 0xffff);
        if ((v & 0x7f80) == 0x7f80) v = 0;
        b[i] = v;
      }
    } else {
      std::memset(buf.data(), 0x5a, buf.size());
    }
    add(plain, t.name, std::string(m::dtype_name(t.dtype)).c_str(), t.shape, std::move(buf));
  }
  const std::string stem = r::trunk_file_stem(c, layer);
  q::write_safetensors((dir / (stem + ".safetensors")).string(), plain, {{"format", "pt"}, {"xenithium_scheme", "trunk-bf16"}});
  if (split && !fp8t.empty())
    q::write_safetensors((dir / (stem + "-fp8.safetensors")).string(), fp8t, {{"format", "pt"}, {"xenithium_scheme", "trunk-fp8"}});
}

// the bf16 pointer a LayerWeights holds for one fp8 Linear (null when it is on the card as fp8)
static const uint16_t *bf16_of(const r::LayerWeights &lw, const std::string &lin) {
  const std::string a = lin.substr(0, lin.find('.'));
  if (a != "attn" && a != "ffn") return nullptr;
  if (lin == "attn.wq_a") return lw.attn.wq_a;
  if (lin == "attn.wq_b") return lw.attn.wq_b;
  if (lin == "attn.wkv") return lw.attn.wkv;
  if (lin == "attn.wo_a") return lw.attn.wo_a;
  if (lin == "attn.wo_b") return lw.attn.wo_b;
  if (lin == "attn.indexer.wq_b") return lw.attn.idx_wq_b;
  if (lin == "ffn.shared_experts.w1") return lw.sh_w1;
  if (lin == "ffn.shared_experts.w2") return lw.sh_w2;
  if (lin == "ffn.shared_experts.w3") return lw.sh_w3;
  return nullptr;
}

static std::string sanitize(std::string s) {
  for (char &ch : s)
    if (ch == '.' || ch == '/') ch = '_';
  return s;
}

// ---- DS41_TRUNK: the switch this gate is about, read in one place (sub-5 owns the wiring; sub-3 owns parse_trunk_fmt) ------------
static r::TrunkFmt trunk_fmt_from_env(bool &ok) {
  const std::string v = env_or("DS41_TRUNK", "bf16");
  r::TrunkFmt f = r::TrunkFmt::bf16;
  ok = r::parse_trunk_fmt(v, f);
  return f;
}

struct Totals {
  int64_t linears = 0, elements = 0, partial_diff = 0, out_diff = 0, byte_diff = 0, ref_out_diff = 0, weight_diff = 0;
  double worst_ref = 0.0;
  int64_t b128_elements = 0, b128_out_diff = 0, b128_weight_diff = 0;  // MEASURED, not required: the 128 x 128 re-block
};

// ---- the 128 x 128 re-block, MEASURED (the job text asks for 128; the checkpoint's own grid is 32) --------------------------------
// The bf16-only store is re-blocked to 128 x 128 on the fly (fp8_allow_lossy, because sub-3 measures that recovery as lossy on a
// wide-spread block) and the folded fp8 GEMM runs on those codes. This is a measurement, not a check: it says what the GEMM-level
// consequence of the block choice is on this fixture, so the owner's block-size decision has a number behind it.
static void measure_block128(const r::LayerWeights &wf128, const r::LayerWeights &ob, int rows, int layer, Totals &T) {
  std::printf("    -- 128 x 128 re-block (measured, not required): %zu Linears --\n", wf128.trunk_fp8.size());
  for (const r::Fp8Mat &x : wf128.trunk_fp8) {
    const uint16_t *wp = bf16_of(ob, x.name);
    if (!wp) continue;
    std::vector<uint16_t> back(static_cast<size_t>(x.n) * static_cast<size_t>(x.k));
    r::fp8_to_bf16_bits(x.w, x.s, x.n, x.k, x.block, back.data());
    int64_t wbad = 0;
    for (int64_t i = 0; i < x.n * x.k; ++i)
      if (wp[i] != back[static_cast<size_t>(i)]) ++wbad;
    std::vector<uint16_t> xb(static_cast<size_t>(rows) * static_cast<size_t>(x.k)), o_a, o_b;
    g_rs = 0x243F6A8885A308D3ull ^ (static_cast<uint64_t>(layer) << 40) ^ (static_cast<uint64_t>(x.n) << 20) ^ static_cast<uint64_t>(x.k);
    for (auto &v : xb) v = A::f2bf(gauss() * 1.5f);
    fq_rows_bf16_twin(xb.data(), rows, x.k);
    gemm_bf16_twin(xb.data(), wp, rows, static_cast<int>(x.n), static_cast<int>(x.k), o_a, nullptr);
    gemm_fp8_twin(xb.data(), x.w, x.s, x.block, false, rows, static_cast<int>(x.n), static_cast<int>(x.k), o_b, nullptr);
    int64_t od = 0;
    for (size_t i = 0; i < o_a.size(); ++i)
      if (o_a[i] != o_b[i]) ++od;
    T.b128_elements += static_cast<int64_t>(o_a.size());
    T.b128_out_diff += od;
    T.b128_weight_diff += wbad;
    std::printf("      %-28s %5ld x %-5ld  weights not the bf16 value: %ld / %ld (%.4f %%)   GEMM outputs differing: %ld / %zu (%.4f %%)\n", x.name.c_str(), (long)x.n,
                (long)x.k, (long)wbad, (long)(x.n * x.k), (x.n * x.k) != 0 ? 100.0 * static_cast<double>(wbad) / static_cast<double>(x.n * x.k) : 0.0, (long)od,
                o_a.size(), o_a.size() != 0 ? 100.0 * static_cast<double>(od) / static_cast<double>(o_a.size()) : 0.0);
  }
}

// one Linear, one activation mode: run both paths on the SAME buffer and compare
static void run_linear(const r::Fp8Mat &x, const uint16_t *w_bf16, int rows, const std::string &act, const fs::path &art, int layer, Totals &T) {
  std::vector<uint16_t> xb(static_cast<size_t>(rows) * static_cast<size_t>(x.k));
  g_rs = 0x243F6A8885A308D3ull ^ (static_cast<uint64_t>(layer) << 40) ^ (static_cast<uint64_t>(x.n) << 20) ^ static_cast<uint64_t>(x.k);
  for (auto &v : xb) v = A::f2bf(gauss() * 1.5f);
  if (act == "quant") fq_rows_bf16_twin(xb.data(), rows, x.k);  // the reference's act_quant, applied to BOTH paths identically

  std::vector<uint16_t> o_a, o_b, o_ref;
  std::vector<float> p_a, p_b;
  gemm_bf16_twin(xb.data(), w_bf16, rows, static_cast<int>(x.n), static_cast<int>(x.k), o_a, &p_a);
  gemm_fp8_twin(xb.data(), x.w, x.s, x.block, false, rows, static_cast<int>(x.n), static_cast<int>(x.k), o_b, &p_b);
  gemm_fp8_twin(xb.data(), x.w, x.s, x.block, true, rows, static_cast<int>(x.n), static_cast<int>(x.k), o_ref, nullptr);

  int64_t pdiff = 0, odiff = 0, rdiff = 0, bdiff = 0;
  double worst = 0.0;
  for (size_t i = 0; i < p_a.size(); ++i)
    if (std::memcmp(&p_a[i], &p_b[i], sizeof(float)) != 0) ++pdiff;
  for (size_t i = 0; i < o_a.size(); ++i) {
    if (o_a[i] != o_b[i]) ++odiff;
    if (o_a[i] != o_ref[i]) {
      ++rdiff;
      const double dd = std::fabs(static_cast<double>(A::bf16f(o_a[i])) - static_cast<double>(A::bf16f(o_ref[i])));
      if (dd > worst) worst = dd;
    }
  }
  bdiff = std::memcmp(o_a.data(), o_b.data(), o_a.size() * sizeof(uint16_t)) == 0 ? 0 : 1;  // the whole buffer, byte for byte

  // the byte-exact artifacts the build script cmps (independent of this program's counters)
  const std::string stem = "L" + std::to_string(layer) + "-" + sanitize(x.name) + "-" + act;
  FILE *fa = std::fopen((art / (stem + ".bf16.bin")).c_str(), "wb");
  FILE *fb = std::fopen((art / (stem + ".fp8.bin")).c_str(), "wb");
  if (fa) { std::fwrite(o_a.data(), 1, o_a.size() * sizeof(uint16_t), fa); std::fclose(fa); }
  if (fb) { std::fwrite(o_b.data(), 1, o_b.size() * sizeof(uint16_t), fb); std::fclose(fb); }

  T.linears += 1;
  T.elements += static_cast<int64_t>(o_a.size());
  T.partial_diff += pdiff;
  T.out_diff += odiff;
  T.byte_diff += bdiff;
  T.ref_out_diff += rdiff;
  if (worst > T.worst_ref) T.worst_ref = worst;

  std::printf("    %-28s %5ld x %-5ld rows=%-3d act=%-5s  outputs=%-8zu partials_diff=%-6ld out_bits_diff=%-4ld memcmp=%s  ref-order_diff=%ld (worst %g)\n",
              x.name.c_str(), (long)x.n, (long)x.k, rows, act.c_str(), o_a.size(), (long)pdiff, (long)odiff, bdiff ? "DIFF" : "same", (long)rdiff, worst);
  check(pdiff == 0, x.name + " [" + act + "]: the 128 per-lane fp32 partials of gemm_fp8(folded) == gemm_bf16, bit for bit");
  check(odiff == 0 && bdiff == 0, x.name + " [" + act + "]: gemm_fp8(folded) outputs == gemm_bf16 outputs, bit for bit and byte for byte");
}

int main(int argc, char **argv) {
  try {
    std::vector<int> layers;
    for (int i = 1; i < argc; ++i) layers.push_back(std::atoi(argv[i]));
    if (layers.empty()) layers = {0, 2};  // the two layers the job text names
    const int rows = std::atoi(env_or("DS41_TWIN_ROWS", "8").c_str());
    const int B = std::atoi(env_or("DS41_TWIN_BLOCK", "32").c_str());  // the checkpoint's own block (sub-2 measured 32 x 32)
    const std::string act = env_or("DS41_TWIN_ACT", "quant");          // quant | raw | both
    const fs::path art = env_or("DS41_TWIN_ART", "twin-artifacts");
    fs::create_directories(art);

    bool ok = true;
    const r::TrunkFmt ef = trunk_fmt_from_env(ok);
    const char *env_raw = std::getenv("DS41_TRUNK");
    const bool by_env = env_raw && *env_raw;
    // stdout carries ONLY deterministic content, so two runs of this gate diff to zero bytes (the run-to-run variation check)
    std::printf("ds41-fp8-trunk-twin: DS41_TRUNK=%s -> %s (parsed=%s), block %d, rows %d, act %s\n", by_env ? env_raw : "(unset)", r::trunk_fmt_name(ef),
                ok ? "yes" : "no", B, rows, act.c_str());
    std::fprintf(stderr, "ds41-fp8-trunk-twin: g++ host twin, no SYCL queue, no device; artifacts %s\n", art.c_str());

    // ---- check 0: the switch itself ------------------------------------------------------------------------------
    if (!by_env)
      check(ok && ef == r::TrunkFmt::bf16, "DS41_TRUNK unset resolves to bf16 (the new path is OFF by default)");
    else
      check(ok && std::string(r::trunk_fmt_name(ef)) == std::string(env_raw), std::string("DS41_TRUNK=") + env_raw + " selects the " + r::trunk_fmt_name(ef) +
                                                                                 " trunk path");
    {
      r::TrunkFmt f = r::TrunkFmt::fp8;
      check(r::parse_trunk_fmt("fp8", f) && f == r::TrunkFmt::fp8 && r::parse_trunk_fmt("bf16", f) && f == r::TrunkFmt::bf16 &&
                !r::parse_trunk_fmt("FP8", f) && !r::parse_trunk_fmt("", f) && !r::parse_trunk_fmt("fp16", f),
            "parse_trunk_fmt accepts \"fp8\" / \"bf16\" and refuses anything else");
    }

    // ---- check 1: the twin's decoders are the loader's decoders (the fp8 path reads the same numbers) --------------
    {
      int64_t bad = 0;
      for (int b = 0; b < 256; ++b) {
        const float a = e4m3f(static_cast<uint8_t>(b)), l = r::e4m3_to_f32(static_cast<uint8_t>(b));
        if (std::isnan(a) != std::isnan(l)) ++bad;
        else if (!std::isnan(a) && std::memcmp(&a, &l, sizeof(float)) != 0) ++bad;
        const float c = e8m0f(static_cast<uint8_t>(b)), e = r::e8m0_to_f32(static_cast<uint8_t>(b));
        if (std::isnan(c) != std::isnan(e)) ++bad;
        else if (!std::isnan(c) && std::memcmp(&c, &e, sizeof(float)) != 0) ++bad;
      }
      check(bad == 0, "the twin's e4m3 / e8m0 decoders == the loader's production decoders on all 256 codes (" + std::to_string(bad) + " differ)");
    }

    // ---- check 2: the fixture's e4m3 encoder == the production quantiser -------------------------------------------
    {
      int64_t bad = 0, tot = 0;
      g_rs = 0x243F6A8885A308D3ull;
      for (int i = 0; i < 20000; ++i) {
        float v = gauss() * 3.f;
        v = v > 448.f ? 448.f : (v < -448.f ? -448.f : v);
        ++tot;
        if (e4m3f(q_e4m3_code(v)) != A::q_e4m3(v)) ++bad;
      }
      check(bad == 0, "the fixture's e4m3 encoder reproduces the production quantiser A::q_e4m3 (" + std::to_string(tot - bad) + " / " + std::to_string(tot) + ")");
    }

    const m::ModelConfig mc = m::ModelConfig::load(src_dir() + "/tests/data/ds41");
    const d::Config c = d::Config::parse(mc);
    r::HostAllocator host;
    r::BudgetAllocator budget(host, 64ull << 30);  // the host stands in for a card
    Totals T;
    int64_t weight_diff_total = 0, weight_total = 0;

    for (const int layer : layers) {
      const std::string pre = d::layer_prefix(c, layer);
      std::vector<std::string> lins = r::trunk_fp8_linears(c, layer);
      std::printf("\n== layer %d (%s): %zu fp8 trunk Linears, hidden %d, moe_inter %d, checkpoint block %d ==\n", layer, pre.c_str(), lins.size(), c.hidden,
                  c.moe_inter, c.block);

      // the synthetic store: one fp8 source per Linear, written as bf16 (today's format) and as its own fp8 file set
      const auto roles = d::role_table(c);
      std::vector<std::pair<std::string, Fp8Src>> fp8;
      std::mt19937_64 rng(20261210u + static_cast<uint64_t>(layer));
      for (const std::string &lin : lins) {
        const std::vector<d::TensorSpec> specs = d::layer_tensors(c, roles, layer);  // alive: `spec` points into it
        const d::TensorSpec *spec = nullptr;
        for (const d::TensorSpec &t : specs)
          if (t.name == pre + lin + ".weight") spec = &t;
        if (!spec) throw std::runtime_error("trunk_fp8_linears returned a Linear that is not in the format: " + lin);
        fp8.emplace_back(lin, make_fp8(spec->shape[0], spec->shape[1], B, -13, -7, rng));  // e8m0 2^-13 .. 2^-7: sub-2's measured range
      }
      // two stores, like sub-3's: one in today's format (every Linear as the bf16 of its exact product) and one with the fp8
      // Linears in their own file set (Loader::load_trunk takes BF16 / F32 trunk tensors only)
      const fs::path work = art.parent_path() / ("store-L" + std::to_string(layer));  // the store is a build artifact, not a compared output
      fs::remove_all(work);
      const fs::path dir_bf16 = work / "bf16", dir_fp8 = work / "fp8";
      fs::create_directories(dir_bf16);
      fs::create_directories(dir_fp8);
      fs::copy_file(src_dir() + "/tests/data/ds41/config.json", dir_bf16 / "config.json", fs::copy_options::overwrite_existing);
      fs::copy_file(src_dir() + "/tests/data/ds41/config.json", dir_fp8 / "config.json", fs::copy_options::overwrite_existing);
      write_trunk(dir_bf16, c, layer, fp8, B, false, rng);
      write_trunk(dir_fp8, c, layer, fp8, B, true, rng);
      const r::Store sb = r::Store::open({dir_bf16.string()}), sf = r::Store::open({dir_fp8.string()});

      r::UploadOptions uo;
      uo.verify_sha = false;
      r::UploadOptions uof = uo;
      uof.trunk = r::TrunkFmt::fp8;
      uof.trunk_fp8_block = B;
      const r::LayerWeights ob = r::DeviceWeights(sb, budget, uo).upload_layer(layer);   // path A's weights
      const r::LayerWeights wf = r::DeviceWeights(sf, budget, uof).upload_layer(layer);  // path B's weights
      check(ob.fmt == r::TrunkFmt::bf16 && wf.fmt == r::TrunkFmt::fp8, "layer " + std::to_string(layer) + ": the two uploads are the bf16 path and the fp8 path");
      check(wf.trunk_fp8.size() == lins.size(), "layer " + std::to_string(layer) + ": one Fp8Mat per fp8 Linear (" + std::to_string(wf.trunk_fp8.size()) + " of " + std::to_string(lins.size()) + ")");

      // the premise, re-measured here: dequantizing the uploaded fp8 buffers gives the bf16 trunk bit for bit
      int64_t wbad = 0, wtot = 0;
      for (const r::Fp8Mat &x : wf.trunk_fp8) {
        std::vector<uint16_t> back(static_cast<size_t>(x.n) * static_cast<size_t>(x.k));
        r::fp8_to_bf16_bits(x.w, x.s, x.n, x.k, x.block, back.data());
        const uint16_t *ref = bf16_of(ob, x.name);
        if (!ref) {
          check(false, "layer " + std::to_string(layer) + ": no bf16 oracle pointer for " + x.name);
          continue;
        }
        for (int64_t i = 0; i < x.n * x.k; ++i)
          if (ref[i] != back[static_cast<size_t>(i)]) ++wbad;
        wtot += x.n * x.k;
      }
      weight_diff_total += wbad;
      weight_total += wtot;
      check(wbad == 0, "layer " + std::to_string(layer) + ": dequantized fp8 weights == the bf16 trunk bit for bit (" + std::to_string(wbad) + " of " + std::to_string(wtot) + " differ)");

      // ---- the gate: both paths, one identical activation buffer, per Linear ------------------------------------------
      const std::vector<std::string> acts = (act == "both") ? std::vector<std::string>{"quant", "raw"} : std::vector<std::string>{act};
      for (const std::string &am : acts)
        for (const r::Fp8Mat &x : wf.trunk_fp8) {
          const uint16_t *wp = bf16_of(ob, x.name);
          if (!wp) {
            check(false, "layer " + std::to_string(layer) + ": no bf16 weights to compare against for " + x.name);
            continue;
          }
          run_linear(x, wp, rows, am, art, layer, T);
        }

      // the 128 x 128 re-block of the same bf16 store, measured (the job text's block size vs the checkpoint's 32)
      r::UploadOptions u128 = uof;
      u128.trunk_fp8_block = 128;
      u128.fp8_allow_lossy = true;  // sub-3 measures this recovery as lossy on a wide-spread block; refusing it is the default
      try {
        const r::LayerWeights w128 = r::DeviceWeights(sb, budget, u128).upload_layer(layer);
        measure_block128(w128, ob, rows, layer, T);
      } catch (const std::exception &e) {
        std::printf("    -- 128 x 128 re-block: refused -- %s\n", e.what());
      }
    }

    std::printf("\n== totals over %d layer(s) ==\n", static_cast<int>(layers.size()));
    std::printf("    Linears compared            : %ld\n", (long)T.linears);
    std::printf("    output elements compared    : %ld\n", (long)T.elements);
    std::printf("    per-lane partials differing : %ld / %ld\n", (long)T.partial_diff, (long)(T.elements * kWg));
    std::printf("    bf16 output bits differing  : %ld / %ld   (whole-buffer memcmp diffs: %ld)\n", (long)T.out_diff, (long)T.elements, (long)T.byte_diff);
    std::printf("    weight elements not the bf16 value: %ld / %ld\n", (long)weight_diff_total, (long)weight_total);
    std::printf("    reference block order (measured, NOT required): %ld of %ld outputs differ, largest abs difference %g\n", (long)T.ref_out_diff, (long)T.elements,
                T.worst_ref);
    std::printf("    128 x 128 re-block (measured, NOT required): weights %ld of %ld not the bf16 value; GEMM outputs %ld of %ld differ\n", (long)T.b128_weight_diff,
                (long)weight_total, (long)T.b128_out_diff, (long)T.b128_elements);
    check(T.partial_diff == 0 && T.out_diff == 0 && T.byte_diff == 0, "BIT EXACT: the fp8 trunk path equals the bf16 path on every compared element");
    std::printf("\nds41-fp8-trunk-twin: %d passed, %d failed\n", g_checks - g_fails, g_fails);
    return g_fails ? 1 : 0;
  } catch (const std::exception &e) {
    std::printf("\nds41-fp8-trunk-twin: FAILED -- %s\n", e.what());
    return 2;
  }
}
