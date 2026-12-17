// Xenithium · ds41 e2e (M2 prep, part "e2e"): the truncated DeepSeek-V4.1-Flash model (layers 0 and 2 + head) run END TO END through the
// HOST EMULATION of OUR kernels (hc / router / moe in src/kernels/ds41/*_body.hpp, the attention phases in src/arch/ds41/attn_*.hpp driven
// by attn_cpu.cpp) on the golden prompts, compared with the torch golden (tools/ds41_golden, fake quant on) at every intermediate and at
// the logits. NOT the numpy refs. No SYCL, no Level Zero, no device: plain C++ (the same inline code the SYCL kernels run), host threads.
//
// Two modes:
//   T  teacher forced: every op gets the golden input of that op, so each row is the error of ONE op (kernel) alone.
//   C  chained: our output feeds the next op; the rows show the accumulated error up to the logits.
// Two dataflow settings (--glue):
//   0  the kernels as written (BF16 trunk, no fp8 activation round trip, fp32 expert accumulation, fp32 gate/up),
//   1  + the reference's rounding steps around them (fp8 activation quant before every fp8-weight linear and expert GEMM, bf16 gate/up,
//      bf16 per-expert outputs summed in expert order): what an M3 engine has to do to track DeepSeek's code.
// Two expert weight sources (--experts): int4 (the converted ds41-w4 files, the format the kernels read) or fp4 (DeepSeek's own mxfp4
// from src-1017, dequantised exactly: isolates the int4 re-round of DESIGN D4 from the kernel dataflow).
//
// Harness-only ops (no ds41 kernel exists yet; marked in the report): embedding gather, RMSNorm of width 5120/1280/512, the dense GEMMs
// (fp32 accumulate, bf16 out), the grouped wo_a einsum, the head GEMM, the fp8 activation round trip (uses the kernels' own fq_fp8_block).
// Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek reference code and weights MIT, see NOTICE.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "attn_args.hpp"
#include "attn_comp.hpp"
#include "ds41/hc_body.hpp"
#include "ds41/moe_body.hpp"
#include "ds41/router_body.hpp"
#include "ds41_e2e_io.hpp"
#include "xenithium/arch/ds41/loader.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace A = xenithium::ds41::attn;
namespace K = xenithium::kernels::ds41;
namespace kp = xenithium::kernels;
namespace ld = xenithium::arch::ds41;
using namespace e2e;

namespace {

constexpr int kH = 5120, kInter = 2304, kHeads = 64, kQLora = 1280, kOGroups = 8, kOLora = 1024, kV = 129280, kStreams = 4;
constexpr int kGroupIn = kHeads * A::kD / kOGroups;  // 4096

// Last-position logits gate for the chained run. RESULT.md finding 5 proposed 3e-2 (golden noise 1-2%), but torch's own fp32-vs-fp64-accumulation pair
// already differs by 0.149 on p4 decode2 (a router top-6 flip, golden-f64 folder): the chained gate is torch's worst self-noise, 0.16; runs above the
// 3e-2 spec value are counted and printed separately (g_spec_exceed).
constexpr double kLogitsGate = 0.16, kLogitsSpec = 3e-2;
int g_spec_exceed = 0, g_chain_runs = 0;
enum Tier { EXACT, FP32, BF16, FQ, INFO };
double tier_limit(Tier t) {
  switch (t) {
    case EXACT: return 1e-9;
    case FP32: return 1e-4;
    case BF16: return 1e-2;
    case FQ: return 3e-2;
    default: return -1;
  }
}

struct Opts {
  bool teacher = false;
  int glue = 1;
  bool fp4 = false;
  bool attn_only = false;  // teacher mode only: take the golden ffn output instead of running the MoE (attention / selection experiments on long prompts)
  bool idx_ref = false;    // indexer scores as torch computes them: bf16 per-head dot, bf16 relu * weight, bf16 sum (kernel: fp32 throughout)
  bool merge_ref = false;  // attention output in the reference's order: bf16 o, inverse rope (bf16), then fp8 round trip (finding D2)
  bool gated_chain() const { return glue == 1 && fp4 && merge_ref; }
  bool fq = true;  // the reference's fake quant (window KV, compressed KV, indexer, attention output): off = variant fq0
  int tp = 1;
  int nsplit = 0;  // 0 = one split per tile (max 10)
  bool probe_experts = true;
  std::string tag;
};

// ---- small numeric helpers ---------------------------------------------------------------------------------------------------------------
inline float rb(float v) { return A::bfround(v); }
void round_bf(std::vector<float> &v) {
  parfor(static_cast<int64_t>(v.size()) / 4096 + 1, [&](int64_t c) {
    const size_t a = static_cast<size_t>(c) * 4096, b = std::min(v.size(), a + 4096);
    for (size_t i = a; i < b; ++i) v[i] = rb(v[i]);
  });
}
std::vector<uint16_t> to_bf(const std::vector<float> &v) {
  std::vector<uint16_t> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = A::f2bf(v[i]);
  return o;
}
std::vector<float> from_bf(const uint16_t *p, size_t n) {
  std::vector<float> o(n);
  for (size_t i = 0; i < n; ++i) o[i] = A::bf16f(p[i]);
  return o;
}
std::vector<float> bf_to_f32(const uint16_t *p, size_t n) { return from_bf(p, n); }

// y[t][n] = sum_k x[t][k] w[n][k], fp32, 8 interleaved accumulators (fixed order). w bf16 (raw bits) or fp32.
template <int L>
inline float dotL(const float *x, const float *w, int k) {
  float a[L];
  for (int j = 0; j < L; ++j) a[j] = 0.f;
  int i = 0;
  for (; i + L <= k; i += L)
    for (int j = 0; j < L; ++j) a[j] += x[i + j] * w[i + j];
  for (int st = 1; st < L; st *= 2)  // adjacent-pair tree over the lanes: ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))
    for (int j = 0; j + st < L; j += 2 * st) a[j] += a[j + st];
  float s = a[0];
  for (; i < k; ++i) s += x[i] * w[i];
  return s;
}
// accumulation order of the dense GEMMs: 8 interleaved lanes by default; XEN_E2E_GEMM_LANES = 1 / 4 / 8 / 16 / 32 only to measure how much of the chained
// error is plain summation-order noise (the kernels' own bodies keep their documented orders)
inline int gemm_lanes() {
  static const int l = [] {
    const char *e = std::getenv("XEN_E2E_GEMM_LANES");
    return e ? std::atoi(e) : 8;
  }();
  return l;
}
inline float dot8(const float *x, const float *w, int k) {
  switch (gemm_lanes()) {
    case 1: return dotL<1>(x, w, k);
    case 4: return dotL<4>(x, w, k);
    case 16: return dotL<16>(x, w, k);
    case 32: return dotL<32>(x, w, k);
    default: return dotL<8>(x, w, k);
  }
}
void gemm_rows(const std::vector<float> &x, int T, int k, const uint16_t *wbf, const float *wf, int N, std::vector<float> &out) {
  out.assign(static_cast<size_t>(T) * N, 0.f);
  parfor(N, [&](int64_t n) {
    std::vector<float> row(static_cast<size_t>(k));
    if (wbf)
      for (int i = 0; i < k; ++i) row[static_cast<size_t>(i)] = A::bf16f(wbf[static_cast<size_t>(n) * k + i]);
    const float *w = wbf ? row.data() : wf + static_cast<size_t>(n) * k;
    for (int t = 0; t < T; ++t) out[static_cast<size_t>(t) * N + n] = dot8(x.data() + static_cast<size_t>(t) * k, w, k);
  }, 8);
}
// fp8 activation round trip of the reference's linear(): block 32 ue8m0, e4m3 (the kernels' own fq_fp8_block), row by row
void act_quant_rows(std::vector<float> &x, int T, int k) {
  parfor(T, [&](int64_t t) { A::fq_fp8_block(x.data() + static_cast<size_t>(t) * k, k, 32); });
}

// RMSNorm exactly as the prep phases do it (rmsnorm_a / rmsnorm_b of attn_core.hpp: 128 partial sums, fixed order), for any width % 128 == 0.
// XEN_E2E_NORM_PARTS (64 / 128 / 256) only changes the harness norms to measure how much of the chained error is the summation order of the squares.
inline int norm_parts() {
  static const int p = [] {
    const char *e = std::getenv("XEN_E2E_NORM_PARTS");
    return e ? std::atoi(e) : A::kPrepWG;
  }();
  return p;
}
void rmsnorm_rows(const std::vector<float> &x, int T, int n, const uint16_t *w, float eps, std::vector<float> &out) {
  out.assign(static_cast<size_t>(T) * n, 0.f);
  const int parts = norm_parts();
  parfor(T, [&](int64_t t) {
    const float *xr = x.data() + static_cast<size_t>(t) * n;
    float *o = out.data() + static_cast<size_t>(t) * n;
    const int per = n / parts;
    std::vector<float> part(static_cast<size_t>(parts)), row(static_cast<size_t>(n));
    for (int li = 0; li < parts; ++li) {
      float ss = 0.f;
      for (int i = 0; i < per; ++i) {
        const float v = rb(xr[li * per + i]);
        row[static_cast<size_t>(li * per + i)] = v;
        ss += v * v;
      }
      part[static_cast<size_t>(li)] = ss;
    }
    const float r = A::frsqrt(A::sum_partials(part.data(), parts) / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) o[i] = rb(row[static_cast<size_t>(i)] * r * A::bf16f(w[i]));
  });
}

// ---- weights -----------------------------------------------------------------------------------------------------------------------------
struct LW {
  int L = 0, ratio = 0;
  ld::TrunkLayer tl;
  std::vector<float> shared_w1, shared_w3, shared_w2, gate_w;  // fp32 copies of the bf16 shared expert / gate for the kernel bodies
  std::string nm(const std::string &s) const { return "layers." + std::to_string(L) + "." + s; }
  const uint16_t *bf(const std::string &s) const { return static_cast<const uint16_t *>(tl.at(nm(s)).buf.data()); }
  const float *f32(const std::string &s) const { return static_cast<const float *>(tl.at(nm(s)).buf.data()); }
  std::vector<float> vf(const std::string &s) const {
    const auto &t = tl.at(nm(s));
    return from_bf(static_cast<const uint16_t *>(t.buf.data()), static_cast<size_t>(t.numel()));
  }
};

struct PackedExpert {
  std::vector<uint8_t> gu_codes, dn_codes;
  std::vector<uint16_t> gu_scales, dn_scales;
};
struct Fp4Expert {
  std::vector<uint8_t> w1, w3, w2, s1, s3, s2;
};

struct Weights {
  ld::Store store;
  ld::HostAllocator alloc;
  std::unique_ptr<ld::Loader> loader;
  std::unique_ptr<xenithium::model::Checkpoint> src;  // src-1017 (fp4 experts)
  ld::LoadedTensor embed, head, norm;
  std::map<int, std::unique_ptr<LW>> layers;
  std::map<std::pair<int, int>, std::unique_ptr<PackedExpert>> pe;
  std::map<std::pair<int, int>, std::unique_ptr<Fp4Expert>> fe;
  explicit Weights(ld::Store s) : store(std::move(s)) {}
};

std::vector<uint8_t> read_raw(const xenithium::model::Checkpoint &ck, const std::string &name) {
  const auto &ti = ck.at(name);
  std::vector<uint8_t> b(ti.bytes);
  const int fd = ::open(ck.shards()[ti.shard].path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("open " + ck.shards()[ti.shard].path);
  size_t got = 0;
  while (got < b.size()) {
    const ssize_t r = ::pread(fd, b.data() + got, b.size() - got, static_cast<off_t>(ti.offset + got));
    if (r <= 0) throw std::runtime_error("pread " + name);
    got += static_cast<size_t>(r);
  }
  ::close(fd);
  return b;
}

LW &get_layer(Weights &W, int L) {
  auto it = W.layers.find(L);
  if (it != W.layers.end()) return *it->second;
  auto lw = std::make_unique<LW>();
  lw->L = L;
  lw->ratio = W.store.config().compress_ratios[static_cast<size_t>(L)];
  lw->tl = W.loader->load_trunk(L);
  auto conv = [&](const std::string &s, std::vector<float> &dst) {
    const auto &t = lw->tl.at(lw->nm(s));
    dst = from_bf(static_cast<const uint16_t *>(t.buf.data()), static_cast<size_t>(t.numel()));
  };
  conv("ffn.shared_experts.w1.weight", lw->shared_w1);
  conv("ffn.shared_experts.w3.weight", lw->shared_w3);
  conv("ffn.shared_experts.w2.weight", lw->shared_w2);
  conv("ffn.gate.weight", lw->gate_w);
  return *(W.layers[L] = std::move(lw));
}

void ensure_experts(Weights &W, int L, const std::set<int> &need, bool fp4) {
  for (int e : need) {
    if (!fp4) {
      if (W.pe.count({L, e})) continue;
      ld::ExpertBlob eb = W.loader->load_expert(L, e);
      auto p = std::make_unique<PackedExpert>();
      const int H = kH, I = kInter;
      p->gu_codes.resize(static_cast<size_t>(H / 128) * (2 * I / 16) * 1024);
      kp::pack_w4_gptq_cat(eb.gate.qweight, eb.up.qweight, I, 2 * I, H, p->gu_codes.data());
      p->dn_codes.resize(static_cast<size_t>(I / 128) * (H / 16) * 1024);
      kp::pack_w4_gptq(eb.down.qweight, H, I, p->dn_codes.data());
      p->gu_scales.resize(static_cast<size_t>(H / 128) * 2 * I);
      for (int g = 0; g < H / 128; ++g)
        for (int c = 0; c < I; ++c) {
          p->gu_scales[static_cast<size_t>(g) * 2 * I + c] = eb.gate.scales[static_cast<size_t>(g) * I + c];
          p->gu_scales[static_cast<size_t>(g) * 2 * I + I + c] = eb.up.scales[static_cast<size_t>(g) * I + c];
        }
      p->dn_scales.assign(eb.down.scales, eb.down.scales + static_cast<size_t>(I / 128) * H);
      W.pe[{L, e}] = std::move(p);
    } else {
      if (W.fe.count({L, e})) continue;
      auto p = std::make_unique<Fp4Expert>();
      const std::string pre = "layers." + std::to_string(L) + ".ffn.experts." + std::to_string(e) + ".";
      p->w1 = read_raw(*W.src, pre + "w1.weight");
      p->s1 = read_raw(*W.src, pre + "w1.scale");
      p->w3 = read_raw(*W.src, pre + "w3.weight");
      p->s3 = read_raw(*W.src, pre + "w3.scale");
      p->w2 = read_raw(*W.src, pre + "w2.weight");
      p->s2 = read_raw(*W.src, pre + "w2.scale");
      W.fe[{L, e}] = std::move(p);
    }
  }
}

// dot of one fp4 row (two e2m1 per byte, LOW nibble = even k, e8m0 scale per 32) with fp32 x
float dot_fp4(const uint8_t *row, const uint8_t *sc, const float *x, int k) {
  static const float lut[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  float tot = 0.f;
  for (int b = 0; b < k / 32; ++b) {
    float a = 0.f;
    for (int j = 0; j < 16; ++j) {
      const uint8_t v = row[b * 16 + j];
      a += lut[v & 15] * x[b * 32 + 2 * j];
      a += lut[v >> 4] * x[b * 32 + 2 * j + 1];
    }
    tot += a * ld::e8m0_to_f32(sc[b]);
  }
  return tot;
}

// ---- run context: golden file, snapshots -------------------------------------------------------------------------------------------------
struct Run {
  St *g = nullptr;
  Opts o;
  Report *rep = nullptr;
  std::string tag;
  bool has(const std::string &n) const { return g && g->has(n); }
  // compare `v` with golden tensor `name`; teacher mode replaces v by the golden values. returns true when compared.
  bool snap(const std::string &name, std::vector<float> &v, Tier t, bool chain_gate = false, double chain_limit = -1) {
    if (!has(name)) return false;
    if (g->numel(name) != static_cast<int64_t>(v.size())) {
      rep->check(false, tag + " " + name + ": size " + std::to_string(v.size()) + " vs golden " + std::to_string(g->numel(name)));
      return false;
    }
    std::vector<float> gv = g->f32(name);
    const Stat s = compare(v.data(), gv.data(), static_cast<int64_t>(v.size()));
    double limit = -1;
    if (chain_gate) limit = (!o.teacher && o.gated_chain()) ? chain_limit : -1;
    else if (o.teacher && o.glue == 1) limit = tier_limit(t);
    rep->add(tag, name, s, limit);
    if (o.teacher) v = std::move(gv);
    return true;
  }
};

// ---- hyper-connections (kernel bodies hc_body.hpp, decomposed as hc.cpp launches them: 20 splits x 256 items, reduce in item order) ---------
struct HcSet {
  std::vector<float> fn, base;
  float scale[3];
};
void hc_mixes(const std::vector<float> &h /*[n][4][5120]*/, int n, const HcSet &w, const K::HcParams &p, std::vector<float> &coef) {
  coef.assign(static_cast<size_t>(n) * K::kHcCoef, 0.f);
  const int64_t Kf = static_cast<int64_t>(kStreams) * kH;
  const int nsplit = 20, kItems = 256;
  const int64_t chunk = K::hc_chunk(Kf, nsplit);
  parfor(n, [&](int64_t t) {
    const float *x = h.data() + static_cast<size_t>(t) * Kf;
    std::vector<float> partial(static_cast<size_t>(nsplit) * K::kHcPartial);
    std::vector<std::array<float, K::kHcMix>> acc(kItems);
    std::vector<float> ss(kItems);
    for (int sp = 0; sp < nsplit; ++sp) {
      const int64_t k0 = sp * chunk, k1 = std::min<int64_t>(k0 + chunk, Kf);
      for (int lid = 0; lid < kItems; ++lid) {
        acc[static_cast<size_t>(lid)].fill(0.f);
        ss[static_cast<size_t>(lid)] = 0.f;
        K::hc_mix_accum<float>(x, w.fn.data(), Kf, k0, k1, lid, kItems, acc[static_cast<size_t>(lid)].data(), ss[static_cast<size_t>(lid)]);
      }
      float *out = partial.data() + static_cast<size_t>(sp) * K::kHcPartial;
      for (int m = 0; m < K::kHcMix; ++m) {
        float r = 0.f;
        for (int lid = 0; lid < kItems; ++lid) r += acc[static_cast<size_t>(lid)][static_cast<size_t>(m)];
        out[m] = r;
      }
      float r = 0.f;
      for (int lid = 0; lid < kItems; ++lid) r += ss[static_cast<size_t>(lid)];
      out[K::kHcMix] = r;
    }
    K::hc_finish_row(partial.data(), nsplit, Kf, w.base.data(), p, coef.data() + static_cast<size_t>(t) * K::kHcCoef);
  });
}
// pre: coef points at 4 pre weights per row (stride `cstride`); result bf16 [n][5120]
void hc_pre(const std::vector<float> &h, int n, const std::vector<float> &c, int cstride, int coff, std::vector<float> &y) {
  y.assign(static_cast<size_t>(n) * kH, 0.f);
  parfor(n, [&](int64_t t) {
    const float *x = h.data() + static_cast<size_t>(t) * kStreams * kH;
    const float *co = c.data() + static_cast<size_t>(t) * cstride + coff;
    for (int i = 0; i < kH; ++i) y[static_cast<size_t>(t) * kH + i] = rb(K::hc_pre_elem<float>(x, kH, co, i));
  });
}
void hc_post(const std::vector<float> &y, const std::vector<float> &res, int n, const std::vector<float> &coef, std::vector<float> &out) {
  out.assign(static_cast<size_t>(n) * kStreams * kH, 0.f);
  parfor(n, [&](int64_t t) {
    const float *r = res.data() + static_cast<size_t>(t) * kStreams * kH;
    const float *co = coef.data() + static_cast<size_t>(t) * K::kHcCoef;
    float *o = out.data() + static_cast<size_t>(t) * kStreams * kH;
    for (int i = 0; i < kH; ++i)
      for (int hh = 0; hh < kStreams; ++hh) o[hh * kH + i] = rb(K::hc_post_elem<float>(y[static_cast<size_t>(t) * kH + i], r, kH, co, hh, i));
  });
}
void hc_snap(Run &r, const std::string &P, const std::string &suffix, std::vector<float> &coef, int n) {
  std::vector<float> pre(static_cast<size_t>(n) * 4), post(pre.size()), comb(static_cast<size_t>(n) * 16);
  for (int t = 0; t < n; ++t) {
    for (int j = 0; j < 4; ++j) {
      pre[static_cast<size_t>(t) * 4 + j] = coef[static_cast<size_t>(t) * 24 + j];
      post[static_cast<size_t>(t) * 4 + j] = coef[static_cast<size_t>(t) * 24 + 4 + j];
    }
    for (int j = 0; j < 16; ++j) comb[static_cast<size_t>(t) * 16 + j] = coef[static_cast<size_t>(t) * 24 + 8 + j];
  }
  r.snap(P + "/hc_mixes.out.0" + suffix, pre, FP32);
  r.snap(P + "/hc_mixes.out.1" + suffix, post, FP32);
  r.snap(P + "/hc_mixes.out.2" + suffix, comb, FP32);
  for (int t = 0; t < n; ++t) {
    for (int j = 0; j < 4; ++j) {
      coef[static_cast<size_t>(t) * 24 + j] = pre[static_cast<size_t>(t) * 4 + j];
      coef[static_cast<size_t>(t) * 24 + 4 + j] = post[static_cast<size_t>(t) * 4 + j];
    }
    for (int j = 0; j < 16; ++j) coef[static_cast<size_t>(t) * 24 + 8 + j] = comb[static_cast<size_t>(t) * 16 + j];
  }
}

// ---- dense linear (harness op) ---------------------------------------------------------------------------------------------------------------
// bf16 weight [N][k]; fp8-weight linears of the reference round the activation through fp8 first (glue)
std::vector<float> linear_bf(const Run &r, std::vector<float> x, int T, int k, const uint16_t *w, int N, bool fp8_act) {
  if (fp8_act && r.o.glue) act_quant_rows(x, T, k);
  std::vector<float> o;
  gemm_rows(x, T, k, w, nullptr, N, o);
  round_bf(o);
  return o;
}

// ---- per-layer attention state ----------------------------------------------------------------------------------------------------------------
struct LState {
  std::vector<uint16_t> ring = std::vector<uint16_t>(static_cast<size_t>(A::kWindow) * A::kD);
  std::vector<float> st_kv = std::vector<float>(2 * A::kD), st_sc = std::vector<float>(2 * A::kD, A::kNegInf);
  std::vector<uint16_t> pool = std::vector<uint16_t>(1100 * A::kD);
  std::vector<uint16_t> idxk = std::vector<uint16_t>(1100 * A::kIdxDim);
};

struct SelStats {
  double sum_overlap = 0, min_overlap = 1;
  int64_t tokens = 0, identical = 0;
};
SelStats g_sel;  // selection overlap, reported per run

template <class F>
void chunked(int tokens, F &&f) {  // split a token range over the host threads
  const int nt = std::min(tokens, n_threads());
  parfor(nt, [&](int64_t c) {
    const int t0 = static_cast<int>(static_cast<int64_t>(tokens) * c / nt), t1 = static_cast<int>(static_cast<int64_t>(tokens) * (c + 1) / nt);
    if (t1 > t0) f(t0, t1 - t0);
  });
}

std::vector<float> inv_freqs(const ld::Store &st, int ratio) {
  const auto &c = st.config();
  if (ratio == 0) return A::inv_freq_f32(c.rope_dim, c.rope_theta, 0, c.yarn_factor, c.yarn_beta_fast, c.yarn_beta_slow);
  return A::inv_freq_f32(c.rope_dim, c.compress_rope_theta, c.yarn_original_len, c.yarn_factor, c.yarn_beta_fast, c.yarn_beta_slow);
}

// ---- attention block ------------------------------------------------------------------------------------------------------------------------
void attention(Run &r, Weights &W, LW &w, LState &S, const std::vector<float> &x, int n, int64_t pos0, std::vector<float> &out) {
  const auto &cfg = W.store.config();
  const std::string P = "layers." + std::to_string(w.L) + ".attn";
  const float eps = static_cast<float>(cfg.norm_eps);
  const std::vector<float> inv = inv_freqs(W.store, w.ratio);
  std::vector<int64_t> pos(static_cast<size_t>(n));
  for (int t = 0; t < n; ++t) pos[static_cast<size_t>(t)] = pos0 + t;
  // chunked prefill (job 45 sub-6): a prefill chunk that CONTINUES an already-started sequence (pos0 > 0, n > 1) can read neither
  // `lin` (only this chunk's rows) nor the ring as a window (slot order is rotated: fine for ONE decode query, wrong ORDER for a batch).
  // Build the chronological window rows this chunk would have had in a single pass: the last min(pos0, kWindow-1) ring rows (written by
  // earlier chunks; byte-identical to those tokens' `lin` rows) followed by this chunk's own rows. Snapshot BEFORE kv_prep_cpu below:
  // it writes this chunk to ring slot (pos0+1) % kWindow, which is the slot of row pos0-kWindow+1 that the window needs.
  const bool cont = pos0 > 0 && n > 1;
  const int64_t hist = cont ? std::min<int64_t>(pos0, A::kWindow - 1) : 0;
  std::vector<uint16_t> winbuf(static_cast<size_t>(hist + n) * A::kD);
  for (int64_t i = 0; i < hist; ++i)
    std::memcpy(&winbuf[static_cast<size_t>(i) * A::kD], S.ring.data() + ((pos0 - hist + i) % A::kWindow) * A::kD, A::kD * sizeof(uint16_t));

  // q path: wq_a -> q_norm -> wq_b -> rope on the tail of every head
  std::vector<float> a = linear_bf(r, x, n, kH, w.bf("attn.wq_a.weight"), kQLora, true);
  r.snap(P + ".wq_a/out", a, BF16);
  std::vector<float> qr;
  rmsnorm_rows(a, n, kQLora, w.bf("attn.q_norm.weight"), eps, qr);
  r.snap(P + ".q_norm/out", qr, BF16);
  std::vector<float> q = linear_bf(r, qr, n, kQLora, w.bf("attn.wq_b.weight"), kHeads * A::kD, true);
  r.snap(P + ".wq_b/out", q, BF16);
  std::vector<uint16_t> qb = to_bf(q);
  {
    A::QRopeArgs a2;
    a2.tokens = n;
    a2.heads = kHeads;
    a2.q = qb.data();
    a2.pos = pos.data();
    a2.inv = inv.data();
    A::q_rope_cpu(a2);
  }
  q = from_bf(qb.data(), qb.size());
  r.snap(P + "/sparse_attn.q", q, BF16);
  qb = to_bf(q);

  // kv path: wkv -> (norm, rope, fp8 fake quant) = kv_prep kernel, window ring + linear rows
  std::vector<float> kvr = linear_bf(r, x, n, kH, w.bf("attn.wkv.weight"), A::kD, true);
  r.snap(P + ".wkv/out", kvr, BF16);
  std::vector<uint16_t> kvb = to_bf(kvr);
  const std::vector<float> kvnorm = w.vf("attn.kv_norm.weight");
  std::vector<uint16_t> lin(static_cast<size_t>(n) * A::kD);
  {
    A::KvPrepArgs a2;
    a2.tokens = n;
    a2.x = kvb.data();
    a2.norm_w = kvnorm.data();
    a2.eps = eps;
    a2.pos = pos.data();
    a2.inv = inv.data();
    a2.fq_fp8 = r.o.fq;
    a2.ring = S.ring.data();
    a2.ring_tok_stride = 0;
    a2.lin = lin.data();
    a2.lin0 = pos0;
    A::kv_prep_cpu(a2);
  }
  std::vector<float> linf = from_bf(lin.data(), lin.size());
  r.snap(P + "/fakequant_fp8.out", linf, FQ);
  lin = to_bf(linf);
  if (cont) std::memcpy(winbuf.data() + static_cast<size_t>(hist) * A::kD, lin.data(), static_cast<size_t>(n) * A::kD * sizeof(uint16_t));

  // compressor + indexer (ratio 2 layers)
  std::vector<int32_t> ids, nvalid;
  const bool prefill = pos0 == 0;
  if (w.ratio > 0) {
    const std::vector<float> xf = x;  // fp32 path of the compressor: x.float() against fp32 weights
    std::vector<float> wkv_c = w.vf("attn.compressor.wkv.weight"), wg_c = w.vf("attn.compressor.wgate.weight");
    std::vector<float> kvc, sc;
    gemm_rows(xf, n, kH, nullptr, wkv_c.data(), A::kD, kvc);
    gemm_rows(xf, n, kH, nullptr, wg_c.data(), A::kD, sc);
    r.snap(P + ".compressor.wkv/out", kvc, FP32);
    r.snap(P + ".compressor.wgate/out", sc, FP32);
    const std::vector<float> cnorm = w.vf("attn.compressor.norm.weight");
    A::CompressArgs ca;
    ca.ratio = w.ratio;
    ca.pos0 = pos0;
    ca.n = n;
    ca.kv = kvc.data();
    ca.score = sc.data();
    ca.st_kv = S.st_kv.data();
    ca.st_score = S.st_sc.data();
    ca.norm_w = cnorm.data();
    ca.eps = eps;
    ca.inv = inv.data();
    ca.fq_fp4 = r.o.fq;
    ca.pool = S.pool.data();
    const int ng = A::comp_groups(ca);
    const int64_t j0 = A::comp_first_group(ca);
    std::vector<uint16_t> lat(static_cast<size_t>(std::max(ng, 1)) * A::kD);
    ca.latent = lat.data();
    A::compress_cpu(ca);
    A::comp_state_save_cpu(ca);
    if (ng > 0) {
      std::vector<float> latf = from_bf(lat.data(), static_cast<size_t>(ng) * A::kD);
      r.snap(P + ".compressor/out", latf, BF16);
      lat = to_bf(latf);
      std::vector<float> pf = from_bf(S.pool.data() + j0 * A::kD, static_cast<size_t>(ng) * A::kD);
      r.snap(P + "/fakequant_fp4_b16.out", pf, FQ);
      for (size_t i = 0; i < pf.size(); ++i) S.pool[static_cast<size_t>(j0) * A::kD + i] = A::f2bf(pf[i]);
    }
    if (cfg.is_index_source(w.L)) {
      const std::vector<float> knorm = w.vf("attn.indexer.k_norm.weight");
      if (ng > 0) {
        A::IdxKeyArgs ik;
        ik.groups = ng;
        ik.ratio = w.ratio;
        ik.j0 = j0;
        ik.latent = lat.data();
        ik.wk = w.bf("attn.indexer.wk.weight");
        ik.knorm = knorm.data();
        ik.eps = eps;
        ik.inv = inv.data();
        ik.fq_fp4 = r.o.fq;
        ik.index_k = S.idxk.data();
        A::idx_key_cpu(ik);
        std::vector<float> kf = from_bf(S.idxk.data() + j0 * A::kIdxDim, static_cast<size_t>(ng) * A::kIdxDim);
        r.snap(P + ".indexer/fakequant_fp4_b32.out", kf, FQ);
        for (size_t i = 0; i < kf.size(); ++i) S.idxk[static_cast<size_t>(j0) * A::kIdxDim + i] = A::f2bf(kf[i]);
      }
      std::vector<float> iq = linear_bf(r, qr, n, kQLora, w.bf("attn.indexer.wq_b.weight"), A::kIdxHeads * A::kIdxDim, true);
      r.snap(P + ".indexer.wq_b/out", iq, BF16);
      std::vector<uint16_t> iqb = to_bf(iq);
      {
        A::IdxQArgs a2;
        a2.tokens = n;
        a2.q = iqb.data();
        a2.pos = pos.data();
        a2.inv = inv.data();
        a2.fq_fp4 = r.o.fq;
        A::idx_q_cpu(a2);
      }
      iq = from_bf(iqb.data(), iqb.size());
      r.snap(P + ".indexer/fakequant_fp4_b32.out#1", iq, FQ);
      iqb = to_bf(iq);
      std::vector<float> wp = linear_bf(r, x, n, kH, w.bf("attn.indexer.weights_proj.weight"), A::kIdxHeads, false);
      r.snap(P + ".indexer.weights_proj/out", wp, BF16);
      std::vector<uint16_t> wpb = to_bf(wp);
      const int rows = static_cast<int>((pos0 + n) / w.ratio);
      std::vector<int32_t> vis(static_cast<size_t>(n));
      for (int t = 0; t < n; ++t) vis[static_cast<size_t>(t)] = static_cast<int32_t>((pos0 + t + 1) / w.ratio);
      ids.assign(static_cast<size_t>(n) * A::kTopk, -1);
      nvalid.assign(static_cast<size_t>(n), 0);
      if (rows > 0) {
        std::vector<float> score(static_cast<size_t>(n) * rows);
        if (r.o.idx_ref)
          chunked(n, [&](int t0, int cnt) {
            auto S2 = std::make_unique<A::IdxScoreSlm>();
            const float wscale = static_cast<float>(std::pow(static_cast<double>(A::kIdxDim), -0.5) * std::pow(static_cast<double>(A::kIdxHeads), -0.5));
            for (int tt = t0; tt < t0 + cnt; ++tt) {
              for (int li = 0; li < A::kWG; ++li) A::idxs_load(*S2, li, iqb.data() + static_cast<size_t>(tt) * A::kIdxHeads * A::kIdxDim, wpb.data() + static_cast<size_t>(tt) * A::kIdxHeads, wscale);
              for (int rr = 0; rr < rows; ++rr) {
                float v = A::kNegInf;
                if (rr < vis[static_cast<size_t>(tt)]) {
                  const uint16_t *key = S.idxk.data() + static_cast<size_t>(rr) * A::kIdxDim;
                  float acc[A::kIdxHeads];
                  for (int h = 0; h < A::kIdxHeads; ++h) acc[h] = 0.f;
                  for (int d = 0; d < A::kIdxDim; ++d) {
                    const float kd = A::bf16f(key[d]);
                    for (int h = 0; h < A::kIdxHeads; ++h) acc[h] += A::bf16f(S2->q[h * A::kIdxDim + d]) * kd;
                  }
                  float sum = 0.f;
                  for (int h = 0; h < A::kIdxHeads; ++h) {
                    const float dh = rb(acc[h]);
                    sum += rb((dh > 0.f ? dh : 0.f) * S2->w[h]);
                  }
                  v = rb(sum);
                }
                score[static_cast<size_t>(tt) * rows + rr] = v;
              }
            }
          });
        else
        chunked(n, [&](int t0, int cnt) {
          A::IdxScoreArgs sa;
          sa.tokens = cnt;
          sa.q = iqb.data() + static_cast<size_t>(t0) * A::kIdxHeads * A::kIdxDim;
          sa.w = wpb.data() + static_cast<size_t>(t0) * A::kIdxHeads;
          sa.wscale = static_cast<float>(std::pow(static_cast<double>(A::kIdxDim), -0.5) * std::pow(static_cast<double>(A::kIdxHeads), -0.5));
          sa.keys = S.idxk.data();
          sa.keys_tok_stride = 0;
          sa.width = rows;
          sa.visible = vis.data() + t0;
          sa.score = score.data() + static_cast<size_t>(t0) * rows;
          sa.stride = rows;
          A::idx_score_cpu(sa);
        });
        {  // the golden scores are bf16 (reference accumulates in bf16 tensors), ours fp32: information only
          std::vector<float> sg = score;
          const bool had = r.has(P + ".indexer/topk.in");
          const Opts save = r.o;
          r.o.teacher = false;
          if (had) r.snap(P + ".indexer/topk.in", sg, INFO);
          r.o = save;
        }
        chunked(n, [&](int t0, int cnt) {
          A::SelectArgs se;
          se.tokens = cnt;
          se.score = score.data() + static_cast<size_t>(t0) * rows;
          se.stride = rows;
          se.width = rows;
          se.visible = vis.data() + t0;
          se.topk = A::kTopk;
          se.ids = ids.data() + static_cast<size_t>(t0) * A::kTopk;
          se.nvalid = nvalid.data() + t0;
          A::idx_select_cpu(se);
        });
        // selection overlap with the golden (set overlap: the golden's ties are torch order, ours lowest id)
        if (r.has(P + ".indexer/out")) {
          const std::vector<int64_t> gi = r.g->i64(P + ".indexer/out");
          const int gw = static_cast<int>(gi.size() / static_cast<size_t>(n));
          const int64_t offset = prefill ? n : A::kWindow;
          double so = 0, mo = 1;
          int64_t ident = 0;
          for (int t = 0; t < n; ++t) {
            std::set<int64_t> G, O;
            for (int j = 0; j < gw; ++j)
              if (gi[static_cast<size_t>(t) * gw + j] >= 0) G.insert(gi[static_cast<size_t>(t) * gw + j] - offset);
            for (int j = 0; j < A::kTopk; ++j)
              if (ids[static_cast<size_t>(t) * A::kTopk + j] >= 0) O.insert(ids[static_cast<size_t>(t) * A::kTopk + j]);
            int64_t common = 0;
            for (int64_t v : G) common += O.count(v);
            const double ov = G.empty() ? 1.0 : static_cast<double>(common) / static_cast<double>(G.size());
            so += ov;
            mo = std::min(mo, ov);
            ident += (G == O);
          }
          g_sel.sum_overlap += so;
          g_sel.min_overlap = std::min(g_sel.min_overlap, mo);
          g_sel.tokens += n;
          g_sel.identical += ident;
          if (r.o.teacher) {  // golden selection feeds the core
            std::fill(ids.begin(), ids.end(), -1);
            for (int t = 0; t < n; ++t) {
              int c = 0;
              for (int j = 0; j < gw; ++j)
                if (gi[static_cast<size_t>(t) * gw + j] >= 0) ids[static_cast<size_t>(t) * A::kTopk + c++] = static_cast<int32_t>(gi[static_cast<size_t>(t) * gw + j] - offset);
              nvalid[static_cast<size_t>(t)] = c;
            }
          }
        }
      }
    }
  }

  // core attention (+ merge: sink, inverse rope, fp8 fake quant of o)
  const std::vector<float> sink = [&] {
    const auto &t = w.tl.at(w.nm("attn.attn_sink"));
    return std::vector<float>(static_cast<const float *>(t.buf.data()), static_cast<const float *>(t.buf.data()) + t.numel());
  }();
  const int hg = kHeads / A::kHG;
  int maxT = 1;
  for (int t = 0; t < n; ++t) {
    const int64_t p = pos0 + t;
    const int wv = static_cast<int>(std::min<int64_t>(p + 1, A::kWindow));
    const int tiles = (wv + A::kTile - 1) / A::kTile + (nvalid.empty() ? 0 : (nvalid[static_cast<size_t>(t)] + A::kTile - 1) / A::kTile);
    maxT = std::max(maxT, tiles);
  }
  const int nsplit = r.o.nsplit > 0 ? r.o.nsplit : std::min(maxT, A::kMaxSplit);
  auto run_core = [&](bool inv_rope, bool fq_o, std::vector<uint16_t> &o) {
    o.assign(static_cast<size_t>(n) * kHeads * A::kD, 0);
    chunked(n, [&](int t0, int cnt) {
      A::CoreArgs ca;
      ca.tokens = cnt;
      ca.hgroups = hg;
      ca.nsplit = nsplit;
      ca.q = qb.data() + static_cast<size_t>(t0) * kHeads * A::kD;
      ca.pos = pos.data() + t0;
      ca.win_ring = cont ? false : !prefill;
      ca.win = cont ? winbuf.data() : (prefill ? lin.data() : S.ring.data());
      ca.win_tok_stride = 0;
      ca.lin0 = cont ? pos0 - hist : pos0;
      if (w.ratio > 0 && !ids.empty()) {
        ca.pool = S.pool.data();
        ca.pool_tok_stride = 0;
        ca.cid = ids.data() + static_cast<size_t>(t0) * A::kTopk;
        ca.cid_w = A::kTopk;
        ca.ncid = nvalid.data() + t0;
      }
      ca.sink = sink.data();
      ca.inv = inv.data();
      ca.inv_rope = inv_rope;
      ca.fq_o = fq_o && r.o.fq;
      ca.out = o.data() + static_cast<size_t>(t0) * kHeads * A::kD;
      std::vector<float> scratch(A::core_scratch_floats(ca));
      ca.part_o = scratch.data();
      ca.part_m = scratch.data() + static_cast<size_t>(cnt) * hg * nsplit * A::kHG * A::kD;
      ca.part_l = ca.part_m + static_cast<size_t>(cnt) * hg * nsplit * A::kHG;
      A::core_cpu(ca);
    });
  };
  std::vector<uint16_t> ob;
  if (r.o.merge_ref) {
    // reference order: o = bf16 output of the core, inverse rope on the tail rounded to bf16, then the fp8 round trip (act_quant inplace)
    run_core(false, false, ob);
    {
      std::vector<float> o0 = from_bf(ob.data(), ob.size());
      r.snap(P + "/sparse_attn.out", o0, BF16);
      ob = to_bf(o0);
    }
    parfor(static_cast<int64_t>(n) * kHeads, [&](int64_t th) {
      const int t = static_cast<int>(th / kHeads);
      uint16_t *row = ob.data() + static_cast<size_t>(th) * A::kD;
      float v[A::kD];
      for (int i = 0; i < A::kD; ++i) v[i] = A::bf16f(row[i]);
      A::rope_tail<true>(v + A::kD - A::kRope, inv.data(), pos[static_cast<size_t>(t)]);
      for (int i = A::kD - A::kRope; i < A::kD; ++i) v[i] = rb(v[i]);
      if (r.o.fq) A::fq_fp8_block(v, A::kD, 32);
      for (int i = 0; i < A::kD; ++i) row[i] = A::f2bf(v[i]);
    });
  } else {
    if (n <= 64 && r.has(P + "/sparse_attn.out")) {  // the core alone (before the inverse rope / fp8 of o)
      run_core(false, false, ob);
      std::vector<float> o0 = from_bf(ob.data(), ob.size());
      const Opts save = r.o;
      r.o.teacher = false;
      r.snap(P + "/sparse_attn.out", o0, BF16);
      r.o = save;
    }
    run_core(true, true, ob);
  }
  std::vector<float> of = from_bf(ob.data(), ob.size());
  r.snap(P + "/fakequant_fp8.out#1", of, r.o.merge_ref ? FQ : INFO);
  ob = to_bf(of);

  // wo_a (grouped einsum, bf16 weights, no fp8 activation: o already went through the fake quant) then wo_b
  const uint16_t *woa = w.bf("attn.wo_a.weight");
  std::vector<float> oa(static_cast<size_t>(n) * kOGroups * kOLora);
  {
    const std::vector<float> o = of;
    parfor(kOGroups * kOLora, [&](int64_t rr) {
      const int g = static_cast<int>(rr / kOLora);
      std::vector<float> row(kGroupIn);
      for (int i = 0; i < kGroupIn; ++i) row[static_cast<size_t>(i)] = A::bf16f(woa[static_cast<size_t>(rr) * kGroupIn + i]);
      for (int t = 0; t < n; ++t) oa[static_cast<size_t>(t) * kOGroups * kOLora + rr] = rb(dot8(o.data() + static_cast<size_t>(t) * kHeads * A::kD + static_cast<size_t>(g) * kGroupIn, row.data(), kGroupIn));
    }, 4);
  }
  r.snap(P + "/einsum_wo_a", oa, BF16);
  out = linear_bf(r, oa, n, kOGroups * kOLora, w.bf("attn.wo_b.weight"), kH, true);
  r.snap(P + ".wo_b/out", out, BF16);
}

// ---- MoE block --------------------------------------------------------------------------------------------------------------------------
void moe(Run &r, Weights &W, LW &w, const std::vector<float> &x, int n, std::vector<float> &out) {
  const auto &cfg = W.store.config();
  const std::string P = "layers." + std::to_string(w.L) + ".ffn";
  const int topk = cfg.topk;
  K::RouterParams rp;
  rp.n_experts = cfg.n_routed;
  rp.topk = topk;
  rp.route_scale = static_cast<float>(cfg.route_scale);
  rp.gate_temp = 1.f;
  const float limit = static_cast<float>(cfg.swiglu_limit);
  const float *bias = w.f32("ffn.gate.bias");

  // router: logits = fp32 dot (128 items strided, reduced in item order), score = sqrt(softplus), top-6 on score + bias
  std::vector<float> logits(static_cast<size_t>(n) * rp.n_experts), score(logits.size());
  parfor(n, [&](int64_t t) {
    for (int e = 0; e < rp.n_experts; ++e) {
      float lg = 0.f;
      for (int lid = 0; lid < 128; ++lid) lg += K::router_dot(w.gate_w.data() + static_cast<size_t>(e) * kH, x.data() + static_cast<size_t>(t) * kH, kH, lid, 128);
      logits[static_cast<size_t>(t) * rp.n_experts + e] = lg;
    }
  });
  r.snap(P + ".gate/router_logits", logits, FP32);
  for (size_t i = 0; i < logits.size(); ++i) score[i] = K::router_score(logits[i], rp.gate_temp);
  {
    std::vector<float> sb(score.size());
    for (size_t i = 0; i < sb.size(); ++i) sb[i] = score[i] + bias[i % static_cast<size_t>(rp.n_experts)];
    const Opts save = r.o;
    r.o.teacher = false;
    r.snap(P + ".gate/topk.in", sb, FP32);
    r.o = save;
  }
  std::vector<int> idx(static_cast<size_t>(n) * topk);
  std::vector<float> wt(idx.size());
  parfor(n, [&](int64_t t) { K::router_select_row(score.data() + static_cast<size_t>(t) * rp.n_experts, bias, rp, idx.data() + static_cast<size_t>(t) * topk, wt.data() + static_cast<size_t>(t) * topk); });
  if (r.has(P + ".gate/out.1") && r.has(P + ".gate/out.0")) {
    const std::vector<int64_t> gi = r.g->i64(P + ".gate/out.1");
    std::vector<float> gw = r.g->f32(P + ".gate/out.0");
    int same = 0;
    double wmax = 0;
    for (int t = 0; t < n; ++t) {
      std::set<int> a, b;
      for (int j = 0; j < topk; ++j) {
        a.insert(idx[static_cast<size_t>(t) * topk + j]);
        b.insert(static_cast<int>(gi[static_cast<size_t>(t) * topk + j]));
      }
      same += (a == b);
      if (a == b)
        for (int j = 0; j < topk; ++j)
          for (int j2 = 0; j2 < topk; ++j2)
            if (idx[static_cast<size_t>(t) * topk + j] == static_cast<int>(gi[static_cast<size_t>(t) * topk + j2]))
              wmax = std::max(wmax, static_cast<double>(std::fabs(wt[static_cast<size_t>(t) * topk + j] - gw[static_cast<size_t>(t) * topk + j2])));
    }
    Stat s;
    s.n = n;
    s.max_abs = wmax;
    s.rel_l2 = 1.0 - static_cast<double>(same) / n;  // fraction of tokens whose top-6 SET differs
    r.rep->add(r.tag, P + ".gate/top6_set_mismatch_fraction", s, (r.o.glue == 1 && r.o.teacher) ? 0.02 : -1);
    if (r.o.teacher)
      for (size_t i = 0; i < idx.size(); ++i) {
        idx[i] = static_cast<int>(gi[i]);
        wt[i] = gw[i];
      }
  }

  // experts needed
  std::set<int> need;
  for (int e : idx) need.insert(e);
  ensure_experts(W, w.L, need, r.o.fp4);

  // input of the experts: fp8 round trip of x (reference linear() on fp8/fp4 weights) in glue mode
  std::vector<float> xq = x;
  if (r.o.glue) act_quant_rows(xq, n, kH);

  const int tp = r.o.tp, nc = kInter / tp;
  std::vector<float> y(static_cast<size_t>(n) * kH, 0.f);
  // per (token, pick) expert outputs (fp32 sum over slices, before any bf16 rounding)
  std::vector<float> part(static_cast<size_t>(n) * topk * kH);
  parfor(n, [&](int64_t t) {
    const float *xt = xq.data() + static_cast<size_t>(t) * kH;
    for (int j = 0; j < topk; ++j) {
      const int e = idx[static_cast<size_t>(t) * topk + j];
      const float wgt = wt[static_cast<size_t>(t) * topk + j];
      float *po = part.data() + (static_cast<size_t>(t) * topk + j) * kH;
      std::fill(po, po + kH, 0.f);
      if (!r.o.fp4) {
        const PackedExpert &E = *W.pe.at({w.L, e});
        std::vector<float> act(static_cast<size_t>(nc));
        for (int sl = 0; sl < tp; ++sl) {
          const int c0 = sl * nc;
          for (int c = 0; c < nc; ++c) {
            const int col = c0 + c;
            float g = 0.f, u = 0.f;
            for (int ks = 0; ks < 8; ++ks) {  // the kernel's 8 k-splits, summed in order
              g += K::w4_col_groups(E.gu_codes.data(), E.gu_scales.data(), 2 * kInter, col, ks, 8, kH / 128, xt, 0);
              u += K::w4_col_groups(E.gu_codes.data(), E.gu_scales.data(), 2 * kInter, kInter + col, ks, 8, kH / 128, xt, 0);
            }
            if (r.o.glue) {
              g = rb(g);
              u = rb(u);
            }
            act[static_cast<size_t>(c)] = K::swiglu_clamped(g, u, limit, wgt);
          }
          if (r.o.glue) {
            for (auto &v : act) v = rb(v);
            A::fq_fp8_block(act.data(), nc, 32);
          }
          const int g0 = c0 / 128, g1 = g0 + nc / 128;
          for (int d = 0; d < kH; ++d) po[d] += K::w4_col_groups(E.dn_codes.data(), E.dn_scales.data(), kH, d, g0, 1, g1, act.data(), g0);
        }
      } else {
        const Fp4Expert &E = *W.fe.at({w.L, e});
        std::vector<float> act(kInter);
        for (int c = 0; c < kInter; ++c) {
          float g = dot_fp4(E.w1.data() + static_cast<size_t>(c) * (kH / 2), E.s1.data() + static_cast<size_t>(c) * (kH / 32), xt, kH);
          float u = dot_fp4(E.w3.data() + static_cast<size_t>(c) * (kH / 2), E.s3.data() + static_cast<size_t>(c) * (kH / 32), xt, kH);
          if (r.o.glue) {
            g = rb(g);
            u = rb(u);
          }
          act[static_cast<size_t>(c)] = K::swiglu_clamped(g, u, limit, wgt);
        }
        if (r.o.glue) {
          for (auto &v : act) v = rb(v);
          A::fq_fp8_block(act.data(), kInter, 32);
        }
        for (int d = 0; d < kH; ++d) po[d] = dot_fp4(E.w2.data() + static_cast<size_t>(d) * (kInter / 2), E.s2.data() + static_cast<size_t>(d) * (kInter / 32), act.data(), kInter);
      }
    }
  });

  // per-expert probe against the golden (teacher mode, detail files only): rows of golden experts.E/out in token order
  if (r.o.probe_experts && r.o.teacher) {
    double sd = 0, sb2 = 0, mx = 0;
    int64_t cnt = 0, nex = 0;
    for (int e : need) {
      const std::string nm = P + ".experts." + std::to_string(e) + "/out";
      if (!r.has(nm)) continue;
      const std::vector<float> gv = r.g->f32(nm);
      int row = 0;
      for (int t = 0; t < n; ++t)
        for (int j = 0; j < topk; ++j)
          if (idx[static_cast<size_t>(t) * topk + j] == e) {
            const float *po = part.data() + (static_cast<size_t>(t) * topk + j) * kH;
            for (int d = 0; d < kH; ++d) {
              const double a = rb(po[d]), b = gv[static_cast<size_t>(row) * kH + d];
              sd += (a - b) * (a - b);
              sb2 += b * b;
              mx = std::max(mx, std::fabs(a - b));
            }
            ++row;
            ++cnt;
          }
      ++nex;
    }
    if (cnt > 0) {
      Stat s;
      s.n = cnt * kH;
      s.max_abs = mx;
      s.rel_l2 = std::sqrt(sd / sb2);
      s.cosine = 1;
      r.rep->add(r.tag, P + ".experts.*/out [" + std::to_string(nex) + " experts, " + std::to_string(cnt) + " rows]", s, -1);
    }
  }

  // combine: kernel dataflow = fp32 sum over the picks in pick order; glue (reference) = bf16 per-expert outputs summed in expert-id order
  parfor(n, [&](int64_t t) {
    std::vector<int> order(static_cast<size_t>(topk));
    for (int j = 0; j < topk; ++j) order[static_cast<size_t>(j)] = j;
    if (r.o.glue) std::sort(order.begin(), order.end(), [&](int a, int b) { return idx[static_cast<size_t>(t) * topk + a] < idx[static_cast<size_t>(t) * topk + b]; });
    float *yt = y.data() + static_cast<size_t>(t) * kH;
    for (int d = 0; d < kH; ++d) {
      float a = 0.f;
      for (int j : order) {
        const float v = part[(static_cast<size_t>(t) * topk + j) * kH + d];
        a += r.o.glue ? rb(v) : v;
      }
      yt[d] = a;
    }
  });

  // shared expert (bf16 weights, no gate): kernel bodies dense_dot with 128 items reduced in order; slices summed
  std::vector<float> sh(static_cast<size_t>(n) * kH, 0.f);
  parfor(n, [&](int64_t t) {
    const float *xt = xq.data() + static_cast<size_t>(t) * kH;
    std::vector<float> sact(static_cast<size_t>(nc));
    float *so = sh.data() + static_cast<size_t>(t) * kH;
    for (int sl = 0; sl < tp; ++sl) {
      const int c0 = sl * nc;
      for (int c = 0; c < nc; ++c) {
        float g = 0.f, u = 0.f;
        for (int lid = 0; lid < 128; ++lid) {
          g += K::dense_dot(w.shared_w1.data() + static_cast<size_t>(c0 + c) * kH, xt, 0, kH, lid, 128);
          u += K::dense_dot(w.shared_w3.data() + static_cast<size_t>(c0 + c) * kH, xt, 0, kH, lid, 128);
        }
        if (r.o.glue) {
          g = rb(g);
          u = rb(u);
        }
        sact[static_cast<size_t>(c)] = K::swiglu_clamped(g, u, limit, 1.f);
      }
      if (r.o.glue) {
        for (auto &v : sact) v = rb(v);
        A::fq_fp8_block(sact.data(), nc, 32);
      }
      for (int d = 0; d < kH; ++d) {
        float rr = 0.f;
        for (int lid = 0; lid < 128; ++lid) rr += K::dense_dot(w.shared_w2.data() + static_cast<size_t>(d) * kInter, sact.data(), c0, nc, lid, 128);
        so[d] += rr;
      }
    }
  });
  {
    std::vector<float> shr = sh;
    if (r.o.glue) round_bf(shr);
    r.snap(P + ".shared_experts/out", shr, BF16);
    if (r.o.teacher) sh = shr;
    else if (r.o.glue) sh = shr;
  }
  out.assign(y.size(), 0.f);
  for (size_t i = 0; i < y.size(); ++i) out[i] = rb(y[i] + sh[i]);
  r.snap(P + "/out", out, r.o.fp4 ? BF16 : INFO);
}

// ---- one layer ---------------------------------------------------------------------------------------------------------------------------
void layer_forward(Run &r, Weights &W, LW &w, LState &S, std::vector<float> &h, std::vector<float> &pre_mix, int n, int64_t pos0) {
  const auto &cfg = W.store.config();
  const std::string P = "layers." + std::to_string(w.L);
  const float eps = static_cast<float>(cfg.norm_eps);
  if (r.has(P + "/in_h")) r.snap(P + "/in_h", h, EXACT);
  if (r.has(P + "/in_pre_mix")) r.snap(P + "/in_pre_mix", pre_mix, EXACT);
  K::HcParams hp;
  hp.iters = cfg.hc_iters;
  hp.eps = static_cast<float>(cfg.hc_eps);
  hp.norm_eps = eps;
  auto load_hc = [&](const std::string &kind) {
    HcSet s;
    const auto &fn = w.tl.at(w.nm("hc_" + kind + "_fn"));
    s.fn.assign(static_cast<const float *>(fn.buf.data()), static_cast<const float *>(fn.buf.data()) + fn.numel());
    s.base.assign(w.f32("hc_" + kind + "_base"), w.f32("hc_" + kind + "_base") + 24);
    for (int i = 0; i < 3; ++i) s.scale[i] = w.f32("hc_" + kind + "_scale")[i];
    return s;
  };
  const HcSet ha = load_hc("attn"), hf = load_hc("ffn");
  K::HcParams pa = hp, pf = hp;
  for (int i = 0; i < 3; ++i) {
    pa.scale[i] = ha.scale[i];
    pf.scale[i] = hf.scale[i];
  }

  // --- attention sub-block
  std::vector<float> ca;
  hc_mixes(h, n, ha, pa, ca);
  hc_snap(r, P, "", ca, n);
  std::vector<float> x;
  hc_pre(h, n, pre_mix, 4, 0, x);
  r.snap(P + "/hc_pre.out", x, BF16);
  std::vector<float> xn;
  rmsnorm_rows(x, n, kH, w.bf("attn_norm.weight"), eps, xn);
  r.snap(P + ".attn_norm/out", xn, BF16);
  std::vector<float> ao;
  attention(r, W, w, S, xn, n, pos0, ao);
  r.snap(P + ".attn/out", ao, BF16);
  std::vector<float> h1;
  hc_post(ao, h, n, ca, h1);
  r.snap(P + "/hc_post.out", h1, BF16);

  // --- ffn sub-block
  std::vector<float> cf;
  hc_mixes(h1, n, hf, pf, cf);
  hc_snap(r, P, "#1", cf, n);
  std::vector<float> x2;
  hc_pre(h1, n, ca, 24, 0, x2);  // the ffn input collapses with the attention's pre mix
  r.snap(P + "/hc_pre.out#1", x2, BF16);
  std::vector<float> xn2;
  rmsnorm_rows(x2, n, kH, w.bf("ffn_norm.weight"), eps, xn2);
  r.snap(P + ".ffn_norm/out", xn2, BF16);
  std::vector<float> fo;
  if (r.o.attn_only && r.o.teacher && r.has(P + ".ffn/out")) fo = r.g->f32(P + ".ffn/out");
  else moe(r, W, w, xn2, n, fo);
  std::vector<float> h2;
  hc_post(fo, h1, n, cf, h2);
  r.snap(P + "/hc_post.out#1", h2, BF16);
  std::vector<float> npm(static_cast<size_t>(n) * 4);
  for (int t = 0; t < n; ++t)
    for (int j = 0; j < 4; ++j) npm[static_cast<size_t>(t) * 4 + j] = cf[static_cast<size_t>(t) * 24 + j];
  // layer boundary rows (the chained gates): rel_l2 limits from RESULT.md finding 5
  {
    std::vector<float> o = h2;
    // short prompts: RESULT.md finding 5 (5e-3 / 3e-2). Long prompt (> 256 tokens): the floor of an independent implementation is higher; measured on pL with four
  // summation-order variants of our own chain 6.2e-3 .. 7.4e-3 (layer 0) and 3.2e-2 .. 3.3e-2 (layer 2), torch fp32-vs-fp64 1.6e-3 / 2.1e-2: limits 1e-2 / 4e-2.
    const bool longp = n > 256;
    r.snap(P + "/out_h", o, FQ, true, w.L == 0 ? (longp ? 1e-2 : 5e-3) : (longp ? 4e-2 : 3e-2));
    h = std::move(o);
  }
  std::vector<float> o2 = npm;
  r.snap(P + "/out_pre_mix", o2, FP32);
  pre_mix = std::move(o2);
}

// ---- logits comparison -----------------------------------------------------------------------------------------------------------------
std::vector<int> topk_idx(const float *v, int n, int k) {
  std::vector<int> id(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) id[static_cast<size_t>(i)] = i;
  std::partial_sort(id.begin(), id.begin() + k, id.end(), [&](int a, int b) { return v[a] != v[b] ? v[a] > v[b] : a < b; });
  id.resize(static_cast<size_t>(k));
  return id;
}
struct LogitSum {
  int pos = 0, top1_match = 0, top5_same_set = 0, top5_same_order = 0;
  double worst_cos = 1, mean_cos = 0, max_abs = 0, mean_abs = 0, worst_rel = 0, mean_rel = 0, last_cos = 1, last_rel = 0;
  std::vector<std::string> flips;
};

LogitSum compare_logits(Run &r, const std::string &tag, const float *ours, const float *gold, int npos, bool last_only_gate) {
  LogitSum ls;
  ls.pos = npos;
  for (int p = 0; p < npos; ++p) {
    const float *a = ours + static_cast<size_t>(p) * kV, *b = gold + static_cast<size_t>(p) * kV;
    const Stat s = compare(a, b, kV);
    ls.worst_cos = std::min(ls.worst_cos, s.cosine);
    ls.mean_cos += s.cosine / npos;
    ls.max_abs = std::max(ls.max_abs, s.max_abs);
    ls.mean_abs += s.mean_abs / npos;
    ls.worst_rel = std::max(ls.worst_rel, s.rel_l2);
    ls.mean_rel += s.rel_l2 / npos;
    const std::vector<int> ta = topk_idx(a, kV, 5), tb = topk_idx(b, kV, 5);
    ls.top1_match += ta[0] == tb[0];
    std::set<int> sa(ta.begin(), ta.end()), sb(tb.begin(), tb.end());
    ls.top5_same_set += (sa == sb);
    ls.top5_same_order += (ta == tb);
    if (ta[0] != tb[0]) {
      char buf[160];
      std::snprintf(buf, sizeof buf, "pos %d: ours %d (%.3f) vs golden %d (%.3f), golden margin %.3f", p, ta[0], a[ta[0]], tb[0], b[tb[0]], b[tb[0]] - b[tb[1]]);
      ls.flips.push_back(buf);
    }
    if (p == npos - 1) {
      ls.last_cos = s.cosine;
      ls.last_rel = s.rel_l2;
    }
    if (p == npos - 1) r.rep->add(r.tag, tag + "[last pos]", s, (r.o.gated_chain() && last_only_gate) ? kLogitsGate : -1);
  }
  if (npos > 1) {
    Stat s = compare(ours, gold, static_cast<int64_t>(npos) * kV);
    r.rep->add(r.tag, tag + "[all " + std::to_string(npos) + " pos]", s, -1);
  }
  return ls;
}

}  // namespace

// =============================================================================================================================================
struct PromptResult {
  std::string tag;
  std::vector<LogitSum> logits;
  std::vector<std::string> lines;
};

// job 45 sub-6: the ds41_chunked_prefill test compiles this file as a library (its own main drives the scenarios).
#ifndef XEN_DS41_E2E_LIB
int main(int argc, char **argv) {
  std::string data = std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/octoserver-tests/xenithium-upgrades/xen-ds41-data";
  std::string outdir = "/tmp/ds41-e2e-out";
  std::vector<std::string> prompts = {"p0"}, runs = {"prefill"}, modes = {"C"}, glues = {"1"}, experts = {"int4"};
  std::string variant = "fq1";
  std::vector<std::string> merges = {"ref"};
  int tp = 1, nsplit = 0;
  bool probe = true, idx_ref = false, attn_only = false;
  auto split = [](const std::string &s) {
    std::vector<std::string> o;
    size_t a = 0;
    while (a <= s.size()) {
      const size_t b = s.find(',', a);
      o.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
      if (b == std::string::npos) break;
      a = b + 1;
    }
    return o;
  };
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--data") data = val();
    else if (a == "--out") outdir = val();
    else if (a == "--prompts") prompts = split(val());
    else if (a == "--runs") runs = split(val());  // prefill, decode (= prefill_part + 3 decode steps)
    else if (a == "--modes") modes = split(val());  // T, C
    else if (a == "--glue") glues = split(val());
    else if (a == "--experts") experts = split(val());
    else if (a == "--variant") variant = val();
    else if (a == "--merge") merges = split(val());  // ref | kernel
    else if (a == "--tp") tp = std::atoi(val().c_str());
    else if (a == "--nsplit") nsplit = std::atoi(val().c_str());
    else if (a == "--idx-score") idx_ref = val() == "ref";  // ref | kernel
    else if (a == "--attn-only") attn_only = true;
    else if (a == "--no-probe") probe = false;
    else if (a == "--help") {
      std::printf("ds41_e2e [--data DIR] [--out DIR] [--prompts p0,p1,..,pL] [--runs prefill,decode] [--modes T,C] [--glue 0,1] [--experts int4,fp4] [--merge ref,kernel] [--idx-score ref|kernel] [--attn-only] [--variant fq1|fq0] [--tp 1|6] [--nsplit N]\n");
      return 0;
    }
  }
  ::system(("mkdir -p '" + outdir + "'").c_str());
  Report rep;
  std::printf("ds41-e2e: host only (no device). threads=%d data=%s variant=%s\n", n_threads(), data.c_str(), variant.c_str());

  // ---- weights
  ld::LoadOptions lo;
  lo.verify_sha = false;  // the loader test hashes everything; this run is about the numbers
  Weights W(ld::Store::open({data + "/m1", data + "/m2"}));
  W.loader = std::make_unique<ld::Loader>(W.store, W.alloc, lo);
  const auto &cfg = W.store.config();
  std::printf("config: hidden %d heads %d topk %d ratios[0,2]=%d,%d window %d norm_eps %g\n", cfg.hidden, cfg.heads, cfg.topk, cfg.compress_ratios[0], cfg.compress_ratios[2], cfg.window, cfg.norm_eps);
  rep.check(cfg.hidden == kH && cfg.heads == kHeads && cfg.moe_inter == kInter && cfg.vocab == kV, "config shapes match the harness constants");
  W.embed = W.loader->load("embed.weight");
  W.head = W.loader->load("head.weight");
  W.norm = W.loader->load("norm.weight");
  const bool need_fp4 = std::find(experts.begin(), experts.end(), "fp4") != experts.end();
  if (need_fp4) {
    const char *h = std::getenv("HOME");
    W.src = std::make_unique<xenithium::model::Checkpoint>(xenithium::model::Checkpoint::open(std::string(h ? h : "") + "/models-deepseek/src-1017", false));
  }
  const uint16_t *emb = static_cast<const uint16_t *>(W.embed.buf.data());
  const uint16_t *headw = static_cast<const uint16_t *>(W.head.buf.data());
  const uint16_t *normw = static_cast<const uint16_t *>(W.norm.buf.data());
  const int layers[2] = {0, 2};
  for (int L : layers) get_layer(W, L);

  std::vector<std::string> summary;
  for (const std::string &pr : prompts) {
    // golden files of this prompt
    auto open_g = [&](const std::string &f) { return St::open(data + "/golden/" + variant + "/" + pr + "/" + f + ".safetensors"); };
    for (const std::string &run : runs) {
      for (const std::string &mode : modes)
        for (const std::string &gl : glues)
          for (const std::string &ex : experts)
           for (const std::string &mg : merges) {
            Opts o;
            o.merge_ref = mg == "ref";
            o.teacher = mode == "T";
            o.glue = std::atoi(gl.c_str());
            o.fp4 = ex == "fp4";
            o.fq = variant != "fq0";
            o.tp = tp;
            o.nsplit = nsplit;
            o.probe_experts = probe;
            o.idx_ref = idx_ref;
            o.attn_only = attn_only;
            // sequence of (golden file, tokens)
            std::vector<std::string> files;
            if (run == "prefill") files = {"prefill"};
            else files = {"prefill_part", "decode0", "decode1", "decode2"};
            if (run != "prefill" && pr == "pL") continue;  // pL has the prefill only
            LState S[2];
            int64_t pos0 = 0;
            for (const std::string &fn : files) {
              St g = open_g(fn);
              Run r;
              r.g = &g;
              r.o = o;
              r.rep = &rep;
              r.tag = pr + "/" + fn + "/" + mode + "/g" + gl + "/" + ex + "/m" + mg + (idx_ref ? "/ixref" : "") + (attn_only ? "/ao" : "") + (variant == "fq0" ? "/fq0" : "");
              const std::vector<int64_t> ids = g.i64("embed/ids");
              const int n = static_cast<int>(ids.size());
              const auto t0 = std::chrono::steady_clock::now();
              std::vector<float> eo(static_cast<size_t>(n) * kH);
              for (int t = 0; t < n; ++t)
                for (int i = 0; i < kH; ++i) eo[static_cast<size_t>(t) * kH + i] = A::bf16f(emb[static_cast<size_t>(ids[static_cast<size_t>(t)]) * kH + i]);
              r.snap("embed/out", eo, EXACT);
              std::vector<float> h(static_cast<size_t>(n) * kStreams * kH);
              for (int t = 0; t < n; ++t)
                for (int s = 0; s < kStreams; ++s) std::copy(eo.begin() + static_cast<size_t>(t) * kH, eo.begin() + static_cast<size_t>(t + 1) * kH, h.begin() + (static_cast<size_t>(t) * kStreams + s) * kH);
              std::vector<float> pre(static_cast<size_t>(n) * 4, 0.f);
              for (int t = 0; t < n; ++t) pre[static_cast<size_t>(t) * 4] = 1.f;
              g_sel = SelStats();
              for (int li = 0; li < 2; ++li) layer_forward(r, W, get_layer(W, layers[li]), S[li], h, pre, n, pos0);
              // head: hc_pre with the last pre mix, final norm, fp32 logits (last position or all, as the golden has them)
              std::vector<float> fh;
              hc_pre(h, n, pre, 4, 0, fh);
              r.snap("final/hc_pre", fh, BF16);
              std::vector<float> fnorm;
              rmsnorm_rows(fh, n, kH, normw, static_cast<float>(cfg.norm_eps), fnorm);
              r.snap("final/norm", fnorm, BF16);
              const int64_t gl_n = g.numel("final/logits");
              const int npos = static_cast<int>(gl_n / kV);
              std::vector<float> lg(static_cast<size_t>(npos) * kV);
              {
                std::vector<float> xin(static_cast<size_t>(npos) * kH);
                std::copy(fnorm.end() - static_cast<long>(npos) * kH, fnorm.end(), xin.begin());
                std::vector<float> hw;
                gemm_rows(xin, npos, kH, headw, nullptr, kV, lg);
              }
              const std::vector<float> gold = g.f32("final/logits");
              const LogitSum ls = compare_logits(r, "final/logits", lg.data(), gold.data(), npos, true);
              // dump the last position for the independent python check
              {
                const std::string path = outdir + "/logits-" + pr + "-" + fn + "-" + mode + "-g" + gl + "-" + ex + "-m" + mg + (variant == "fq0" ? "-fq0" : "") + ".f32";
                FILE *f = std::fopen(path.c_str(), "wb");
                if (f) {
                  std::fwrite(lg.data() + static_cast<size_t>(npos - 1) * kV, 4, kV, f);
                  std::fclose(f);
                }
              }
              const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
              char line[512];
              std::snprintf(line, sizeof line,
                            "%-40s n=%-4d logits: top1 %d/%d  top5-set %d/%d  top5-order %d/%d  last-pos cos %.6f rel_l2 %.4f  worst-pos cos %.6f  max_abs %.3f mean_abs %.4f  argmax(last) %s  select-overlap %s  %.0fs",
                            r.tag.c_str(), n, ls.top1_match, ls.pos, ls.top5_same_set, ls.pos, ls.top5_same_order, ls.pos, ls.last_cos, ls.last_rel, ls.worst_cos, ls.max_abs, ls.mean_abs,
                            (!ls.flips.empty() && ls.flips.back().rfind("pos " + std::to_string(npos - 1) + ":", 0) == 0) ? "DIFFERS" : "same",
                            g_sel.tokens ? (std::to_string(g_sel.sum_overlap / g_sel.tokens) + " (min " + std::to_string(g_sel.min_overlap) + ", identical " + std::to_string(g_sel.identical) + "/" + std::to_string(g_sel.tokens) + ")").c_str() : "n/a",
                            secs);
              std::printf("%s\n", line);
              for (const auto &f : ls.flips) std::printf("    flip %s\n", f.c_str());
              summary.push_back(line);
              if (r.o.gated_chain() && !r.o.teacher) {
                ++g_chain_runs;
                g_spec_exceed += ls.last_rel > kLogitsSpec;
              }
              if (g_sel.tokens && r.o.gated_chain() && !r.o.teacher) rep.check(g_sel.sum_overlap / g_sel.tokens >= 0.99, r.tag + " indexer top-512 set overlap >= 0.99");
              std::fflush(stdout);
              pos0 += n;
            }
          }
    }
  }
  rep.write_tsv(outdir + "/e2e-report.tsv");
  // console digest: the worst rows per tag for the gated ones, and all failures
  std::printf("\n== gated rows that failed ==\n");
  int shown = 0;
  for (const auto &r : rep.rows)
    if (r.limit >= 0 && !r.pass) {
      std::printf("FAIL %-34s %-52s rel_l2 %.3e (limit %.0e) max_abs %.3e cos %.8f\n", r.tag.c_str(), r.name.c_str(), r.s.rel_l2, r.limit, r.s.max_abs, r.s.cosine);
      ++shown;
    }
  if (!shown) std::printf("(none)\n");
  for (const auto &n : rep.notes) std::printf("%s\n", n.c_str());
  if (g_chain_runs) std::printf("chained gated runs: %d, of which last-position logits rel_l2 above the 3e-2 spec value: %d (gate %.2f = torch fp32-vs-fp64 self-noise worst)\n", g_chain_runs, g_spec_exceed, kLogitsGate);
  std::printf("ds41-e2e: %d passed, %d failed (report: %s/e2e-report.tsv)\n", rep.pass, rep.fail, outdir.c_str());
  return rep.fail ? 1 : 0;
}
#endif  // XEN_DS41_E2E_LIB
