// Xenithium · ds41 moe, golden test (host only, never opens a device): DeepSeek's own mxfp4 experts, repacked byte for byte into the XF4 tiles
// (E2M1 nibbles, e8m0 byte per 32 k), run through the kernel bodies in the kernels' work decomposition (moe_body.hpp: xf4_col_groups with 8
// k-splits for gate/up, 18 groups for down, swiglu_clamped_ref, bf16 expert output, ascending-expert-id sum, bf16 shared expert), against
// the torch golden: every routed expert's output (817 probes per golden file), the shared expert and the whole FFN output.
// The same run with ref_round off (the first-draft fp32 dataflow) is printed for contrast.
// Build: tests/ds41_moe_build.sh. Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek reference code and weights MIT.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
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
#include "ds41/moe_body.hpp"
#include "ds41_e2e_io.hpp"
#include "xenithium/arch/ds41/loader.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace A = xenithium::ds41::attn;
namespace K = xenithium::kernels::ds41;
namespace ld = xenithium::arch::ds41;
using namespace e2e;

namespace {
constexpr int kH = 5120, kInter = 2304, kTopk = 6, kSplits = 8;
constexpr float kLimit = 10.f;
int g_pass = 0, g_fail = 0;
#define CHECK(c, ...)                                      \
  do {                                                     \
    if (c) ++g_pass;                                       \
    else {                                                 \
      ++g_fail;                                            \
      std::printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c); \
      std::printf(__VA_ARGS__);                            \
      std::printf("\n");                                   \
    }                                                      \
  } while (0)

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

// row-major fp4 [n][k/2] (low nibble = even k) + e8m0 [n][k/32]  ->  XF4 tiles [k/128][n/16][1024] + scales8 [k/32][n].
// col0 = first column of this matrix inside the packed one (gate | up concatenated along n), n_total = columns of the packed matrix.
void pack_xf4(const std::vector<uint8_t> &w, const std::vector<uint8_t> &s, int n, int k, int col0, int n_total, std::vector<uint8_t> &codes, std::vector<uint8_t> &s8) {
  const int ntile = n_total / 16;
  for (int c = 0; c < n; ++c) {
    const int col = col0 + c, tile = col / 16, lane = col % 16;
    for (int kx = 0; kx < k; kx += 2) {
      const uint8_t b = w[static_cast<size_t>(c) * (k / 2) + kx / 2];
      const int g = kx / 128, kg = kx % 128;
      uint8_t &dst = codes[(static_cast<size_t>(g) * ntile + tile) * 1024 + static_cast<size_t>(kg / 2) * 16 + lane];
      dst = b;  // low nibble = k even (kg even), high nibble = kg + 1: the source packing is already the tile packing
    }
    for (int b = 0; b < k / 32; ++b) s8[static_cast<size_t>(b) * n_total + col] = s[static_cast<size_t>(c) * (k / 32) + b];
  }
}

struct Xf4Expert {
  std::vector<uint8_t> gu_codes, dn_codes, gu_s8, dn_s8;
};
struct Shared {
  std::vector<float> w1, w3, w2;  // bf16-exact floats, [inter][hidden] / [hidden][inter]
};

std::unique_ptr<Xf4Expert> load_expert(const xenithium::model::Checkpoint &ck, int L, int e) {
  auto p = std::make_unique<Xf4Expert>();
  const std::string pre = "layers." + std::to_string(L) + ".ffn.experts." + std::to_string(e) + ".";
  p->gu_codes.assign(static_cast<size_t>(kH / 128) * (2 * kInter / 16) * 1024, 0);
  p->gu_s8.assign(static_cast<size_t>(kH / 32) * 2 * kInter, 0);
  p->dn_codes.assign(static_cast<size_t>(kInter / 128) * (kH / 16) * 1024, 0);
  p->dn_s8.assign(static_cast<size_t>(kInter / 32) * kH, 0);
  pack_xf4(read_raw(ck, pre + "w1.weight"), read_raw(ck, pre + "w1.scale"), kInter, kH, 0, 2 * kInter, p->gu_codes, p->gu_s8);
  pack_xf4(read_raw(ck, pre + "w3.weight"), read_raw(ck, pre + "w3.scale"), kInter, kH, kInter, 2 * kInter, p->gu_codes, p->gu_s8);
  pack_xf4(read_raw(ck, pre + "w2.weight"), read_raw(ck, pre + "w2.scale"), kH, kInter, 0, kH, p->dn_codes, p->dn_s8);
  return p;
}

std::vector<float> load_fp8(const xenithium::model::Checkpoint &ck, const std::string &name, int n, int k) {
  const std::vector<uint8_t> w = read_raw(ck, name + ".weight"), s = read_raw(ck, name + ".scale");
  int block = 0;
  for (int b : {128, 32})
    if (s.size() == static_cast<size_t>((n + b - 1) / b) * static_cast<size_t>((k + b - 1) / b)) { block = b; break; }
  if (!block) throw std::runtime_error("unknown fp8 scale layout of " + name);
  std::vector<float> o(static_cast<size_t>(n) * k);
  ld::dequant_fp8_block(w.data(), s.data(), n, k, block, o.data());
  return o;
}

// ---- the kernels' work decomposition on the host ----------------------------------------------------------------------------------------------
// moe_gate_up for one pick: x (fp8 round trip of the bf16 input) -> act[inter] (bf16-rounded fp32; fp8 quantised afterwards like forward.cpp)
void kernel_gate_up(const Xf4Expert &E, const float *x, float wgt, bool ref_round, float *act) {
  for (int c = 0; c < kInter; ++c) {
    float g = 0.f, u = 0.f;
    for (int ks = 0; ks < kSplits; ++ks) {  // the SLM sum over the 8 k-splits, in order
      g += K::xf4_col_groups(E.gu_codes.data(), E.gu_s8.data(), 2 * kInter, c, ks, kSplits, kH / 128, x, 0);
      u += K::xf4_col_groups(E.gu_codes.data(), E.gu_s8.data(), 2 * kInter, kInter + c, ks, kSplits, kH / 128, x, 0);
    }
    act[c] = ref_round ? K::swiglu_clamped_ref(g, u, kLimit, wgt) : K::swiglu_clamped(g, u, kLimit, wgt);
  }
  for (int c = 0; c < kInter; c += 32) {  // forward.cpp: ops::fq_fp8_rows_f32 (bf16 round, then the fp8 block-32 round trip) before w2
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = A::bfround(act[c + i]);
    A::fq_fp8_block(t, 32, 32);
    for (int i = 0; i < 32; ++i) act[c + i] = t[i];
  }
}
// one pick of moe_down (before the combine)
void kernel_down(const Xf4Expert &E, const float *act, float *out) {
  for (int d = 0; d < kH; ++d) out[d] = K::xf4_col_groups(E.dn_codes.data(), E.dn_s8.data(), kH, d, 0, 1, kInter / 128, act, 0);
}

void shared_expert(const Shared &S, const float *x, bool ref_round, float *out) {
  std::vector<float> sact(kInter);
  for (int c = 0; c < kInter; ++c) {
    float g = 0.f, u = 0.f;
    for (int lid = 0; lid < 128; ++lid) {
      g += K::dense_dot(S.w1.data() + static_cast<size_t>(c) * kH, x, 0, kH, lid, 128);
      u += K::dense_dot(S.w3.data() + static_cast<size_t>(c) * kH, x, 0, kH, lid, 128);
    }
    sact[c] = ref_round ? K::swiglu_clamped_ref(g, u, kLimit, 1.f) : K::swiglu_clamped(g, u, kLimit, 1.f);
  }
  for (int c = 0; c < kInter; c += 32) {
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = A::bfround(sact[c + i]);
    A::fq_fp8_block(t, 32, 32);
    for (int i = 0; i < 32; ++i) sact[c + i] = t[i];
  }
  for (int d = 0; d < kH; ++d) {
    float r = 0.f;
    for (int lid = 0; lid < 128; ++lid) r += K::dense_dot(S.w2.data() + static_cast<size_t>(d) * kInter, sact.data(), 0, kInter, lid, 128);
    out[d] = ref_round ? K::bf16_round(r) : r;
  }
}

struct Agg {
  double sd = 0, sb = 0;
  int64_t n = 0, n_diff = 0;
  double max_abs = 0;
  void add(const float *a, const float *b, int64_t k) {  // a = ours, b = golden
    for (int64_t i = 0; i < k; ++i) {
      const double d = static_cast<double>(a[i]) - b[i];
      sd += d * d;
      sb += static_cast<double>(b[i]) * b[i];
      max_abs = std::max(max_abs, std::fabs(d));
      n_diff += a[i] != b[i];
    }
    n += k;
  }
  double rel() const { return sb > 0 ? std::sqrt(sd / sb) : 0; }
  double diff_frac() const { return n ? static_cast<double>(n_diff) / static_cast<double>(n) : 0; }
};

std::vector<std::string> split(const std::string &s) {
  std::vector<std::string> o;
  size_t a = 0;
  while (a <= s.size()) {
    const size_t b = s.find(',', a);
    if (b != a) o.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
    if (b == std::string::npos) break;
    a = b + 1;
  }
  return o;
}

// ---- unit checks that need no data -------------------------------------------------------------------------------------------------------------
void unit_checks() {
  // bf16_round = round to nearest even
  CHECK(K::bf16_round(1.0f) == 1.0f, "1");
  CHECK(K::bf16_round(1.00390625f) == 1.0f, "tie to even (down)");        // 1 + 2^-8 is half way between 1 and 1 + 2^-7: even is 1
  CHECK(K::bf16_round(1.01171875f) == 1.015625f, "tie to even (up)");    // 1 + 3 * 2^-8: even neighbour is 1 + 2^-6
  CHECK(K::bf16_round(-3.3895314e38f) == -3.3895314e38f, "large exact");
  CHECK(std::isnan(K::bf16_round(std::nanf(""))), "nan");
  CHECK(std::isinf(K::bf16_round(INFINITY)), "inf");
  // e8m0 / e2m1 value tables vs the loader's
  for (int b = 0; b < 255; ++b) CHECK(K::e8m0_value(static_cast<uint8_t>(b)) == ld::e8m0_to_f32(static_cast<uint8_t>(b)), "e8m0 %d", b);
  CHECK(std::isnan(K::e8m0_value(255)), "e8m0 nan");
  for (int c = 0; c < 16; ++c) CHECK(K::e2m1_value(static_cast<unsigned>(c)) == ld::e2m1_to_f32(static_cast<uint8_t>(c)), "e2m1 %d", c);
}
}  // namespace

int main(int argc, char **argv) {
  const char *h = std::getenv("HOME");
  const std::string home = h ? h : "";
  std::string data = home + "/octoserver-tests/xenithium-upgrades/xen-ds41-data", src = home + "/models-deepseek/src-1017", variant = "fq1";
  std::vector<std::string> prompts = {"p0"}, files = {"prefill"}, layers = {"0", "2"};
  int max_tokens = 16;
  bool contrast = true;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--data") data = val();
    else if (a == "--src") src = val();
    else if (a == "--prompts") prompts = split(val());
    else if (a == "--files") files = split(val());
    else if (a == "--layers") layers = split(val());
    else if (a == "--max-tokens") max_tokens = std::atoi(val().c_str());
    else if (a == "--variant") variant = val();
    else if (a == "--no-contrast") contrast = false;
    else { std::printf("ds41_moe_gold [--data DIR] [--src DIR] [--prompts p0,..] [--files prefill,decode0,..] [--layers 0,2] [--max-tokens N] [--no-contrast]\n"); return 2; }
  }
  unit_checks();
  std::printf("ds41-moe-gold: unit checks %d passed, %d failed\n", g_pass, g_fail);
  auto ck = std::make_unique<xenithium::model::Checkpoint>(xenithium::model::Checkpoint::open(src, false));

  for (const std::string &Ls : layers) {
    const int L = std::atoi(Ls.c_str());
    const std::string P = "layers." + Ls + ".ffn";
    Shared S;
    S.w1 = load_fp8(*ck, P + ".shared_experts.w1", kInter, kH);
    S.w3 = load_fp8(*ck, P + ".shared_experts.w3", kInter, kH);
    S.w2 = load_fp8(*ck, P + ".shared_experts.w2", kH, kInter);
    std::map<int, std::unique_ptr<Xf4Expert>> cache;
    for (const std::string &pr : prompts)
      for (const std::string &f : files) {
        St g = St::open(data + "/golden/" + variant + "/" + pr + "/" + f + ".safetensors");
        const std::vector<int64_t> gi = g.i64(P + ".gate/out.1");
        const std::vector<float> gw = g.f32(P + ".gate/out.0"), xin = g.f32(P + ".shared_experts/in0"), gsh = g.f32(P + ".shared_experts/out"), gffn = g.f32(P + "/out");
        const int n = std::min<int>(static_cast<int>(gi.size()) / kTopk, max_tokens);
        // experts of the first n tokens
        std::set<int> need;
        for (int t = 0; t < n; ++t)
          for (int j = 0; j < kTopk; ++j) need.insert(static_cast<int>(gi[static_cast<size_t>(t) * kTopk + j]));
        for (int e : need)
          if (!cache.count(e)) cache[e] = load_expert(*ck, L, e);
        // fp8 round trip of the inputs (reference linear(): act_quant before every fp8 / fp4 GEMM)
        std::vector<float> xq(xin.begin(), xin.begin() + static_cast<size_t>(n) * kH);
        for (int t = 0; t < n; ++t) A::fq_fp8_block(xq.data() + static_cast<size_t>(t) * kH, kH, 32);
        // per (token, pick) expert output before any rounding, for both modes
        for (int mode = 0; mode < (contrast ? 2 : 1); ++mode) {
          const bool ref = mode == 0;
          std::vector<float> part(static_cast<size_t>(n) * kTopk * kH), shr(static_cast<size_t>(n) * kH);
          parfor(static_cast<int64_t>(n) * kTopk, [&](int64_t tj) {
            const int t = static_cast<int>(tj / kTopk);
            const Xf4Expert &E = *cache.at(static_cast<int>(gi[static_cast<size_t>(tj)]));
            std::vector<float> act(kInter);
            kernel_gate_up(E, xq.data() + static_cast<size_t>(t) * kH, gw[static_cast<size_t>(tj)], ref, act.data());
            kernel_down(E, act.data(), part.data() + static_cast<size_t>(tj) * kH);
          });
          parfor(n, [&](int64_t t) { shared_expert(S, xq.data() + static_cast<size_t>(t) * kH, ref, shr.data() + static_cast<size_t>(t) * kH); });
          // combine as moe_down does (ref: bf16 per expert, ascending expert id; else pick order)
          std::vector<float> y(static_cast<size_t>(n) * kH), out(y.size());
          for (int t = 0; t < n; ++t) {
            int ord[kTopk];
            for (int j = 0; j < kTopk; ++j) ord[j] = j;
            if (ref) std::sort(ord, ord + kTopk, [&](int a, int b) { return gi[static_cast<size_t>(t) * kTopk + a] < gi[static_cast<size_t>(t) * kTopk + b]; });
            for (int d = 0; d < kH; ++d) {
              float a = 0.f;
              for (int j : ord) {
                const float v = part[(static_cast<size_t>(t) * kTopk + j) * kH + d];
                a += ref ? K::bf16_round(v) : v;
              }
              y[static_cast<size_t>(t) * kH + d] = a;
              out[static_cast<size_t>(t) * kH + d] = K::bf16_round(a + shr[static_cast<size_t>(t) * kH + d]);  // forward.cpp: shared_down adds, then round_bf16_f32
            }
          }
          // per-expert probes vs the golden experts.E/out (token order)
          Agg ex, sh, ffn;
          for (int e : need) {
            const std::string nm = P + ".experts." + std::to_string(e) + "/out";
            if (!g.has(nm)) continue;
            const std::vector<float> go = g.f32(nm);
            int row = 0;
            for (int t = 0; t < n; ++t)
              for (int j = 0; j < kTopk; ++j)
                if (gi[static_cast<size_t>(t) * kTopk + j] == e) {
                  if (static_cast<size_t>(row + 1) * kH <= go.size()) {
                    std::vector<float> r(kH);
                    for (int d = 0; d < kH; ++d) r[d] = K::bf16_round(part[(static_cast<size_t>(t) * kTopk + j) * kH + d]);
                    ex.add(r.data(), go.data() + static_cast<size_t>(row) * kH, kH);
                  }
                  ++row;
                }
          }
          sh.add(shr.data(), gsh.data(), static_cast<int64_t>(n) * kH);
          ffn.add(out.data(), gffn.data(), static_cast<int64_t>(n) * kH);
          std::printf("ds41-moe-gold: L%d %s/%s %-18s experts rel_l2 %.3g (%.2f%% of bf16 values differ, %lld)  shared %.3g (%.2f%%)  ffn/out %.3g (%.2f%%) max_abs %.3g  [%d tokens]\n", L, pr.c_str(), f.c_str(),
                      ref ? "ref_round" : "first-draft fp32", ex.rel(), 100 * ex.diff_frac(), static_cast<long long>(ex.n_diff), sh.rel(), 100 * sh.diff_frac(), ffn.rel(), 100 * ffn.diff_frac(), ffn.max_abs, n);
          if (ref) {
            bool probes = false;  // the long prompt's golden has no per-expert probes (only the small files do)
            for (int e : need) probes = probes || g.has(P + ".experts." + std::to_string(e) + "/out");
            CHECK(ex.n > 0 || !probes, "no expert probes compared");
            CHECK(ex.rel() < 5e-3, "L%d %s/%s experts rel_l2 %g", L, pr.c_str(), f.c_str(), ex.rel());
            CHECK(sh.rel() < 5e-3, "L%d %s/%s shared rel_l2 %g", L, pr.c_str(), f.c_str(), sh.rel());
            CHECK(ffn.rel() < 5e-3, "L%d %s/%s ffn rel_l2 %g", L, pr.c_str(), f.c_str(), ffn.rel());
          }
        }
      }
  }
  std::printf("ds41-moe-gold: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
