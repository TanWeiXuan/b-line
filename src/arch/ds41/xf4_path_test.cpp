// Xenithium · ds41 XF4 path test (c220 m6, host only, never opens a device): the WHOLE host side of the fp4 expert path, end to end.
//   converter output (experts-xf4-LNN.safetensors, a byte copy of src-1017)  ->  Store  ->  Loader::load_expert_xf4  ->  DeviceWeights::upload_experts
//   (ExpertFmt::xf4, HostAllocator: the slot bytes and pointer tables exactly as the card would get them)  ->  the kernels' work decomposition
//   (moe_body.hpp bodies, tables read through ExpertSet::table, as moe.cpp does)  ->  the torch golden.
// Checks: (1) tile + scale bytes of sampled experts decode to exactly dequant_mxfp4 of src-1017 (independent of the converter and the repack);
//         (2) per-expert outputs, shared expert (bf16 trunk from the Store) and whole FFN output vs the golden, teacher style (golden gate ids / weights /
//         inputs). --experts int4 runs the same pipeline on the converted w4g128 files for contrast.
// Build: tests/ds41_xf4_build.sh. Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek reference code and weights MIT.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "attn_args.hpp"
#include "device_weights.hpp"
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
#define CHECK(c, ...)                                         \
  do {                                                        \
    if (c) ++g_pass;                                          \
    else {                                                    \
      ++g_fail;                                               \
      std::printf("FAIL %s:%d %s  ", __FILE__, __LINE__, #c); \
      std::printf(__VA_ARGS__);                               \
      std::printf("\n");                                      \
    }                                                         \
  } while (0)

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

struct Agg {
  double sd = 0, sb = 0;
  int64_t n = 0, n_diff = 0;
  double max_abs = 0;
  void add(const float *a, const float *b, int64_t k) {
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

// ---- the kernels' work decomposition on host, reading what upload_experts built ---------------------------------------------------------
struct Tbl {
  const ld::ExpertSet *es;
  bool xf4;
  float gu(int e, int col, int ks, const float *x) const {  // one column of the gate|up matrix, k-split ks of kSplits (moe_gate_up)
    const int i = e;
    return xf4 ? K::xf4_col_groups(es->table.gu_codes[i], es->table.gu_s8[i], 2 * kInter, col, ks, kSplits, kH / 128, x, 0)
               : K::w4_col_groups(es->table.gu_codes[i], es->table.gu_scales[i], 2 * kInter, col, ks, kSplits, kH / 128, x, 0);
  }
  float dn(int e, int col, const float *act) const {  // moe_down: one column, all 18 groups
    return xf4 ? K::xf4_col_groups(es->table.dn_codes[e], es->table.dn_s8[e], kH, col, 0, 1, kInter / 128, act, 0)
               : K::w4_col_groups(es->table.dn_codes[e], es->table.dn_scales[e], kH, col, 0, 1, kInter / 128, act, 0);
  }
};
void kernel_gate_up(const Tbl &T, int e, const float *x, float wgt, float *act) {
  for (int c = 0; c < kInter; ++c) {
    float g = 0.f, u = 0.f;
    for (int ks = 0; ks < kSplits; ++ks) {
      g += T.gu(e, c, ks, x);
      u += T.gu(e, kInter + c, ks, x);
    }
    act[c] = K::swiglu_clamped_ref(g, u, kLimit, wgt);
  }
  for (int c = 0; c < kInter; c += 32) {  // forward.cpp: fq_fp8_rows_f32 (bf16 round, then the fp8 block-32 round trip) before w2
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = A::bfround(act[c + i]);
    A::fq_fp8_block(t, 32, 32);
    for (int i = 0; i < 32; ++i) act[c + i] = t[i];
  }
}
void shared_expert(const std::vector<float> &w1, const std::vector<float> &w3, const std::vector<float> &w2, const float *x, float *out) {
  std::vector<float> sact(kInter);
  for (int c = 0; c < kInter; ++c) {
    float g = 0.f, u = 0.f;
    for (int lid = 0; lid < 128; ++lid) {
      g += K::dense_dot(w1.data() + static_cast<size_t>(c) * kH, x, 0, kH, lid, 128);
      u += K::dense_dot(w3.data() + static_cast<size_t>(c) * kH, x, 0, kH, lid, 128);
    }
    sact[c] = K::swiglu_clamped_ref(g, u, kLimit, 1.f);
  }
  for (int c = 0; c < kInter; c += 32) {
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = A::bfround(sact[c + i]);
    A::fq_fp8_block(t, 32, 32);
    for (int i = 0; i < 32; ++i) sact[c + i] = t[i];
  }
  for (int d = 0; d < kH; ++d) {
    float r = 0.f;
    for (int lid = 0; lid < 128; ++lid) r += K::dense_dot(w2.data() + static_cast<size_t>(d) * kInter, sact.data(), 0, kInter, lid, 128);
    out[d] = K::bf16_round(r);
  }
}
std::vector<float> bf16_floats(const uint16_t *p, size_t n) {
  std::vector<float> f(n);
  for (size_t i = 0; i < n; ++i) f[i] = ld::bf16_to_f32(p[i]);
  return f;
}

// (1) the slot decodes to exactly DeepSeek's weights: tiles [k/128][n/16][1024] byte (kg/2)*16+lane, e8m0 [k/32][n]
void check_slot_vs_source(const ld::ExpertSet &es, const xenithium::model::Checkpoint &src, int L, int e) {
  const int i = e - es.first;
  const char *wn[3] = {"w1", "w3", "w2"};
  for (int p = 0; p < 3; ++p) {
    const bool down = p == 2;
    const int n = down ? kH : kInter, k = down ? kInter : kH, ntot = down ? kH : 2 * kInter, col0 = p == 1 ? kInter : 0;
    const std::string nm = "layers." + std::to_string(L) + ".ffn.experts." + std::to_string(e) + "." + wn[p];
    const auto &tw = src.at(nm + ".weight"), &ts = src.at(nm + ".scale");
    std::vector<uint8_t> w(tw.bytes), s(ts.bytes);
    {
      FILE *f = std::fopen(src.shards()[tw.shard].path.c_str(), "rb");
      std::fseek(f, static_cast<long>(tw.offset), SEEK_SET);
      CHECK(std::fread(w.data(), 1, w.size(), f) == w.size(), "read %s", nm.c_str());
      std::fclose(f);
      f = std::fopen(src.shards()[ts.shard].path.c_str(), "rb");
      std::fseek(f, static_cast<long>(ts.offset), SEEK_SET);
      CHECK(std::fread(s.data(), 1, s.size(), f) == s.size(), "read scale %s", nm.c_str());
      std::fclose(f);
    }
    std::vector<float> ref(static_cast<size_t>(n) * k);
    ld::dequant_mxfp4(w.data(), s.data(), n, k, ref.data());
    const uint8_t *codes = down ? es.table.dn_codes[i] : es.table.gu_codes[i];
    const uint8_t *s8 = down ? es.table.dn_s8[i] : es.table.gu_s8[i];
    int64_t bad = 0;
    for (int c = 0; c < n; ++c) {
      const int col = col0 + c, tile = col / 16, lane = col % 16, ntile = ntot / 16;
      for (int kx = 0; kx < k; kx += 2) {
        const uint8_t b = codes[(static_cast<size_t>(kx / 128) * ntile + tile) * 1024 + static_cast<size_t>((kx % 128) / 2) * 16 + lane];
        const float sc = ld::e8m0_to_f32(s8[static_cast<size_t>(kx / 32) * ntot + col]);
        const float v0 = ld::e2m1_to_f32(b & 15) * sc, v1 = ld::e2m1_to_f32(b >> 4) * sc;
        bad += (v0 != ref[static_cast<size_t>(c) * k + kx]) + (v1 != ref[static_cast<size_t>(c) * k + kx + 1]);
      }
    }
    CHECK(bad == 0, "L%d expert %d %s: %lld of %d values differ from dequant_mxfp4(src-1017)", L, e, wn[p], static_cast<long long>(bad), n * k);
  }
}
}  // namespace

int main(int argc, char **argv) {
  const char *h = std::getenv("HOME");
  const std::string home = h ? h : "";
  const std::string base = home + "/octoserver-tests/xenithium-upgrades/";
  std::string data = base + "xen-ds41-data", xf4dir = base + "xen-ds41-data-xf4", src = home + "/models-deepseek/src-1017", variant = "fq1", fmt = "xf4";
  std::vector<std::string> prompts = {"p0"}, files = {"prefill"}, layers = {"0", "2"};
  int max_tokens = 16, spot = 6;
  bool verify_sha = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--data") data = val();
    else if (a == "--xf4-dir") xf4dir = val();
    else if (a == "--src") src = val();
    else if (a == "--experts") fmt = val();
    else if (a == "--prompts") prompts = split(val());
    else if (a == "--files") files = split(val());
    else if (a == "--layers") layers = split(val());
    else if (a == "--max-tokens") max_tokens = std::atoi(val().c_str());
    else if (a == "--spot") spot = std::atoi(val().c_str());
    else if (a == "--variant") variant = val();
    else if (a == "--verify-sha") verify_sha = true;
    else { std::printf("ds41_xf4_path [--experts xf4|int4] [--data DIR] [--xf4-dir DIR] [--src DIR] [--prompts p0,..] [--files prefill,decode0,..] [--layers 0,2] [--max-tokens N] [--spot N] [--verify-sha]\n"); return 2; }
  }
  ld::ExpertFmt ef;
  if (!ld::parse_expert_fmt(fmt, ef)) { std::printf("--experts xf4|int4\n"); return 2; }
  const bool xf4 = ef == ld::ExpertFmt::xf4;
  std::vector<std::string> dirs = {data + "/m1", data + "/m2"};
  if (xf4) dirs.push_back(xf4dir);
  const ld::Store store = ld::Store::open(dirs);
  std::unique_ptr<xenithium::model::Checkpoint> ck;
  if (xf4) ck = std::make_unique<xenithium::model::Checkpoint>(xenithium::model::Checkpoint::open(src, false));
  ld::HostAllocator host;
  ld::UploadOptions uo;
  uo.experts = ef;
  uo.threads = 16;
  uo.verify_sha = verify_sha;
  ld::DeviceWeights dw(store, host, uo);
  std::printf("ds41-xf4-path: experts %s, dirs %s%s\n", fmt.c_str(), dirs.back().c_str(), verify_sha ? ", sha256 verified on load" : "");

  // misuse refused with a clear message
  if (xf4) {
    ld::UploadOptions bad;
    bad.experts = ld::ExpertFmt::xf4;
    ld::Store only_m1 = ld::Store::open({data + "/m1"});
    ld::DeviceWeights dwb(only_m1, host, bad);
    bool threw = false;
    try { dwb.upload_experts(0, 0, 1); } catch (const std::exception &e) { threw = std::string(e.what()).find("no experts-xf4 file") != std::string::npos; }
    CHECK(threw, "xf4 without the xf4 directory must be refused");
  }

  for (const std::string &Ls : layers) {
    const int L = std::atoi(Ls.c_str());
    const std::string P = "layers." + Ls + ".ffn";
    std::printf("layer %d: upload_experts (384 experts, %s) ...\n", L, fmt.c_str());
    std::fflush(stdout);
    const ld::ExpertSet es = dw.upload_experts(L, 0, 384);
    CHECK(es.fmt == ef, "set format");
    const ld::ExpertSlot want = ld::ExpertSlot::make(5120, 2304, ef);
    CHECK(es.slot.bytes == want.bytes, "slot bytes");
    if (xf4) {
      CHECK(es.table.gu_s8 && es.table.dn_s8 && !es.table.gu_scales && !es.table.dn_scales, "xf4 table carries s8 pointers only");
      for (int s = 0; s < spot; ++s) check_slot_vs_source(es, *ck, L, (s * 61 + 7 * L) % 384);
      check_slot_vs_source(es, *ck, L, 383);
    } else {
      CHECK(es.table.gu_scales && !es.table.gu_s8, "int4 table carries fp16 scale pointers only");
    }
    const ld::LayerWeights lw = dw.upload_layer(L);
    const std::vector<float> sw1 = bf16_floats(lw.sh_w1, static_cast<size_t>(kInter) * kH), sw3 = bf16_floats(lw.sh_w3, static_cast<size_t>(kInter) * kH),
                             sw2 = bf16_floats(lw.sh_w2, static_cast<size_t>(kH) * kInter);
    const Tbl T{&es, xf4};
    for (const std::string &pr : prompts)
      for (const std::string &f : files) {
        St g = St::open(data + "/golden/" + variant + "/" + pr + "/" + f + ".safetensors");
        const std::vector<int64_t> gi = g.i64(P + ".gate/out.1");
        const std::vector<float> gw = g.f32(P + ".gate/out.0"), xin = g.f32(P + ".shared_experts/in0"), gsh = g.f32(P + ".shared_experts/out"), gffn = g.f32(P + "/out");
        const int n = std::min<int>(static_cast<int>(gi.size()) / kTopk, max_tokens);
        std::set<int> need;
        for (int t = 0; t < n; ++t)
          for (int j = 0; j < kTopk; ++j) need.insert(static_cast<int>(gi[static_cast<size_t>(t) * kTopk + j]));
        std::vector<float> xq(xin.begin(), xin.begin() + static_cast<size_t>(n) * kH);
        for (int t = 0; t < n; ++t) A::fq_fp8_block(xq.data() + static_cast<size_t>(t) * kH, kH, 32);
        std::vector<float> part(static_cast<size_t>(n) * kTopk * kH), shr(static_cast<size_t>(n) * kH);
        parfor(static_cast<int64_t>(n) * kTopk, [&](int64_t tj) {
          const int t = static_cast<int>(tj / kTopk), e = static_cast<int>(gi[static_cast<size_t>(tj)]);
          std::vector<float> act(kInter);
          kernel_gate_up(T, e, xq.data() + static_cast<size_t>(t) * kH, gw[static_cast<size_t>(tj)], act.data());
          for (int d = 0; d < kH; ++d) part[static_cast<size_t>(tj) * kH + d] = T.dn(e, d, act.data());
        });
        parfor(n, [&](int64_t t) { shared_expert(sw1, sw3, sw2, xq.data() + static_cast<size_t>(t) * kH, shr.data() + static_cast<size_t>(t) * kH); });
        std::vector<float> out(static_cast<size_t>(n) * kH);
        for (int t = 0; t < n; ++t) {
          int ord[kTopk];
          for (int j = 0; j < kTopk; ++j) ord[j] = j;
          std::sort(ord, ord + kTopk, [&](int a, int b) { return gi[static_cast<size_t>(t) * kTopk + a] < gi[static_cast<size_t>(t) * kTopk + b]; });
          for (int d = 0; d < kH; ++d) {
            float a = 0.f;
            for (int j : ord) a += K::bf16_round(part[(static_cast<size_t>(t) * kTopk + j) * kH + d]);
            out[static_cast<size_t>(t) * kH + d] = K::bf16_round(a + shr[static_cast<size_t>(t) * kH + d]);
          }
        }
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
        std::printf("ds41-xf4-path: L%d %s/%s %s experts rel_l2 %.3g (%.2f%% of bf16 values differ)  shared %.3g  ffn/out %.3g (%.2f%%) max_abs %.3g  [%d tokens]\n", L, pr.c_str(), f.c_str(), fmt.c_str(), ex.rel(),
                    100 * ex.diff_frac(), sh.rel(), ffn.rel(), 100 * ffn.diff_frac(), ffn.max_abs, n);
        if (xf4) {
          CHECK(ex.rel() < 5e-3, "L%d %s/%s experts rel_l2 %g", L, pr.c_str(), f.c_str(), ex.rel());
          CHECK(sh.rel() < 5e-3, "L%d %s/%s shared rel_l2 %g", L, pr.c_str(), f.c_str(), sh.rel());
          CHECK(ffn.rel() < 5e-3, "L%d %s/%s ffn rel_l2 %g", L, pr.c_str(), f.c_str(), ffn.rel());
        }
      }
  }
  std::printf("ds41-xf4-path: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
