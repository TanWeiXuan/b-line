// c784: one-card microbench + bit-identity check of the re-scheduled exact IQ routed-expert kernels (iq_fast.hpp) against c701 mr<8,LUT> (iq_mr.hpp).
// TP4 slice shapes as c741: gate/up 576 cols x hidden 5120 (IQ1_XS), down 1280 cols x inter 2304 (IQ1_XS or IQ2_XXS per expert), 256 distinct (cold) experts.
// usage: ZE_AFFINITY_MASK=<n> c784_iq_fast_bench [ident|bench]   (ident: identity cells only; no timing)
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <regex>
#include <fstream>
#include <map>
#include <functional>
#include <type_traits>
#include <vector>
#include "moe_iq.hpp"
#include "iq_mr.hpp"
#include "iq_fast.hpp"
#include "iq_pf_exact.hpp"
namespace sy = sycl;

template <class KN> size_t spill_of(sy::queue &q) {
  auto id = sy::get_kernel_id<KN>();
  auto bnd = sy::get_kernel_bundle<sy::bundle_state::executable>(q.get_context(), {q.get_device()}, {id});
  return bnd.get_kernel(id).template get_info<sy::ext::intel::info::kernel_device_specific::spill_memory_size>(q.get_device());
}

// ---- ablations of the NB=1, NC=1 gate/up kernel (NOT exact; timing only): which part of the iteration costs the time? ----
//  bit0: LUT gathers replaced by a synthesised value, bit1: x loads replaced, bit2: header loads (qs/qh/nibble/d) replaced, bit3: fp mul/add replaced by one xor per weight
template <int ABL> class C784AblK;
template <int ABL>
inline sycl::event gu_abl(sycl::queue &q, int R, int topk, int hidden, int inter, const uint16_t *x, const int *idx, const c676::IqTable &t, float *act, const float *lut1) {
  using namespace c784;
  const int nblk = hidden / 256, np = R * topk, colgroups = inter / 8;
  const int64_t rowb = row_pitch(iqd::kIq1xs, nblk);
  const size_t nwgs = static_cast<size_t>(np) * colgroups;
  return q.parallel_for<C784AblK<ABL>>(sycl::nd_range<1>(nwgs * 8 * 16, 8 * 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const int64_t wg = static_cast<int64_t>(it.get_group(0));
    sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int rj = static_cast<int>(wg / colgroups);
    const int col = static_cast<int>(wg % colgroups) * 8 + static_cast<int>(sg.get_group_linear_id());
    const int e = idx[rj];
    const uint8_t *rg = t.gate[e] + static_cast<int64_t>(col) * rowb, *ru = t.up[e] + static_cast<int64_t>(col) * rowb;
    const uint16_t *xr = x + static_cast<int64_t>(rj / topk) * hidden;
    const int nsub = nblk * 8, ntile = (nblk + 1) >> 1, ts = tile_stride(iqd::kIq1xs);
    float pg = 0.f, pu = 0.f; uint32_t ig = 0, iu = 0;
    auto hdr = [&](const uint8_t *row, int tt) -> RawXs {
      if constexpr (ABL & 4) { const uint32_t h = static_cast<uint32_t>(tt * 16 + lane) * 2654435761u; return RawXs{h, h >> 24, (h >> 8) & 255, 0x2800u + (h & 0x1ff)}; }
      else return ld_xs(row + static_cast<int64_t>(tt) * ts, lane, 2);
    };
    RawXs cg = hdr(rg, 0), cu = hdr(ru, 0);
    for (int tt = 0; tt < ntile; ++tt) {
      const int u = tt * 16 + lane;
      RawXs ng = cg, nu = cu;
      if (tt + 1 < ntile) { ng = hdr(rg, tt + 1); nu = hdr(ru, tt + 1); }
      if (u < nsub) {
        const HdXs hg = dec_xs(cg, lane), hu = dec_xs(cu, lane);
        float ag = 0.f, au = 0.f; uint32_t jg = 0, ju = 0;
        for (int l = 0; l < 4; ++l) {
          float wg8[8], wu8[8];
          if constexpr (ABL & 1) {
            const int ixg = static_cast<int>((hg.qs >> (8 * l)) & 0xff) | (((static_cast<int>(hg.qh) >> (2 * l)) & 3) << 8), ixu = static_cast<int>((hu.qs >> (8 * l)) & 0xff) | (((static_cast<int>(hu.qh) >> (2 * l)) & 3) << 8);
            for (int j = 0; j < 8; ++j) {
              wg8[j] = hg.dl * std::bit_cast<float>(0x3f800000u | ((static_cast<uint32_t>(ixg) * 2654435761u + j) & 0x7fffff));
              wu8[j] = hu.dl * std::bit_cast<float>(0x3f800000u | ((static_cast<uint32_t>(ixu) * 2654435761u + j) & 0x7fffff));
            }
          } else { grp_xs(hg, l, lut1, wg8); grp_xs(hu, l, lut1, wu8); }
          float xv[8];
          if constexpr (ABL & 2) { for (int j = 0; j < 8; ++j) xv[j] = std::bit_cast<float>(0x3f000000u | ((static_cast<uint32_t>(u * 32 + 8 * l + j) * 40503u) & 0x7fffff)); }
          else load_x8<1>(xr, nullptr, static_cast<int64_t>(u) * 32 + 8 * l, xv);
          if constexpr (ABL & 8) { for (int j = 0; j < 8; ++j) { jg ^= std::bit_cast<uint32_t>(wg8[j]) ^ std::bit_cast<uint32_t>(xv[j]); ju ^= std::bit_cast<uint32_t>(wu8[j]) + std::bit_cast<uint32_t>(xv[j]); } }
          else for (int j = 0; j < 8; ++j) { ag += wg8[j] * xv[j]; au += wu8[j] * xv[j]; }
        }
        pg += ag; pu += au; ig ^= jg; iu ^= ju;
      }
      cg = ng; cu = nu;
    }
    pg += std::bit_cast<float>(ig & 0x3f7fffffu); pu += std::bit_cast<float>(iu & 0x3f7fffffu);
    const float g = sycl::reduce_over_group(sg, pg, sycl::plus<float>());
    const float uu = sycl::reduce_over_group(sg, pu, sycl::plus<float>());
    if (lane == 0) act[static_cast<int64_t>(rj) * inter + col] = g * uu;
  });
}
class HalfK;

int main(int argc, char **argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const bool ident_only = argc > 1 && (!strcmp(argv[1], "ident") || !strcmp(argv[1], "real"));
  const char *realpath = (argc > 2 && !strcmp(argv[1], "real")) ? argv[2] : nullptr;  // real <experts-iq-LXX.safetensors>: rank-0 TP4 slice of the first experts of a real layer
  struct RT { int64_t off = 0, len = 0, rows = 0, bpr = 0; };
  std::map<std::pair<int, int>, RT> rtab;  // (expert, 0 gate | 1 up | 2 down)
  std::ifstream rf;
  int64_t rbase = 0;
  int Ereal = 0;
  if (realpath) {
    rf.open(realpath, std::ios::binary);
    uint64_t hn = 0; rf.read(reinterpret_cast<char *>(&hn), 8);
    std::string hdr(hn, ' '); rf.read(hdr.data(), static_cast<std::streamsize>(hn)); rbase = 8 + static_cast<int64_t>(hn);
    std::regex re("\"model\\.language_model\\.layers\\.(\\d+)\\.mlp\\.experts\\.(\\d+)\\.(gate|up|down)_proj\\.iq_blocks\":\\{\"dtype\":\"U8\",\"shape\":\\[(\\d+),(\\d+)\\],\"data_offsets\":\\[(\\d+),(\\d+)\\]\\}");
    for (auto it = std::sregex_iterator(hdr.begin(), hdr.end(), re); it != std::sregex_iterator(); ++it) {
      const auto &m = *it; const int e = std::stoi(m[2]); const std::string w = m[3];
      rtab[{e, w == "gate" ? 0 : w == "up" ? 1 : 2}] = RT{std::stoll(m[6]), std::stoll(m[7]) - std::stoll(m[6]), std::stoll(m[4]), std::stoll(m[5])};
      Ereal = std::max(Ereal, e + 1);
    }
    printf("real layer file %s: %d experts\n", realpath, Ereal);
  }
#ifdef C784_CPU
  sy::queue q{sy::cpu_selector_v, sy::property_list{sy::property::queue::in_order{}}};
#else
  sy::queue q{sy::gpu_selector_v, sy::property_list{sy::property::queue::in_order{}}};
#endif
  printf("device: %s\n", q.get_device().get_info<sy::info::device::name>().c_str());
  const int hidden = 5120, K = 2304, topk = 6, CG = 576, CD = 1280, nbh = hidden / 256, nbk = K / 256;
#ifdef C784_CPU
  int E = 24;
#else
  int E = 256;
#endif
  if (realpath) E = std::min(Ereal, 64);
  std::mt19937_64 rng(7);
  auto tm = [&](auto fn, int n = 40) {
    for (int i = 0; i < 4; ++i) fn(i);
    q.wait();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) fn(i);
    q.wait();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
  };
  // ---- half -> float: hardware conversion == iqd::half_to_f for every non-NaN half ----
  {
    uint32_t *bad = sy::malloc_shared<uint32_t>(1, q); *bad = 0;
    q.parallel_for<HalfK>(sy::range<1>(65536), [=](sy::id<1> id) {
      const uint16_t h = static_cast<uint16_t>(id[0]);
      if (((h >> 10) & 31) == 31 && (h & 1023)) return;  // NaN payloads: not a weight scale
      const float a = c784::h2f(h), b = iqd::half_to_f(h);
      if (std::memcmp(&a, &b, 4) != 0) sy::atomic_ref<uint32_t, sy::memory_order::relaxed, sy::memory_scope::device>(*bad).fetch_add(1);
    }).wait();
    printf("half->float hardware vs bit assembly (65536 codes, NaN skipped): mismatches %u %s\n", *bad, *bad ? "FAIL" : "PASS");
    if (*bad) return 3;
    sy::free(bad, q);
  }
  std::vector<const uint8_t *> pg(E), pu(E), pd(E), pg2(E), pu2(E), pd2(E), ppair(E);
  std::vector<uint8_t> dfm(E);
  std::vector<int> bfmt(E);
  auto fill = [&](std::vector<uint8_t> &b, int bb, size_t nblocks) {
    b.resize(nblocks * bb);
    for (size_t i = 0; i + 8 <= b.size(); i += 8) { const uint64_t v = rng(); std::memcpy(&b[i], &v, 8); }
    for (size_t i = 0; i < nblocks; ++i) { const uint16_t d = 0x2800 + static_cast<uint16_t>(rng() % 0x200); b[i * bb] = d & 255; b[i * bb + 1] = d >> 8; }
  };
  std::vector<uint8_t> hg, hu, hd, og, ou, od;
  for (int b = 0; b < E; ++b) {
    bfmt[b] = (b % 4 == 1) ? iqd::kIq2xxs : iqd::kIq1xs;  // 25% of the down matrices IQ2_XXS (mix)
    if (realpath) bfmt[b] = rtab[{b, 2}].bpr == (K / 256) * iqd::kBytesIq2xxs ? iqd::kIq2xxs : iqd::kIq1xs;
    const size_t gsz = size_t(CG) * nbh * iqd::kBytesIq1xs, dsz = size_t(CD) * nbk * iqd::block_bytes(bfmt[b]);
    const size_t gsz2 = size_t(CG) * c784::row_pitch(iqd::kIq1xs, nbh), dsz2 = size_t(CD) * c784::row_pitch(bfmt[b], nbk);
    if (realpath) {
      auto rd = [&](std::vector<uint8_t> &v, int kind, size_t n) { v.resize(n); rf.seekg(rbase + rtab[{b, kind}].off); rf.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n)); };
      rd(hg, 0, gsz); rd(hu, 1, gsz); rd(hd, 2, dsz);
    } else { fill(hg, iqd::kBytesIq1xs, size_t(CG) * nbh); fill(hu, iqd::kBytesIq1xs, size_t(CG) * nbh); fill(hd, iqd::block_bytes(bfmt[b]), size_t(CD) * nbk); }
    uint8_t *d = sy::malloc_device<uint8_t>(2 * gsz + dsz, q);
    q.memcpy(d, hg.data(), gsz); q.memcpy(d + gsz, hu.data(), gsz); q.memcpy(d + 2 * gsz, hd.data(), dsz).wait();
    pg[b] = d; pu[b] = d + gsz; pd[b] = d + 2 * gsz; dfm[b] = static_cast<uint8_t>(bfmt[b]);
    og.assign(gsz2, 0); ou.assign(gsz2, 0); od.assign(dsz2, 0);
    c784::repack_rows(iqd::kIq1xs, hg.data(), og.data(), CG, nbh); c784::repack_rows(iqd::kIq1xs, hu.data(), ou.data(), CG, nbh); c784::repack_rows(bfmt[b], hd.data(), od.data(), CD, nbk);
    uint8_t *d2 = sy::malloc_device<uint8_t>(2 * gsz2 + dsz2, q);
    q.memcpy(d2, og.data(), gsz2); q.memcpy(d2 + gsz2, ou.data(), gsz2); q.memcpy(d2 + 2 * gsz2, od.data(), dsz2).wait();
    pg2[b] = d2; pu2[b] = d2 + gsz2; pd2[b] = d2 + 2 * gsz2;
    {  // c784 round 2: gate+up of every column interleaved into one pair row
      const size_t pp = size_t(c784::pair_pitch(nbh));
      std::vector<uint8_t> op(pp * CG);
      for (int c = 0; c < CG; ++c) c784::repack_pair_row(hg.data() + size_t(c) * nbh * 46, hu.data() + size_t(c) * nbh * 46, op.data() + c * pp, nbh);
      uint8_t *dp = sy::malloc_device<uint8_t>(op.size(), q); q.memcpy(dp, op.data(), op.size()).wait(); ppair[b] = dp;
    }
  }
  auto up = [&](const std::vector<const uint8_t *> &v) { auto **p = sy::malloc_device<const uint8_t *>(E, q); q.memcpy(p, v.data(), E * 8).wait(); return p; };
  uint8_t *ddf = sy::malloc_device<uint8_t>(E, q); q.memcpy(ddf, dfm.data(), E).wait();
  c676::IqTable tab; tab.gate = up(pg); tab.up = up(pu); tab.down = up(pd); tab.dfmt = ddf;
  c676::IqTable tabp = tab; tabp.gate = up(ppair);
  c676::IqTable tab2 = tab; tab2.gate = up(pg2); tab2.up = up(pu2); tab2.down = up(pd2);
  const int Rmax = 8, NP = 16;
  std::vector<uint16_t> hx(size_t(Rmax) * hidden);
  for (auto &v : hx) v = static_cast<uint16_t>(0x3f00 + (rng() % 0x100) + ((rng() & 1) ? 0x8000 : 0));
  std::vector<float> hact(size_t(Rmax) * topk * K);
  for (auto &v : hact) v = (static_cast<float>(rng() % 20001) - 10000.f) * 1e-3f;
  uint16_t *dx = sy::malloc_device<uint16_t>(hx.size(), q); q.memcpy(dx, hx.data(), hx.size() * 2);
  float *dxf = sy::malloc_device<float>(hx.size(), q);  // bf16 -> fp32 (exact), for the XC=2 variants
  { std::vector<float> h(hx.size()); for (size_t i = 0; i < hx.size(); ++i) h[i] = std::bit_cast<float>(static_cast<uint32_t>(hx[i]) << 16); q.memcpy(dxf, h.data(), h.size() * 4).wait(); }
  float *dain = sy::malloc_device<float>(hact.size(), q); q.memcpy(dain, hact.data(), hact.size() * 4);
  float *dw = sy::malloc_device<float>(size_t(Rmax) * topk, q);
  { std::vector<float> hw(size_t(Rmax) * topk); for (auto &v : hw) v = 0.05f + 0.01f * (rng() % 20); q.memcpy(dw, hw.data(), hw.size() * 4).wait(); }
  float *dlut = sy::malloc_device<float>(2 * 1024 * 8, q); c701::iq_lut_build(q, dlut).wait();
  uint8_t *dtab8 = sy::malloc_device<uint8_t>(c784::kTab8Bytes, q); c784::iq_tab8_build(q, dtab8).wait();
  float *dact = sy::malloc_device<float>(size_t(Rmax) * topk * CG, q), *dy = sy::malloc_device<float>(size_t(Rmax) * CD, q);
  float *dact2 = sy::malloc_device<float>(size_t(Rmax) * topk * CG, q), *dy2 = sy::malloc_device<float>(size_t(Rmax) * CD, q);
  uint16_t *dpart = sy::malloc_device<uint16_t>(size_t(Rmax) * topk * CD, q);
  const float shares[3] = {0.f, 0.5f, 1.f};
  std::vector<int> hidx(3 * NP * Rmax * topk);
  for (int s = 0; s < 3; ++s)
    for (int p = 0; p < NP; ++p) {
      int *ix = &hidx[(size_t(s) * NP + p) * Rmax * topk];
      for (int r = 0; r < Rmax; ++r) {
        std::vector<int> row;
        if (r > 0) for (int j = 0; j < topk; ++j) if (static_cast<float>(rng() % 1000) < shares[s] * 1000.f) row.push_back(ix[(r - 1) * topk + j]);
        while (static_cast<int>(row.size()) < topk) { const int e = static_cast<int>(rng() % E); if (std::find(row.begin(), row.end(), e) == row.end()) row.push_back(e); }
        for (int j = 0; j < topk; ++j) ix[r * topk + j] = row[j];
      }
    }
  // a few -1 (skipped) picks, as the router may emit
  for (size_t i = 0; i < hidx.size(); i += 37) hidx[i] = -1;
  int *didx = sy::malloc_device<int>(hidx.size(), q); q.memcpy(didx, hidx.data(), hidx.size() * 4).wait();
  auto IX = [&](int s, int p) { return didx + (size_t(s) * NP + p) * Rmax * topk; };

  // ---- variants ----
  struct Var { const char *name; std::function<void(int, int *)> gu, dn; };
  std::vector<Var> vars;
#define PAIRV(KC, NC, PL) vars.push_back({"pair<" #KC "," #NC "," #PL ">", \
    [&](int R, int *ix) { c784::iq_gate_up_pair<KC, NC, PL, 1>(q, R, topk, hidden, CG, 10.f, dx, ix, dw, tabp, dact2, dlut); }, \
    [&](int R, int *ix) { c784::iq_down_fast<8, 2, 1, 0>(q, R, topk, CD, K, ix, tab2, dain, dpart, dy2, dlut, dtab8); }});
#define FASTV(KC, NC, PL, XC, TB) vars.push_back({"fast<" #KC "," #NC "," #PL "," #XC "," #TB ">", \
    [&](int R, int *ix) { c784::iq_gate_up_fast<KC, NC, PL, XC, TB>(q, R, topk, hidden, CG, 10.f, dx, XC == 2 ? dxf : nullptr, ix, dw, tab2, dact2, dlut, dtab8); }, \
    [&](int R, int *ix) { c784::iq_down_fast<KC, NC, PL, TB>(q, R, topk, CD, K, ix, tab2, dain, dpart, dy2, dlut, dtab8); }});
  FASTV(8, 1, 1, 1, 0) PAIRV(8, 1, 1) PAIRV(8, 1, 0) PAIRV(8, 2, 1) PAIRV(16, 1, 1) PAIRV(4, 2, 1)
  FASTV(8, 2, 1, 1, 0)
  const int ncells_R[5] = {1, 2, 3, 4, 8};
  int rc = 0;
  for (auto &v : vars) {
    long bad_a = 0, bad_y = 0, cells = 0;
    for (int s = 0; s < 3; ++s) for (int R : ncells_R) for (int p = 0; p < NP; ++p) {
#ifdef C784_CPU
      if (p >= 3) break;
#endif
      q.memset(dact, 0, size_t(Rmax) * topk * CG * 4); q.memset(dact2, 0, size_t(Rmax) * topk * CG * 4); q.memset(dy, 0, size_t(Rmax) * CD * 4); q.memset(dy2, 0, size_t(Rmax) * CD * 4);
      c701::iq_gate_up_mr<8, true>(q, R, topk, hidden, CG, 10.f, dx, IX(s, p), dw, tab, dact, dlut);
      c701::iq_down_mr<8, true>(q, R, topk, CD, K, IX(s, p), tab, dain, dpart, dy, dlut);
      std::vector<float> a1(size_t(R) * topk * CG), a2(a1.size()), y1(size_t(R) * CD), y2(y1.size());
      q.memcpy(a1.data(), dact, a1.size() * 4); q.memcpy(y1.data(), dy, y1.size() * 4).wait();
      v.gu(R, IX(s, p)); v.dn(R, IX(s, p));
      q.memcpy(a2.data(), dact2, a2.size() * 4); q.memcpy(y2.data(), dy2, y2.size() * 4).wait();
      for (size_t i = 0; i < a1.size(); ++i) bad_a += std::memcmp(&a1[i], &a2[i], 4) != 0;
      for (size_t i = 0; i < y1.size(); ++i) bad_y += std::memcmp(&y1[i], &y2[i], 4) != 0;
      ++cells;
    }
    printf("IDENTITY %-14s vs c701 mr<8,LUT>: %ld cells (3 shares x R 1,2,3,4,8 x patterns, with -1 picks), act mismatches %ld, y mismatches %ld %s\n", v.name, cells, bad_a, bad_y, (bad_a + bad_y) ? "FAIL" : "PASS");
    if (bad_a + bad_y) rc = 3;
  }
  {  // c784 + c763: the grouped EXACT prefill kernels on the repacked slices (pf_exact_*_fast) vs the original-layout ones (pf_exact_*): bitwise, chunks of 9..64 rows, float and bf16-wire act
    namespace kd = xenithium::kernels::ds41;
    const int RM = 64;
    void *scr = sy::malloc_device(static_cast<size_t>(kd::pf_tp_scratch_bytes(topk, E, RM)), q);
    const kd::PfTpBufs pb = kd::pf_tp_bind(scr, topk, E, RM);
    std::vector<uint16_t> hx2(size_t(RM) * hidden); for (auto &v : hx2) v = static_cast<uint16_t>(0x3f00 + (rng() % 0x100) + ((rng() & 1) ? 0x8000 : 0));
    std::vector<float> ha(size_t(RM) * topk * K); for (auto &v : ha) v = std::bit_cast<float>(static_cast<uint32_t>(0x3f00 + (rng() % 0x100) + ((rng() & 1) ? 0x8000 : 0)) << 16);  // bf16-representable
    std::vector<uint16_t> ha16(ha.size()); for (size_t i = 0; i < ha.size(); ++i) ha16[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(ha[i]) >> 16);
    uint16_t *px = sy::malloc_device<uint16_t>(hx2.size(), q); q.memcpy(px, hx2.data(), hx2.size() * 2);
    float *pa = sy::malloc_device<float>(ha.size(), q); q.memcpy(pa, ha.data(), ha.size() * 4);
    uint16_t *pa16 = sy::malloc_device<uint16_t>(ha.size(), q); q.memcpy(pa16, ha16.data(), ha16.size() * 2);
    float *pw = sy::malloc_device<float>(size_t(RM) * topk, q); { std::vector<float> h(size_t(RM) * topk); for (auto &v : h) v = 0.05f + 0.01f * (rng() % 20); q.memcpy(pw, h.data(), h.size() * 4).wait(); }
    float *oa1 = sy::malloc_device<float>(size_t(RM) * topk * CG, q), *oa2 = sy::malloc_device<float>(size_t(RM) * topk * CG, q);
    float *oy1 = sy::malloc_device<float>(size_t(RM) * CD, q), *oy2 = sy::malloc_device<float>(size_t(RM) * CD, q), *oy3 = sy::malloc_device<float>(size_t(RM) * CD, q), *oy4 = sy::malloc_device<float>(size_t(RM) * CD, q);
    uint16_t *pp1 = sy::malloc_device<uint16_t>(size_t(RM) * topk * CD, q), *pp2 = sy::malloc_device<uint16_t>(size_t(RM) * topk * CD, q);
    int *pidx = sy::malloc_device<int>(size_t(RM) * topk, q);
    long bad = 0, cells = 0;
    for (int R : {9, 16, 33, 64}) for (int pat = 0; pat < 3; ++pat) {
      std::vector<int> hi(size_t(R) * topk);
      const int span = pat == 0 ? E : pat == 1 ? std::min(E, 8) : std::min(E, 13);  // few experts = tiles of many rows (the grouped case)
      for (int r = 0; r < R; ++r) { std::vector<int> row; while (static_cast<int>(row.size()) < topk) { const int e = static_cast<int>(rng() % span); if (std::find(row.begin(), row.end(), e) == row.end()) row.push_back(e); } for (int j = 0; j < topk; ++j) hi[size_t(r) * topk + j] = row[j]; }
      q.memcpy(pidx, hi.data(), hi.size() * 4).wait();
      kd::pf_tp_sort(q, pb, R, pidx);
      q.memset(oa1, 0, size_t(RM) * topk * CG * 4); q.memset(oa2, 0, size_t(RM) * topk * CG * 4).wait();
      c763::pf_exact_gate_up<8, true>(q, pb, R, topk, hidden, CG, 10.f, px, pw, tab, oa1, dlut);
      c763::pf_exact_gate_up_fast<8>(q, pb, R, topk, hidden, CG, 10.f, px, pw, tab2, oa2, dlut);
      c763::pf_exact_down<8, true, float>(q, pb, R, topk, CD, K, pidx, tab, pa, pp1, oy1, dlut);
      c763::pf_exact_down_fast<8, float>(q, pb, R, topk, CD, K, pidx, tab2, pa, pp2, oy2, dlut);
      c763::pf_exact_down<8, true, uint16_t>(q, pb, R, topk, CD, K, pidx, tab, pa16, pp1, oy3, dlut);
      c763::pf_exact_down_fast<8, uint16_t>(q, pb, R, topk, CD, K, pidx, tab2, pa16, pp2, oy4, dlut);
      q.wait();
      std::vector<float> a1(size_t(R) * topk * CG), a2(a1.size()), y1(size_t(R) * CD), y2(y1.size()), y3(y1.size()), y4(y1.size());
      q.memcpy(a1.data(), oa1, a1.size() * 4); q.memcpy(a2.data(), oa2, a2.size() * 4); q.memcpy(y1.data(), oy1, y1.size() * 4); q.memcpy(y2.data(), oy2, y2.size() * 4);
      q.memcpy(y3.data(), oy3, y3.size() * 4); q.memcpy(y4.data(), oy4, y4.size() * 4).wait();
      for (size_t i = 0; i < a1.size(); ++i) bad += std::memcmp(&a1[i], &a2[i], 4) != 0;
      for (size_t i = 0; i < y1.size(); ++i) bad += (std::memcmp(&y1[i], &y2[i], 4) != 0) + (std::memcmp(&y3[i], &y4[i], 4) != 0);
      ++cells;
    }
    printf("IDENTITY pf_exact_*_fast (grouped prefill on repacked slices) vs pf_exact_* (original layout): %ld cells (R 9,16,33,64 x 3 expert spreads; gate_up act, down y float and bf16 wire), mismatches %ld %s\n", cells, bad, bad ? "FAIL" : "PASS");
    if (bad) rc = 3;
  }
  if (rc || ident_only) return rc;
  printf("spill bytes/work-item: c701 gate_up %zu down %zu | fast<8,1,1,1,0> gate_up %zu down %zu | fast<8,2,1,1,0> gate_up %zu down %zu\n", spill_of<c701::IqMrGateUpK<8, true>>(q), spill_of<c701::IqMrDownK<8, true>>(q),
         spill_of<c784::C784GuK<8, 1, 1, 1, 0>>(q), spill_of<c784::C784DnK<8, 1, 1, 0>>(q), spill_of<c784::C784GuK<8, 2, 1, 1, 0>>(q), spill_of<c784::C784DnK<8, 2, 1, 0>>(q));
  auto bytes_of = [&](int s, int R, double &gu, double &dn, double &uniq) {
    gu = dn = uniq = 0;
    for (int p = 0; p < NP; ++p) {
      std::vector<int> u(hidx.begin() + (size_t(s) * NP + p) * Rmax * topk, hidx.begin() + (size_t(s) * NP + p) * Rmax * topk + R * topk);
      std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
      if (!u.empty() && u[0] < 0) u.erase(u.begin());
      uniq += u.size();
      for (int e : u) { gu += 2.0 * CG * nbh * iqd::kBytesIq1xs; dn += double(CD) * nbk * iqd::block_bytes(bfmt[e]); }
    }
    gu /= NP; dn /= NP; uniq /= NP;
  };
  printf("=== us per call (mean of 40, rotating routing patterns), GB/s = bytes of the unique experts' weights / time\n");
  printf("%-12s %2s %5s | %-14s %8s %7s | %8s %7s\n", "routing", "R", "uniq", "variant", "gate_up", "GB/s", "down+cmb", "GB/s");
  for (int s : {0, 2}) for (int R : {1, 4, 8}) {
    if (s == 2 && R == 1) continue;
    double gb, db, uq; bytes_of(s, R, gb, db, uq);
    const double tg = tm([&](int i) { c701::iq_gate_up_mr<8, true>(q, R, topk, hidden, CG, 10.f, dx, IX(s, i % NP), dw, tab, dact, dlut); });
    const double td = tm([&](int i) { c701::iq_down_mr<8, true>(q, R, topk, CD, K, IX(s, i % NP), tab, dain, dpart, dy, dlut); });
    printf("%-12s %2d %5.1f | %-14s %8.1f %7.0f | %8.1f %7.0f\n", s == 0 ? "disjoint" : "same6", R, uq, "c701 mr<8,LUT>", tg, gb / tg / 1e3, td, db / td / 1e3);
    for (auto &v : vars) {
      const double ng = tm([&](int i) { v.gu(R, IX(s, i % NP)); });
      const double nd = tm([&](int i) { v.dn(R, IX(s, i % NP)); });
      printf("%-12s %2d %5s | %-14s %8.1f %7.0f | %8.1f %7.0f   (x%.2f gate_up, x%.2f down)\n", "", R, "", v.name, ng, gb / ng / 1e3, nd, db / nd / 1e3, tg / ng, td / nd);
    }
  }
  printf("=== ablations of the NB=1 gate_up (R=1 disjoint, TB0 XC1 PL1; NOT exact), us per call: bit0 LUT synth, bit1 x synth, bit2 header synth, bit3 xor instead of fp mul/add\n");
  {
    const int R = 1;
    auto ab = [&](auto tag, const char *nm) {
      constexpr int A = decltype(tag)::value;
      const double tt = tm([&](int i) { gu_abl<A>(q, R, topk, hidden, CG, dx, IX(0, i % NP), tab2, dact2, dlut); });
      printf("  ABL %2d %-34s %7.1f us\n", A, nm, tt);
    };
    ab(std::integral_constant<int, 0>{}, "none (=fast<8,1,1,1,0>)");
    ab(std::integral_constant<int, 1>{}, "LUT synth");
    ab(std::integral_constant<int, 2>{}, "x synth");
    ab(std::integral_constant<int, 4>{}, "header synth");
    ab(std::integral_constant<int, 7>{}, "LUT+x+header synth (fp only + synth)");
    ab(std::integral_constant<int, 8>{}, "no fp");
    ab(std::integral_constant<int, 9>{}, "no fp, LUT synth");
    ab(std::integral_constant<int, 15>{}, "no fp, nothing loaded (int synth only)");
  }
  printf("done\n");
  return 0;
}
