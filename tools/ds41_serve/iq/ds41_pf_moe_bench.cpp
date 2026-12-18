// c763 one-card gate + microbench of the grouped DPAS MoE prefill on a TP4 expert slice (src/kernels/ds41/iq_pf_tp.hpp) against the exact c676 per-row
// kernels (moe_iq.hpp) on REAL weights: one layer's slice (rank r of 4) of the IQ pack, loaded with the server's own iq_load_layer.
//   xenithium-ds41-pf-moe-bench --model DIR [--layer 3] [--rank 0] [--rows 64,256,512] [--iters 5] [--seed 1]
// Checks per R: gate/up act and down y vs the exact kernels (rel L2, max |diff| / max |ref|, bit-equal share), determinism (a row's grouped result is the
// same bits when it travels in a smaller call), and device times (event profiling) of both paths. Exit 1 on a gate failure.
// Gate: rel L2 <= 1e-4 for act and y (expected ~1e-7: only the fp32 order inside a dot differs), 0 row-determinism differences, no NaN.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <level_zero/ze_api.h>
#include "iq_loader.hpp"
#include "forward_ops.hpp"
#include "ds41/iq_pf_tp.hpp"
#include "iq_pf_exact.hpp"
#include "ds41/iqk_body.hpp"

namespace kd = xenithium::kernels::ds41;
namespace ld = xenithium::arch::ds41;

namespace {
class QAlloc final : public ld::DeviceAllocator {  // plain USM on one queue
 public:
  explicit QAlloc(sycl::queue &q) : q_(q) {}
  void *alloc(size_t bytes, size_t) override {
    void *p = sycl::malloc_device(bytes, q_);
    if (!p) throw std::runtime_error("QAlloc: out of device memory");
    return p;
  }
  void release(void *p) noexcept override { sycl::free(p, q_); }
  void copy_in(void *dst, const void *src, size_t bytes) override { q_.memcpy(dst, src, bytes).wait(); }
  const char *name() const override { return "bench-device"; }
 private:
  sycl::queue &q_;
};
uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
struct Cmp {
  double rel_l2 = 0, max_rel = 0, bit_equal = 0;
  long nan = 0;
};
Cmp compare(const std::vector<float> &ref, const std::vector<float> &got) {
  double se = 0, sr = 0, mx = 0, mr = 0;
  long eq = 0, nan = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++nan; continue; }
    const double d = static_cast<double>(got[i]) - ref[i];
    se += d * d;
    sr += static_cast<double>(ref[i]) * ref[i];
    mx = std::max(mx, std::fabs(d));
    mr = std::max(mr, std::fabs(static_cast<double>(ref[i])));
    eq += std::memcmp(&ref[i], &got[i], 4) == 0;
  }
  Cmp c;
  c.rel_l2 = sr > 0 ? std::sqrt(se / sr) : std::sqrt(se);
  c.max_rel = mr > 0 ? mx / mr : mx;
  c.bit_equal = ref.empty() ? 1.0 : static_cast<double>(eq) / ref.size();
  c.nan = nan;
  return c;
}
}  // namespace

int main(int argc, char **argv) {
  std::string model;
  int layer = 3, rank = 0, ranks = 4, iters = 5;
  uint64_t seed = 1;
  std::vector<int> rows_list{64, 256, 512};
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto nx = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
    if (a == "--model") model = nx();
    else if (a == "--layer") layer = std::atoi(nx().c_str());
    else if (a == "--rank") rank = std::atoi(nx().c_str());
    else if (a == "--iters") iters = std::atoi(nx().c_str());
    else if (a == "--seed") seed = std::strtoull(nx().c_str(), nullptr, 10);
    else if (a == "--rows") {
      rows_list.clear();
      std::string s = nx();
      for (size_t p = 0; p < s.size();) { size_t q2 = s.find(',', p); if (q2 == std::string::npos) q2 = s.size(); rows_list.push_back(std::atoi(s.substr(p, q2 - p).c_str())); p = q2 + 1; }
    } else throw std::runtime_error("unknown arg " + a);
  }
  if (model.empty()) { std::fprintf(stderr, "usage: --model DIR [--layer L] [--rank r] [--rows a,b] [--iters n]\n"); return 2; }
  const int hidden = 5120, inter = 2304, topk = 6, E = 384, nc = inter / ranks, hc = hidden / ranks;
  const float limit = 10.f;
  const int rmax = *std::max_element(rows_list.begin(), rows_list.end());
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  std::printf("c763 pf-moe bench: device %s, layer %d rank %d/%d, nc %d hc %d, rows up to %d\n", q.get_device().get_info<sycl::info::device::name>().c_str(), layer, rank, ranks, nc, hc, rmax);
  QAlloc al(q);
  c676::IqStage st;
  const auto t0 = std::chrono::steady_clock::now();
  c676::iq_load_layer(al, al, model, layer, E, hidden, inter, st, rank, ranks, false);
  std::printf("loaded layer %d slice: %.1f MiB in %.1f s\n", layer, static_cast<double>(st.L.at(layer).bytes) / 1048576.0,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  const c676::IqTable &tab = st.L.at(layer).tab;
  std::vector<uint8_t> dfh(E);
  q.memcpy(dfh.data(), tab.dfmt, E).wait();
  int n2 = 0;
  for (int e = 0; e < E; ++e) n2 += dfh[e] == 1;
  std::printf("down formats: IQ2_XXS %d / IQ1_XS %d\n", n2, E - n2);

  // inputs for rmax rows: x = bf16 normal(0,1) rows, fp8-faked per 32 (as xn_q); idx = 6 distinct experts per row (uniform); w > 0
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> xh(static_cast<size_t>(rmax) * hidden);
  for (auto &v : xh) v = f2bf(nd(rng));
  std::vector<int> idxh(static_cast<size_t>(rmax) * topk);
  std::vector<float> wh(idxh.size());
  for (int r = 0; r < rmax; ++r) {
    for (int j = 0; j < topk; ++j) {
      int e;
      bool dup;
      do {
        e = static_cast<int>(rng() % E);
        dup = false;
        for (int k = 0; k < j; ++k) dup |= idxh[static_cast<size_t>(r) * topk + k] == e;
      } while (dup);
      idxh[static_cast<size_t>(r) * topk + j] = e;
      wh[static_cast<size_t>(r) * topk + j] = 0.1f + static_cast<float>(rng() % 1000) / 2000.f;
    }
  }
  if (rmax >= 4) idxh[static_cast<size_t>(3) * topk + 5] = -1;  // one row with a missing pick
  std::vector<float> acth(static_cast<size_t>(rmax) * topk * inter);  // down input: SwiGLU-like magnitudes, fp8 round trip on the card
  for (auto &v : acth) v = nd(rng) * 0.05f;
  uint16_t *x = sycl::malloc_device<uint16_t>(xh.size(), q);
  int *idx = sycl::malloc_device<int>(idxh.size(), q);
  float *w = sycl::malloc_device<float>(wh.size(), q);
  float *actin = sycl::malloc_device<float>(acth.size(), q);
  q.memcpy(x, xh.data(), xh.size() * 2);
  q.memcpy(idx, idxh.data(), idxh.size() * 4);
  q.memcpy(w, wh.data(), wh.size() * 4);
  q.memcpy(actin, acth.data(), acth.size() * 4).wait();
  ld::ops::fq_fp8_rows_bf16(q, x, rmax, hidden);
  ld::ops::fq_fp8_rows_f32(q, actin, static_cast<int64_t>(rmax) * topk, inter);
  q.wait();
  q.memcpy(xh.data(), x, xh.size() * 2).wait();  // c823: the fp8-faked rows (the host emulation of the int8 quantiser reads these)
  const size_t np_max = static_cast<size_t>(rmax) * topk;
  float *act_ref = sycl::malloc_device<float>(np_max * nc, q);
  float *act_new = sycl::malloc_device<float>(np_max * inter, q);  // as the server: 3 x np x nc of scratch above the output
  uint16_t *part_ref = sycl::malloc_device<uint16_t>(np_max * hc, q), *part_new = sycl::malloc_device<uint16_t>(np_max * hc, q);
  float *y_ref = sycl::malloc_device<float>(static_cast<size_t>(rmax) * hc, q), *y_new = sycl::malloc_device<float>(static_cast<size_t>(rmax) * hc, q);
  void *scr = sycl::malloc_device(static_cast<size_t>(kd::pf_tp_scratch_bytes(topk, E, rmax)), q);
  const kd::PfTpBufs pb = kd::pf_tp_bind(scr, topk, E, rmax);
  float *lut = sycl::malloc_device<float>(2 * 1024 * 8, q);
  c701::iq_lut_build(q, lut).wait();
  float *act_ex = sycl::malloc_device<float>(np_max * nc, q);
  uint16_t *part_ex = sycl::malloc_device<uint16_t>(np_max * hc, q);
  float *y_ex = sycl::malloc_device<float>(static_cast<size_t>(rmax) * hc, q);

  int fails = 0;
  std::vector<float> keep_act, keep_y;  // the largest R's grouped results (determinism check against the smaller calls)
  std::vector<int> sorted_rows = rows_list;
  std::sort(sorted_rows.begin(), sorted_rows.end(), std::greater<int>());
  for (const int R : sorted_rows) {
    const int64_t np = static_cast<int64_t>(R) * topk;
    float *graw = act_new + np * nc, *uraw = act_new + 2 * np * nc;
    double t_ref_gu = 1e9, t_new_gu = 1e9, t_ref_dn = 1e9, t_new_dn = 1e9, t_ex_gu = 1e9, t_ex_dn = 1e9;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    for (int it = 0; it < std::max(1, iters); ++it) {  // host wall time of submit + wait (includes the launch cost, as in the server)
      q.wait();
      auto t1 = now();
      c676::iq_gate_up(q, R, topk, hidden, nc, limit, x, idx, w, tab, act_ref);
      q.wait();
      auto t2 = now();
      kd::pf_tp_sort(q, pb, R, idx);
      kd::pf_tp_gate_up(q, pb, R, hidden, nc, x, tab.gate, tab.up, graw, uraw);
      kd::pf_tp_act(q, R, topk, nc, idx, w, limit, graw, uraw, act_new);
      q.wait();
      auto t3 = now();
      c676::iq_down(q, R, topk, hc, inter, idx, tab, actin, part_ref, y_ref);
      q.wait();
      auto t4 = now();
      kd::pf_tp_down(q, pb, R, inter, hc, idx, tab.down, tab.dfmt, actin, part_new, y_new);
      q.wait();
      auto t5 = now();
      t_ref_gu = std::min(t_ref_gu, ms(t1, t2));
      t_new_gu = std::min(t_new_gu, ms(t2, t3));
      t_ref_dn = std::min(t_ref_dn, ms(t3, t4));
      t_new_dn = std::min(t_new_dn, ms(t4, t5));
      kd::pf_tp_sort(q, pb, R, idx);  // c763 exact grouped (iq_pf_exact.hpp): must be BIT-IDENTICAL to the c676 results
      q.wait();
      auto t6 = now();
      c763::pf_exact_gate_up<8, true>(q, pb, R, topk, hidden, nc, limit, x, w, tab, act_ex, lut);
      q.wait();
      auto t7 = now();
      c763::pf_exact_down<8, true, float>(q, pb, R, topk, hc, inter, idx, tab, actin, part_ex, y_ex, lut);
      q.wait();
      auto t8 = now();
      t_ex_gu = std::min(t_ex_gu, ms(t6, t7));
      t_ex_dn = std::min(t_ex_dn, ms(t7, t8));
    }
    {
      std::vector<float> ar2(static_cast<size_t>(np) * nc), ae(ar2.size()), yr2(static_cast<size_t>(R) * hc), ye(yr2.size());
      std::vector<int> ih(static_cast<size_t>(np));
      q.memcpy(ar2.data(), act_ref, ar2.size() * 4);
      q.memcpy(ae.data(), act_ex, ae.size() * 4);
      q.memcpy(yr2.data(), y_ref, yr2.size() * 4);
      q.memcpy(ye.data(), y_ex, ye.size() * 4);
      q.memcpy(ih.data(), idx, ih.size() * 4).wait();
      long da = 0, dy = 0;
      for (size_t i = 0; i < ar2.size(); ++i) if (ih[i / nc] >= 0) da += std::memcmp(&ar2[i], &ae[i], 4) != 0;  // pairs without a pick are not written by the grouped kernel
      for (size_t i = 0; i < yr2.size(); ++i) dy += std::memcmp(&yr2[i], &ye[i], 4) != 0;
      std::printf("R=%4d EXACT grouped vs c676: act differ %ld, y differ %ld (both must be 0) %s | times gate/up %.3f down+combine %.3f ms = MoE/layer/card %.3f (exact c676 %.3f, %.1fx)\n",
                  R, da, dy, da || dy ? "FAIL" : "PASS", t_ex_gu, t_ex_dn, t_ex_gu + t_ex_dn, t_ref_gu + t_ref_dn, (t_ref_gu + t_ref_dn) / (t_ex_gu + t_ex_dn));
      fails += da != 0 || dy != 0;
    }
    std::vector<float> ar(static_cast<size_t>(np) * nc), an(ar.size()), yr(static_cast<size_t>(R) * hc), yn(yr.size());
    q.memcpy(ar.data(), act_ref, ar.size() * 4);
    q.memcpy(an.data(), act_new, an.size() * 4);
    q.memcpy(yr.data(), y_ref, yr.size() * 4);
    q.memcpy(yn.data(), y_new, yn.size() * 4).wait();
    const Cmp ca = compare(ar, an), cy = compare(yr, yn);
    const bool ok = ca.rel_l2 <= 1e-4 && cy.rel_l2 <= 1e-4 && ca.nan == 0 && cy.nan == 0;
    long det_act = 0, det_y = 0;
    if (keep_act.empty()) {
      keep_act = an;
      keep_y = yn;
    } else {
      for (size_t i = 0; i < an.size(); ++i) det_act += std::memcmp(&an[i], &keep_act[i], 4) != 0;
      for (size_t i = 0; i < yn.size(); ++i) det_y += std::memcmp(&yn[i], &keep_y[i], 4) != 0;
    }
    std::printf("R=%4d act: relL2 %.3e max|d|/max|ref| %.3e bit-equal %.1f%% nan %ld | y: relL2 %.3e max %.3e bit-equal %.1f%% nan %ld | "
                "row determinism vs R=%d: act %ld y %ld differ | %s\n",
                R, ca.rel_l2, ca.max_rel, 100.0 * ca.bit_equal, ca.nan, cy.rel_l2, cy.max_rel, 100.0 * cy.bit_equal, cy.nan, sorted_rows[0], det_act, det_y,
                ok && det_act == 0 && det_y == 0 ? "PASS" : "FAIL");
    std::printf("R=%4d times (best of %d, ms): gate/up exact %.3f grouped %.3f (%.1fx) | down+combine exact %.3f grouped %.3f (%.1fx) | MoE/layer/card exact %.3f grouped %.3f\n",
                R, iters, t_ref_gu, t_new_gu, t_ref_gu / t_new_gu, t_ref_dn, t_new_dn, t_ref_dn / t_new_dn, t_ref_gu + t_ref_dn, t_new_gu + t_new_dn);
    std::fflush(stdout);
    fails += !(ok && det_act == 0 && det_y == 0);
  }

  {  // c823: the int8 XMX grouped MoE (pf_tp_*_q8): rounding proof (card quantiser == host round-half-even emulation, per element), gate/up and down vs the exact
     // c676 kernels, per-row determinism across call sizes, times, and a per-element host emulation of the gate/up dot (c770 VAR 3 arithmetic)
    const int kmax = std::max(hidden, inter);
    const int64_t qb = kd::pf_tp_q8_scratch_bytes(topk, E, rmax, kmax);
    void *qscr = sycl::malloc_device(static_cast<size_t>(qb), q);
    const kd::PfTpQ8 qa = kd::pf_tp_q8_bind(qscr, topk, E, rmax, kmax);
    std::printf("Q8 scratch %.1f MiB (rows up to %d)\n", static_cast<double>(qb) / 1048576.0, rmax);
    std::vector<float> keep_gq, keep_yq;
    for (const int R : sorted_rows) {
      const int64_t np = static_cast<int64_t>(R) * topk;
      float *graw = act_new + np * nc, *uraw = act_new + 2 * np * nc;
      double t_gu = 1e9, t_dn = 1e9;
      auto now = [] { return std::chrono::steady_clock::now(); };
      auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
      for (int it = 0; it < std::max(1, iters); ++it) {
        q.wait();
        auto t1 = now();
        kd::pf_tp_sort(q, pb, R, idx);
        kd::pf_tp_q8_quant_x(q, pb, qa, R, hidden, x);
        kd::pf_tp_gate_up_q8(q, pb, qa, R, hidden, nc, tab.gate, tab.up, graw, uraw);
        kd::pf_tp_act(q, R, topk, nc, idx, w, limit, graw, uraw, act_new);
        q.wait();
        auto t2 = now();
        kd::pf_tp_q8_quant_act(q, pb, qa, R, inter, actin, nullptr);
        kd::pf_tp_down_q8(q, pb, qa, R, inter, hc, idx, tab.down, tab.dfmt, part_new, y_new);
        q.wait();
        auto t3 = now();
        t_gu = std::min(t_gu, ms(t1, t2));
        t_dn = std::min(t_dn, ms(t2, t3));
      }
      if (R == rmax) {  // stage times (each stage waited: includes launch + sync), best of 3
        double tq = 1e9, tg = 1e9, ta = 1e9, tqa = 1e9, td = 1e9, ts = 1e9;
        auto now2 = [] { return std::chrono::steady_clock::now(); };
        auto ms2 = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        for (int it = 0; it < 3; ++it) {
          q.wait(); auto a0 = now2(); kd::pf_tp_sort(q, pb, R, idx); q.wait();
          auto a1 = now2(); kd::pf_tp_q8_quant_x(q, pb, qa, R, hidden, x); q.wait();
          auto a2 = now2(); kd::pf_tp_gate_up_q8(q, pb, qa, R, hidden, nc, tab.gate, tab.up, graw, uraw); q.wait();
          auto a3 = now2(); kd::pf_tp_act(q, R, topk, nc, idx, w, limit, graw, uraw, act_new); q.wait();
          auto a4 = now2(); kd::pf_tp_q8_quant_act(q, pb, qa, R, inter, actin, nullptr); q.wait();
          auto a5 = now2(); kd::pf_tp_down_q8(q, pb, qa, R, inter, hc, idx, tab.down, tab.dfmt, part_new, y_new); q.wait();
          auto a6 = now2();
          ts = std::min(ts, ms2(a0, a1)); tq = std::min(tq, ms2(a1, a2)); tg = std::min(tg, ms2(a2, a3)); ta = std::min(ta, ms2(a3, a4)); tqa = std::min(tqa, ms2(a4, a5)); td = std::min(td, ms2(a5, a6));
        }
        std::printf("Q8 R=%4d stages (ms): sort %.3f | quant x %.3f | gate/up %.3f | act %.3f | quant act %.3f | down+combine %.3f\n", R, ts, tq, tg, ta, tqa, td);
      }
      // references: exact c676 gate/up act and y
      c676::iq_gate_up(q, R, topk, hidden, nc, limit, x, idx, w, tab, act_ref);
      c676::iq_down(q, R, topk, hc, inter, idx, tab, actin, part_ref, y_ref);
      q.wait();
      // gate/up again (sort + quant + gate_up) so graw / uraw / act_new are the q8 ones, quantiser planes of x are in qa
      kd::pf_tp_sort(q, pb, R, idx);
      kd::pf_tp_q8_quant_x(q, pb, qa, R, hidden, x);
      kd::pf_tp_gate_up_q8(q, pb, qa, R, hidden, nc, tab.gate, tab.up, graw, uraw);
      kd::pf_tp_act(q, R, topk, nc, idx, w, limit, graw, uraw, act_new);
      q.wait();
      std::vector<float> ar(static_cast<size_t>(np) * nc), an(ar.size()), graw_h(ar.size());
      std::vector<int> ih(static_cast<size_t>(np));
      q.memcpy(ar.data(), act_ref, ar.size() * 4);
      q.memcpy(an.data(), act_new, an.size() * 4);
      q.memcpy(graw_h.data(), graw, graw_h.size() * 4);
      q.memcpy(ih.data(), idx, ih.size() * 4).wait();
      for (size_t i = 0; i < ar.size(); ++i) if (ih[i / nc] < 0) ar[i] = an[i] = 0.f;
      const Cmp ca = compare(ar, an);
      // rounding proof: every plane element / scale / sum of the x planes vs the host emulation
      long qbad = 0, qn = 0, trunc_differs = 0, ties = 0;
      {
        const int nsub = hidden / 32;
        std::vector<int32_t> tiles(4 * kd::pf_tp_max_tiles(static_cast<int>(np), E)), src(np), nt(16);
        q.memcpy(tiles.data(), pb.tiles, tiles.size() * 4);
        q.memcpy(src.data(), pb.src, np * 4);
        q.memcpy(nt.data(), pb.ntile, 16 * 4).wait();
        std::vector<int8_t> q1(static_cast<size_t>(nt[0]) * 32 * hidden), q2(q1.size());
        std::vector<float> d1(static_cast<size_t>(nt[0]) * 32 * nsub), d2(d1.size()), x1(d1.size()), x2(d1.size());
        q.memcpy(q1.data(), qa.q1, q1.size());
        q.memcpy(q2.data(), qa.q2, q2.size());
        q.memcpy(d1.data(), qa.d1, d1.size() * 4);
        q.memcpy(d2.data(), qa.d2, d2.size() * 4);
        q.memcpy(x1.data(), qa.x1, x1.size() * 4);
        q.memcpy(x2.data(), qa.x2, x2.size() * 4).wait();
        for (int t = 0; t < nt[0]; ++t) {
          const int s0 = tiles[t * 4 + 1], nr = tiles[t * 4 + 2];
          for (int r = 0; r < nr; ++r) {
            const int row = src[s0 + r] / topk;
            for (int sb = 0; sb < nsub; ++sb) {
              float xv[32];
              for (int j = 0; j < 32; ++j) { uint32_t u = static_cast<uint32_t>(xh[static_cast<size_t>(row) * hidden + sb * 32 + j]) << 16; std::memcpy(&xv[j], &u, 4); }
              float amax = 0.f;
              for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xv[j]));
              uint32_t au; std::memcpy(&au, &amax, 4);
              int eb = static_cast<int>((au >> 23) & 0xFF); eb = eb < 20 ? 20 : eb;
              auto mk = [](int e) { uint32_t u = static_cast<uint32_t>(e) << 23; float f; std::memcpy(&f, &u, 4); return f; };
              const float D1 = mk(eb - 6), I1 = mk(260 - eb), D2 = mk(eb - 13), I2 = mk(267 - eb);
              int s1 = 0, s2 = 0;
              // slot layout: [tile][row / 8][nsub][8][32]
              const size_t qo = ((static_cast<size_t>(t) * 4 + r / 8) * nsub + sb) * 256 + static_cast<size_t>(r % 8) * 32;
              const size_t so = (static_cast<size_t>(t) * nsub + sb) * 32 + r;
              for (int j = 0; j < 32; ++j) {
                const float m1 = xv[j] * I1;
                ties += std::fabs(m1 - std::trunc(m1)) == 0.5f;
                int v1 = static_cast<int>(std::nearbyint(m1)); v1 = std::max(-127, std::min(127, v1));
                trunc_differs += static_cast<int>(std::trunc(m1)) != v1;
                const float res = xv[j] - static_cast<float>(v1) * D1;
                int v2 = static_cast<int>(std::nearbyint(res * I2)); v2 = std::max(-127, std::min(127, v2));
                s1 += v1; s2 += v2;
                qbad += q1[qo + j] != v1; qbad += q2[qo + j] != v2;
                ++qn;
              }
              qbad += d1[so] != D1 || d2[so] != D2 || x1[so] != static_cast<float>(s1) || x2[so] != static_cast<float>(s2);
            }
          }
        }
      }
      // per-element host emulation of the gate dot (pair p, column c): sum over sub-blocks of plane 1 then plane 2 terms, sequential
      double emu_worst = 0;
      long emu_n = 0;
      {
        const kd::IqGrids gr = kd::iq_host_grids();
        const int nsub = hidden / 32, nb = hidden / 256;
        std::vector<int32_t> tiles(4 * kd::pf_tp_max_tiles(static_cast<int>(np), E)), src(np), nt(16);
        q.memcpy(tiles.data(), pb.tiles, tiles.size() * 4);
        q.memcpy(src.data(), pb.src, np * 4);
        q.memcpy(nt.data(), pb.ntile, 16 * 4).wait();
        std::mt19937_64 r2(seed + 77);
        for (int trial = 0; trial < 48; ++trial) {
          const int t = static_cast<int>(r2() % nt[0]);
          const int rr = static_cast<int>(r2() % tiles[t * 4 + 2]);
          const int pair = src[tiles[t * 4 + 1] + rr], e = idxh[pair], col = static_cast<int>(r2() % nc), row = pair / topk;
          const uint8_t *wp = nullptr;
          q.memcpy(&wp, tab.gate + e, sizeof wp).wait();
          std::vector<uint8_t> wr(static_cast<size_t>(nb) * 46);
          q.memcpy(wr.data(), wp + static_cast<size_t>(col) * nb * 46, wr.size()).wait();
          float acc = 0.f, mag = 0.f;
          for (int sb = 0; sb < nsub; ++sb) {
            float xv[32];
            for (int j = 0; j < 32; ++j) { uint32_t u = static_cast<uint32_t>(xh[static_cast<size_t>(row) * hidden + sb * 32 + j]) << 16; std::memcpy(&xv[j], &u, 4); }
            float amax = 0.f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xv[j]));
            uint32_t au; std::memcpy(&au, &amax, 4);
            int eb = static_cast<int>((au >> 23) & 0xFF); eb = eb < 20 ? 20 : eb;
            auto mk = [](int e2) { uint32_t u = static_cast<uint32_t>(e2) << 23; float f; std::memcpy(&f, &u, 4); return f; };
            const float D1 = mk(eb - 6), I1 = mk(260 - eb), D2 = mk(eb - 13), I2 = mk(267 - eb);
            int8_t p1[32], p2[32];
            int s1 = 0, s2 = 0;
            for (int j = 0; j < 32; ++j) {
              int v1 = static_cast<int>(std::nearbyint(xv[j] * I1)); v1 = std::max(-127, std::min(127, v1));
              const float res = xv[j] - static_cast<float>(v1) * D1;
              int v2 = static_cast<int>(std::nearbyint(res * I2)); v2 = std::max(-127, std::min(127, v2));
              p1[j] = static_cast<int8_t>(v1); p2[j] = static_cast<int8_t>(v2); s1 += v1; s2 += v2;
            }
            uint32_t w1[8], w2[8];
            std::memcpy(w1, p1, 32); std::memcpy(w2, p2, 32);
            int16_t g1[4] = {static_cast<int16_t>(s1), 0, 0, 0}, g2[4] = {static_cast<int16_t>(s2), 0, 0, 0};
            const uint8_t *blk = wr.data() + static_cast<size_t>(sb >> 3) * 46;
            const float t1 = kd::iq_sub_dot_q8(gr, kd::kIqXs, blk, sb & 7, w1, D1, g1);
            const float t2 = kd::iq_sub_dot_q8(gr, kd::kIqXs, blk, sb & 7, w2, D2, g2);
            acc += t1; acc += t2;
            mag += std::fabs(t1) + std::fabs(t2);
          }
          const double dev = graw_h[static_cast<size_t>(pair) * nc + col];
          emu_worst = std::max(emu_worst, std::fabs(dev - acc) / std::max(1e-30, static_cast<double>(mag)));
          ++emu_n;
        }
      }
      // down
      std::vector<float> yr(static_cast<size_t>(R) * hc), yq(yr.size());
      kd::pf_tp_q8_quant_act(q, pb, qa, R, inter, actin, nullptr);
      kd::pf_tp_down_q8(q, pb, qa, R, inter, hc, idx, tab.down, tab.dfmt, part_new, y_new);
      q.wait();
      q.memcpy(yr.data(), y_ref, yr.size() * 4);
      q.memcpy(yq.data(), y_new, yq.size() * 4).wait();
      const Cmp cy = compare(yr, yq);
      long det_g = 0, det_y = 0;
      if (keep_gq.empty()) { keep_gq = an; keep_yq = yq; }
      else {
        for (size_t i = 0; i < an.size(); ++i) det_g += std::memcmp(&an[i], &keep_gq[i], 4) != 0;
        for (size_t i = 0; i < yq.size(); ++i) det_y += std::memcmp(&yq[i], &keep_yq[i], 4) != 0;
      }
      const bool ok = qbad == 0 && trunc_differs > 0 && emu_worst <= 4e-6 && ca.nan == 0 && cy.nan == 0 && ca.rel_l2 <= 5e-3 && cy.rel_l2 <= 5e-3;
      std::printf("Q8 R=%4d quantiser: %ld elements, %ld mismatches vs host round-half-even (must be 0); ties %ld, elements where truncation would differ %ld (must be > 0) | "
                  "gate dot vs host emulation (48 elements): worst |dev-emu|/sum|terms| %.2e (<= 4e-6) | act vs exact relL2 %.3e | y vs exact relL2 %.3e | determinism vs R=%d: act %ld y %ld | %s\n",
                  R, qn, qbad, ties, trunc_differs, emu_worst, ca.rel_l2, cy.rel_l2, sorted_rows[0], det_g, det_y, ok && det_g == 0 && det_y == 0 ? "PASS" : "FAIL");
      std::printf("Q8 R=%4d times (best of %d, ms): quant+sort+gate/up+act %.3f, quant+down+combine %.3f = MoE/layer/card %.3f\n", R, iters, t_gu, t_dn, t_gu + t_dn);
      std::fflush(stdout);
      fails += !(ok && det_g == 0 && det_y == 0);
    }
    const auto qids = kd::pf_tp_q8_kernel_ids();
    for (size_t k = 0; k < qids.size(); ++k) {
      try {
        auto b = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {qids[k]});
        sycl::kernel kk = b.get_kernel(qids[k]);
        auto zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(kk);
        ze_kernel_properties_t pp{};
        pp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        zeKernelGetProperties(zk, &pp);
        std::printf("SPILL Q8 kernel %zu spillMemSize=%u privateMemSize=%u\n", k, pp.spillMemSize, pp.privateMemSize);
        fails += pp.spillMemSize != 0;
      } catch (std::exception &e) { std::printf("SPILL Q8 query failed: %s\n", e.what()); }
    }
    sycl::free(qscr, q);
  }
  {  // the bf16-wire down (pf_tp_down_bf16) on the same activations as bf16 bits must give the same y bits as the fp32 one
    const int R = rmax;
    const size_t n = static_cast<size_t>(R) * topk * inter;
    std::vector<float> af(n);
    q.memcpy(af.data(), actin, n * 4).wait();
    std::vector<uint16_t> ab(n);
    long inexact = 0;
    for (size_t i = 0; i < n; ++i) { uint32_t u; std::memcpy(&u, &af[i], 4); inexact += (u & 0xffffu) != 0; ab[i] = static_cast<uint16_t>(u >> 16); }
    uint16_t *a16 = sycl::malloc_device<uint16_t>(n, q);
    q.memcpy(a16, ab.data(), n * 2).wait();
    kd::pf_tp_down(q, pb, R, inter, hc, idx, tab.down, tab.dfmt, actin, part_new, y_new);
    std::vector<float> y1(static_cast<size_t>(R) * hc), y2(y1.size());
    q.memcpy(y1.data(), y_new, y1.size() * 4).wait();
    kd::pf_tp_down_bf16(q, pb, R, inter, hc, idx, tab.down, tab.dfmt, a16, part_new, y_new);
    q.memcpy(y2.data(), y_new, y2.size() * 4).wait();
    long diff = 0;
    for (size_t i = 0; i < y1.size(); ++i) diff += std::memcmp(&y1[i], &y2[i], 4) != 0;
    std::printf("bf16 wire down R=%d: act values not bf16-exact %ld (must be 0), y differs %ld of %zu (must be 0) %s\n", R, inexact, diff, y1.size(), inexact || diff ? "FAIL" : "PASS");
    fails += inexact != 0 || diff != 0;
    sycl::free(a16, q);
  }
  {  // IGC spill report through Level Zero (must be 0), as c747
    const char *names[3] = {"PfTpGateUpK", "PfTpDownK<f32>", "PfTpDownK<bf16>"};
    const auto ids = kd::pf_tp_kernel_ids();
    for (size_t k = 0; k < ids.size(); ++k) {
      try {
        auto b = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {ids[k]});
        sycl::kernel kk = b.get_kernel(ids[k]);
        auto zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(kk);
        ze_kernel_properties_t p{};
        p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
        zeKernelGetProperties(zk, &p);
        std::printf("SPILL %-12s spillMemSize=%u privateMemSize=%u\n", names[k], p.spillMemSize, p.privateMemSize);
        fails += p.spillMemSize != 0;
      } catch (std::exception &e) {
        std::printf("SPILL %s query failed: %s\n", names[k], e.what());
      }
    }
  }
  std::printf("BENCH %s (%d fails)\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
