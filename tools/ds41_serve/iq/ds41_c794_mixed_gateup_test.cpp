// c794 host test: routed gate/up with a per-expert gate/up format (iq-v2 pack: IQ1_XS or IQ2_XXS per expert) on REAL layer slices.
//   xenithium-ds41-c794-mixed-gateup --model DIR [--layer 0] [--rank 0] [--rows 1,2,5,8,16] [--cpu]
// Loads one layer's TP4 slice with the server's own iq_load_layer, then for a set of random picks (a mix of IQ2_XXS and IQ1_XS experts, duplicates across rows
// so the multi-row sharing is exercised) checks:
//   1. c676::iq_gate_up (the naive reference kernel, per-expert iqd::unit decode) against a CPU dequant reference built from iqd::iq2xxs_unit / iq1xs_unit
//      (double dots; the act values are bf16-rounded, so a few elements may land on the other bf16 neighbour: gate = rel L2 <= 1e-3, >= 99.5 % bit-equal);
//   2. c701::iq_gate_up_mr<8,true> and <8,false> BIT-EQUAL to c676 (all rows, all experts);
//   3. c763::pf_exact_gate_up<8,true> and <8,false> (grouped tiles) BIT-EQUAL to c676.
// Exit 1 on any failure.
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
#include "iq_loader.hpp"
#include "ds41/iq_pf_tp.hpp"
#include "iq_pf_exact.hpp"

namespace kd = xenithium::kernels::ds41;
namespace ld = xenithium::arch::ds41;

namespace {
class QAlloc final : public ld::DeviceAllocator {
 public:
  explicit QAlloc(sycl::queue &q) : q_(q) {}
  void *alloc(size_t bytes, size_t) override {
    void *p = sycl::malloc_device(bytes, q_);
    if (!p) throw std::runtime_error("QAlloc: out of device memory");
    return p;
  }
  void release(void *p) noexcept override { sycl::free(p, q_); }
  void copy_in(void *dst, const void *src, size_t bytes) override { q_.memcpy(dst, src, bytes).wait(); }
  const char *name() const override { return "c794-device"; }
 private:
  sycl::queue &q_;
};
uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
float bf2f(uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
}  // namespace

int main(int argc, char **argv) {
  std::string model;
  int layer = 0, rank = 0, ranks = 4;
  bool cpu = false;
  std::vector<int> rows_list{1, 2, 5, 8, 16};
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto nx = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
    if (a == "--model") model = nx();
    else if (a == "--layer") layer = std::atoi(nx().c_str());
    else if (a == "--rank") rank = std::atoi(nx().c_str());
    else if (a == "--cpu") cpu = true;
    else if (a == "--rows") {
      rows_list.clear();
      std::string s = nx();
      for (size_t p = 0; p < s.size();) { size_t q2 = s.find(',', p); if (q2 == std::string::npos) q2 = s.size(); rows_list.push_back(std::atoi(s.substr(p, q2 - p).c_str())); p = q2 + 1; }
    } else throw std::runtime_error("unknown arg " + a);
  }
  if (model.empty()) { std::fprintf(stderr, "usage: --model DIR [--layer L] [--rank r] [--rows a,b] [--cpu]\n"); return 2; }
  const int hidden = 5120, inter = 2304, topk = 6, E = 384, nc = inter / ranks, nblk = hidden / 256;
  const float limit = 10.f;
  const int rmax = *std::max_element(rows_list.begin(), rows_list.end());
  sycl::queue q = cpu ? sycl::queue{sycl::cpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}}
                      : sycl::queue{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  std::printf("c794 mixed gate/up test: device %s, layer %d rank %d/%d, nc %d\n", q.get_device().get_info<sycl::info::device::name>().c_str(), layer, rank, ranks, nc);
  QAlloc al(q);
  c676::IqStage st;
  c676::iq_load_layer(al, al, model, layer, E, hidden, inter, st, rank, ranks, false);
  const c676::IqLayer &lay = st.L.at(layer);
  std::printf("layer %d: %d experts with IQ2_XXS gate/up, down IQ2_XXS %d / IQ1_XS %d\n", layer, lay.n_gate_iq2, lay.n_down_iq2, lay.n_down_iq1);
  if (lay.n_gate_iq2 == 0) { std::printf("FAIL: this layer has no IQ2_XXS gate/up experts (wrong pack?)\n"); return 1; }
  const c676::IqTable &tab = lay.tab;
  // host copies: blob, pointer tables, formats
  std::vector<uint8_t> blob(lay.bytes), gfh(E);
  std::vector<const uint8_t *> pgh(E), puh(E);
  q.memcpy(blob.data(), lay.blob, lay.bytes);
  q.memcpy(pgh.data(), tab.gate, E * sizeof(void *));
  q.memcpy(puh.data(), tab.up, E * sizeof(void *));
  q.memcpy(gfh.data(), tab.gfmt, E).wait();
  std::vector<int> iq2, iq1;
  for (int e = 0; e < E; ++e) (gfh[e] == iqd::kIq2xxs ? iq2 : iq1).push_back(e);

  std::mt19937_64 rng(794);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> xh(static_cast<size_t>(rmax) * hidden);
  for (auto &v : xh) v = f2bf(nd(rng));
  uint16_t *x = sycl::malloc_device<uint16_t>(xh.size(), q);
  q.memcpy(x, xh.data(), xh.size() * 2).wait();
  float *lut = sycl::malloc_device<float>(2 * 1024 * 8, q);
  c701::iq_lut_build(q, lut).wait();
  void *scr = sycl::malloc_device(static_cast<size_t>(kd::pf_tp_scratch_bytes(topk, E, rmax)), q);
  const kd::PfTpBufs pb = kd::pf_tp_bind(scr, topk, E, rmax);

  int fails = 0;
  for (int pass = 0; pass < 3; ++pass)
    for (const int R : rows_list) {
      const size_t np = static_cast<size_t>(R) * topk;
      std::vector<int> idxh(np);
      std::vector<float> wh(np);
      // pass 0: random mix; pass 1: all picks IQ2_XXS experts; pass 2: a small shared pool (heavy duplicates across rows)
      std::vector<int> pool;
      if (pass == 2) while (pool.size() < 8) { const int c = pool.size() % 2 ? iq2[rng() % iq2.size()] : iq1[rng() % iq1.size()]; if (std::find(pool.begin(), pool.end(), c) == pool.end()) pool.push_back(c); }  // 8 DISTINCT experts (>= topk, so the pick loop cannot spin)
      for (int r = 0; r < R; ++r)
        for (int j = 0; j < topk; ++j) {
          int e;
          bool dup;
          do {
            e = pass == 1 ? iq2[rng() % iq2.size()] : pass == 2 ? pool[rng() % pool.size()] : static_cast<int>(rng() % E);
            dup = false;
            for (int k = 0; k < j; ++k) dup |= idxh[static_cast<size_t>(r) * topk + k] == e;
          } while (dup);
          idxh[static_cast<size_t>(r) * topk + j] = e;
          wh[static_cast<size_t>(r) * topk + j] = 0.1f + static_cast<float>(rng() % 1000) / 2000.f;
        }
      if (R >= 3) idxh[2 * topk + 4] = -1;  // a missing pick
      int *idx = sycl::malloc_device<int>(np, q);
      float *w = sycl::malloc_device<float>(np, q);
      q.memcpy(idx, idxh.data(), np * 4);
      q.memcpy(w, wh.data(), np * 4).wait();
      float *a_ref = sycl::malloc_device<float>(np * nc, q), *a_mr = sycl::malloc_device<float>(np * nc, q), *a_pf = sycl::malloc_device<float>(np * nc, q);
      q.memset(a_ref, 0, np * nc * 4); q.memset(a_mr, 0, np * nc * 4); q.memset(a_pf, 0, np * nc * 4).wait();
      c676::iq_gate_up(q, R, topk, hidden, nc, limit, x, idx, w, tab, a_ref);
      q.wait();
      std::vector<float> ref(np * nc), got(np * nc);
      q.memcpy(ref.data(), a_ref, ref.size() * 4).wait();
      // (1) CPU dequant reference
      {
        double se = 0, sr = 0;
        long eq = 0, tot = 0;
        std::vector<float> wg(32), wu(32);
        for (size_t s = 0; s < np; s += (np > 24 ? 5 : 1)) {  // sample slots (every slot when small)
          const int e = idxh[s];
          for (int col = 0; col < nc; col += 7) {
            float expect = 0.f;
            if (e >= 0) {
              const int fmt = gfh[e];
              const int bb = iqd::block_bytes(fmt);
              const uint8_t *rg = blob.data() + (pgh[e] - lay.blob) + static_cast<int64_t>(col) * nblk * bb;
              const uint8_t *ru = blob.data() + (puh[e] - lay.blob) + static_cast<int64_t>(col) * nblk * bb;
              const uint16_t *xr = xh.data() + (s / topk) * hidden;
              double g = 0, u = 0;
              for (int un = 0; un < nblk * 8; ++un) {
                iqd::unit(fmt, rg + static_cast<int64_t>(un >> 3) * bb, un & 7, wg.data());
                iqd::unit(fmt, ru + static_cast<int64_t>(un >> 3) * bb, un & 7, wu.data());
                for (int i = 0; i < 32; ++i) { const double xv = bf2f(xr[un * 32 + i]); g += wg[i] * xv; u += wu[i] * xv; }
              }
              expect = kd::swiglu_clamped_ref(static_cast<float>(g), static_cast<float>(u), limit, wh[s]);
            }
            const float have = ref[s * nc + col];
            se += (static_cast<double>(have) - expect) * (static_cast<double>(have) - expect);
            sr += static_cast<double>(expect) * expect;
            eq += std::memcmp(&have, &expect, 4) == 0;
            ++tot;
          }
        }
        const double rel = sr > 0 ? std::sqrt(se / sr) : std::sqrt(se);
        const bool ok = rel <= 1e-3 && static_cast<double>(eq) / tot >= 0.995;
        std::printf("pass %d R=%2d CPU dequant ref vs c676: rel L2 %.3g, bit-equal %.2f %% of %ld cells %s\n", pass, R, rel, 100.0 * eq / tot, tot, ok ? "PASS" : "FAIL");
        fails += !ok;
      }
      auto cmp = [&](const char *name, const float *dev) {
        q.memcpy(got.data(), dev, got.size() * 4).wait();
        long diff = 0;
        for (size_t i = 0; i < got.size(); ++i) if (idxh[i / nc] >= 0) diff += std::memcmp(&ref[i], &got[i], 4) != 0;  // pairs without a pick are not written by the grouped kernels
        std::printf("pass %d R=%2d %-28s vs c676: %ld differing floats %s\n", pass, R, name, diff, diff ? "FAIL" : "PASS (bit-equal)");
        fails += diff != 0;
      };
      for (int lutm = 1; lutm >= 0; --lutm) {
        q.memset(a_mr, 0, np * nc * 4).wait();
        for (int r0 = 0; r0 < R; r0 += 8) {
          const int rc = std::min(8, R - r0);
          if (lutm) c701::iq_gate_up_mr<8, true>(q, rc, topk, hidden, nc, limit, x + static_cast<int64_t>(r0) * hidden, idx + static_cast<int64_t>(r0) * topk, w + static_cast<int64_t>(r0) * topk, tab, a_mr + static_cast<int64_t>(r0) * topk * nc, lut);
          else c701::iq_gate_up_mr<8, false>(q, rc, topk, hidden, nc, limit, x + static_cast<int64_t>(r0) * hidden, idx + static_cast<int64_t>(r0) * topk, w + static_cast<int64_t>(r0) * topk, tab, a_mr + static_cast<int64_t>(r0) * topk * nc, nullptr);
        }
        q.wait();
        cmp(lutm ? "c701 multirow <8,LUT>" : "c701 multirow <8,decode>", a_mr);
      }
      for (int lutm = 1; lutm >= 0; --lutm) {
        q.memset(a_pf, 0, np * nc * 4).wait();
        kd::pf_tp_sort(q, pb, R, idx);
        if (lutm) c763::pf_exact_gate_up<8, true>(q, pb, R, topk, hidden, nc, limit, x, w, tab, a_pf, lut);
        else c763::pf_exact_gate_up<8, false>(q, pb, R, topk, hidden, nc, limit, x, w, tab, a_pf, nullptr);
        q.wait();
        cmp(lutm ? "c763 pf_exact <8,LUT>" : "c763 pf_exact <8,decode>", a_pf);
      }
      sycl::free(idx, q); sycl::free(w, q); sycl::free(a_ref, q); sycl::free(a_mr, q); sycl::free(a_pf, q);
    }
  std::printf("c794 mixed gate/up test: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
