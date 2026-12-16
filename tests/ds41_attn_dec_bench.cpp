// Xenithium · ds41 c733: ONE-CARD microbenchmark + identity gate of the decode attention kernels at the real DeepSeek-1214 shapes
// (64 heads = 4 head groups on one card (PP4 / TP1), 128 window + top-512 selected compressed rows, ratio-2 pools, indexer 32 x 128, top-512).
//   * core: today's attn_core_fast (part + merge, 2 launches) vs attn_core_dec (exact fma phases; fused merge = 1 launch, and unfused) at R = 1 and R = 3
//     (decode and MTP verify), selected rows from a random ascending set, window ring full; with and without fq_o; window-only (layers 0, 1) and partly
//     filled pools. Identity = bytes of `out` AND of the partials equal (memcmp), repeated many times for the fused path (race check).
//   * indexer / compressor decode kernels (today's, for the profile): idx_q, idx_score_fast, idx_select_fast at widths of 4K .. 1M contexts, compress +
//     state_save + idx_key at R = 1.
// Times are back-to-back batched device time per call on an in-order queue (c501b convention, includes the launch gap) and, for one layer-like call,
// single submit + wait. Random data stands in for the KV rows (the core has no weights). GPU label, not a default host gate.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

#include <sycl/sycl.hpp>

#include "ds41/attn.hpp"
#include "ds41/attn_index_fast.hpp"

using namespace xenithium::kernels::ds41;
namespace A = xenithium::ds41::attn;

static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return static_cast<uint16_t>(u >> 16); }
static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static sycl::queue *gq;
// back-to-back batched us per call, and single submit+wait us (median of 50)
static void timeit(const char *name, const std::function<sycl::event()> &f, int reps = 200) {
  for (int i = 0; i < 20; ++i) f();
  gq->wait();
  double t0 = now_us();
  for (int i = 0; i < reps; ++i) f();
  gq->wait();
  const double b2b = (now_us() - t0) / reps;
  std::vector<double> one;
  for (int i = 0; i < 50; ++i) { double a = now_us(); f().wait(); one.push_back(now_us() - a); }
  std::sort(one.begin(), one.end());
  std::printf("TIME %-58s b2b %8.1f us   single %8.1f us\n", name, b2b, one[one.size() / 2]);
  std::fflush(stdout);
}

template <class T> static T *dev(const std::vector<T> &h) { T *p = sycl::malloc_device<T>(h.size(), *gq); gq->memcpy(p, h.data(), h.size() * sizeof(T)).wait(); return p; }
template <class T> static std::vector<T> host(const T *d, size_t n) { std::vector<T> h(n); gq->memcpy(h.data(), d, n * sizeof(T)).wait(); return h; }

int main(int argc, char **argv) {
  const bool quick = argc > 1 && !std::strcmp(argv[1], "quick");
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  gq = &q;
  std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
  std::mt19937_64 rng(0xc733);
  std::normal_distribution<float> nd(0.f, 1.f);
  int fails = 0;
  const std::vector<float> invv = A::inv_freq_f32(64, 160000.0, 65536, 16.0, 32.0, 1.0);
  float *dinv = dev(invv);

  // ---------------------------------------------------------------- core
  struct Case { const char *name; int R; bool window_only; int ncid; bool fq_o; int hgroups; int nsplit; int npool = 4096; int64_t pos = 8190; bool fp4 = false; };
  std::vector<Case> cases = {
      {"ratio layer R=1 ncid=512", 1, false, 512, false, 4, 5},
      {"TP4 shape: ratio layer R=1 ncid=512, 1 head group", 1, false, 512, false, 1, 5},
      {"TP4 shape: ratio layer R=3 ncid=512, 1 head group", 3, false, 512, true, 1, 5},
      {"ratio layer R=3 ncid=512", 3, false, 512, false, 4, 5},
      {"ratio layer R=1 ncid=512 fq_o", 1, false, 512, true, 4, 5},
      {"ratio layer R=3 ncid=512 fq_o", 3, false, 512, true, 4, 5},
      {"ratio layer R=1 ncid=300 (part filled)", 1, false, 300, false, 4, 5},
      {"window-only R=1 (layers 0,1)", 1, true, 0, false, 4, 5},
      {"window-only R=3", 3, true, 0, false, 4, 5},
      {"ratio layer R=1 nsplit 10", 1, false, 512, false, 4, 10},
      {"ratio layer R=1 hgroups 1 (TP4)", 1, false, 512, false, 1, 5},
      {"1M ctx R=1 bf16 pool 524288 rows, pos 1048570", 1, false, 512, true, 4, 5, 524288, 1048570, false},
      {"1M ctx R=3 bf16 pool 524288 rows, pos 1048570", 3, false, 512, true, 4, 5, 524288, 1048570, false},
  };
  for (const Case &c : cases) {
    const int R = c.R, HG = c.hgroups, NPOOL = c.npool;
    if (quick && NPOOL > 100000) continue;
    std::vector<uint16_t> hq(static_cast<size_t>(R) * HG * 16 * 512), hring(static_cast<size_t>(128) * 512), hpool(static_cast<size_t>(NPOOL) * 512);
    for (auto &x : hq) x = bf(nd(rng) * 1.5f);
    for (auto &x : hring) x = bf(nd(rng) * 1.5f);
    for (auto &x : hpool) x = bf((static_cast<int>(rng() & 0xffff) - 32768) / 16384.f);
    std::vector<int32_t> hcid(static_cast<size_t>(R) * 512, -1), hn(R, 0);
    for (int t = 0; t < R; ++t) {
      const int n = c.window_only ? 0 : c.ncid;
      std::vector<int32_t> all(n);
      for (auto &x : all) x = static_cast<int32_t>(rng() % NPOOL);
      std::sort(all.begin(), all.end()); all.erase(std::unique(all.begin(), all.end()), all.end());
      while (static_cast<int>(all.size()) < n) { const int32_t x = static_cast<int32_t>(rng() % NPOOL); if (!std::binary_search(all.begin(), all.end(), x)) { all.push_back(x); std::sort(all.begin(), all.end()); } }
      for (int i = 0; i < n; ++i) hcid[static_cast<size_t>(t) * 512 + i] = all[i];
      hn[t] = n;
    }
    std::vector<int64_t> hpos(R); for (int t = 0; t < R; ++t) hpos[t] = c.pos + t;
    std::vector<float> hsink(HG * 16); for (auto &x : hsink) x = nd(rng);
    const size_t outn = static_cast<size_t>(R) * HG * 16 * 512, parts = static_cast<size_t>(R) * HG * c.nsplit;
    auto dq = dev(hq); auto dring = dev(hring); auto dpool = dev(hpool); auto dcid = dev(hcid); auto dn = dev(hn); auto dpos = dev(hpos); auto dsink = dev(hsink);
    auto out1 = sycl::malloc_device<uint16_t>(outn, q), out2 = sycl::malloc_device<uint16_t>(outn, q), out3 = sycl::malloc_device<uint16_t>(outn, q);
    auto po = sycl::malloc_device<float>(parts * 16 * 512, q); auto pm = sycl::malloc_device<float>(parts * 16 * 2, q);
    A::CoreArgs a;
    a.tokens = R; a.hgroups = HG; a.nsplit = c.nsplit; a.q = dq; a.pos = dpos; a.win_ring = true; a.win = dring; a.win_tok_stride = 0;
    uint8_t *pq = nullptr, *ps = nullptr;
    if (!c.window_only) {
      a.pool_tok_stride = 0; a.cid = dcid; a.cid_w = 512; a.ncid = dn;
      a.pool = dpool;  // c738: this tree has no nvfp4 pool (c715); bf16 pool only
    }
    a.sink = dsink; a.inv = dinv; a.round_p = true; a.inv_rope = true; a.fq_o = c.fq_o;
    a.part_o = po; a.part_m = pm; a.part_l = pm + parts * 16;
    A::CoreArgs a1 = a; a1.out = out1;
    attn_core_fast(q, a1).wait();
    const auto ref = host(out1, outn);
    const auto refpo = host(po, parts * 16 * 512);
    const int reps = quick ? 20 : 200;
    char nm[200];
    std::snprintf(nm, sizeof nm, "core fast (today, 2 launches)  %s", c.name); timeit(nm, [&] { return attn_core_fast(q, a1); });
    struct V { int var, lb; };
    const std::vector<V> vs = c.hgroups == 4 && c.nsplit == 5 && !c.fq_o && !c.window_only && c.ncid == 512 ? std::vector<V>{{1, 0}, {1, 4}, {3, 4}, {7, 0}, {7, 4}}
                                                                                                         : std::vector<V>{{0, 0}, {7, 4}};
    for (const V v : vs) {
      A::CoreArgs av = a; av.out = out2; q.memset(out2, 0, outn * 2).wait();
      q.memset(po, 0, parts * 16 * 512 * 4).wait();
      attn_core_dec(q, av, v.var, v.lb).wait();
      const bool same = std::memcmp(ref.data(), host(out2, outn).data(), outn * 2) == 0 && std::memcmp(refpo.data(), host(po, parts * 16 * 512).data(), refpo.size() * 4) == 0;
      int badn = 0;
      for (int r = 0; r < reps && same; ++r) {  // race / determinism: the output buffer is wiped each time
        q.memset(out2, 0, outn * 2).wait();
        attn_core_dec(q, av, v.var, v.lb).wait();
        if (std::memcmp(ref.data(), host(out2, outn).data(), outn * 2) != 0) ++badn;
      }
      std::printf("IDENT core var=%2d lb=%d %-40s %s (%d/%d bad)\n", v.var, v.lb, c.name, same && badn == 0 ? "PASS" : "FAIL", badn, reps);
      if (!(same && badn == 0)) ++fails;
      std::snprintf(nm, sizeof nm, "core dec var=%2d lb=%d  %s", v.var, v.lb, c.name);
      timeit(nm, [&] { return attn_core_dec(q, av, v.var, v.lb); });
    }
    for (void *p : std::initializer_list<void *>{dq, dring, dpool, dcid, dn, dpos, dsink, out1, out2, out3, po, pm, pq, ps}) sycl::free(p, q);
  }
  // empty-kernel launch floor
  { auto *x = sycl::malloc_device<int>(16, q); timeit("empty kernel (launch floor)", [&] { return q.parallel_for(sycl::range<1>(16), [=](sycl::id<1> i) { x[i] = 1; }); }); sycl::free(x, q); }

  // ---------------------------------------------------------------- indexer / compressor (today's kernels)
  for (int R : {1, 3}) {
    for (int W : {2048, 16384, 65536, 524288}) {
      if (quick && W > 16384) continue;
      const int stride = ((W + 127) / 128) * 128;
      std::vector<uint16_t> hq(static_cast<size_t>(R) * 32 * 128), hw(static_cast<size_t>(R) * 32), hk(static_cast<size_t>(W) * 128);
      for (auto &x : hq) x = bf(nd(rng) * 0.3f);
      for (auto &x : hw) x = bf(std::fabs(nd(rng)));
      for (auto &x : hk) x = bf(nd(rng) * 0.3f);
      std::vector<int32_t> hv(R); for (int t = 0; t < R; ++t) hv[t] = W - R + 1 + t;
      auto dq = dev(hq); auto dw = dev(hw); auto dk = dev(hk); auto dv = dev(hv);
      auto ds = sycl::malloc_device<float>(static_cast<size_t>(R) * stride, q);
      const int64_t tmst = (stride + 15) / 16;
      auto tm = sycl::malloc_device<uint32_t>(static_cast<size_t>(R) * tmst, q);
      auto ids = sycl::malloc_device<int32_t>(static_cast<size_t>(R) * 512, q); auto nv = sycl::malloc_device<int32_t>(R, q);
      A::IdxScoreArgs sa; sa.tokens = R; sa.q = dq; sa.w = dw; sa.wscale = 1.0f / std::sqrt(128.f) / std::sqrt(32.f); sa.keys = dk; sa.keys_tok_stride = 0; sa.width = W; sa.visible = dv; sa.score = ds; sa.stride = stride;
      A::SelectArgs se; se.tokens = R; se.score = ds; se.stride = stride; se.width = W; se.visible = dv; se.topk = 512; se.ids = ids; se.nvalid = nv;
      char nm[160];
      std::snprintf(nm, sizeof nm, "idx score_fast  R=%d width=%d", R, W); timeit(nm, [&] { return attn_idx_score_fast(q, sa, tm, nullptr, nullptr); });
      std::snprintf(nm, sizeof nm, "idx select_fast R=%d width=%d", R, W); timeit(nm, [&] { return attn_idx_select_fast(q, se, tm, nullptr); });
      for (void *p : std::initializer_list<void *>{dq, dw, dk, dv, ds, tm, ids, nv}) sycl::free(p, q);
    }
    // idx_q rope + fp4
    std::vector<uint16_t> hq(static_cast<size_t>(R) * 32 * 128); for (auto &x : hq) x = bf(nd(rng));
    std::vector<int64_t> hp(R, 8191); auto dq = dev(hq); auto dp = dev(hp);
    A::IdxQArgs qa; qa.tokens = R; qa.q = dq; qa.pos = dp; qa.inv = dinv; qa.fq_fp4 = true;
    char nm[160]; std::snprintf(nm, sizeof nm, "idx_q rope+fp4 R=%d", R); timeit(nm, [&] { return attn_idx_q(q, qa); });
    sycl::free(dq, q); sycl::free(dp, q);
  }
  { // compressor ratio 2, R=1, group completes (pos0 odd) / not
    for (int64_t pos0 : {int64_t(8191), int64_t(8190)}) {
      std::vector<float> hkv(512), hsc(512), hst(2 * 512), hss(2 * 512), hnw(512, 1.0f);
      for (auto &x : hkv) x = nd(rng); for (auto &x : hsc) x = nd(rng); for (auto &x : hst) x = nd(rng); for (auto &x : hss) x = nd(rng);
      auto dkv = dev(hkv); auto dsc = dev(hsc); auto dst = dev(hst); auto dss = dev(hss); auto dnw = dev(hnw);
      auto pool = sycl::malloc_device<uint16_t>(static_cast<size_t>(8192) * 512, q); auto lat = sycl::malloc_device<uint16_t>(512 * 4, q);
      A::CompressArgs ca; ca.ratio = 2; ca.pos0 = pos0; ca.n = 1; ca.kv = dkv; ca.score = dsc; ca.st_kv = dst; ca.st_score = dss; ca.norm_w = dnw; ca.eps = 1e-20f; ca.inv = dinv; ca.fq_fp4 = true; ca.pool = pool; ca.latent = lat;
      char nm[160];
      std::snprintf(nm, sizeof nm, "compress ratio2 R=1 pos0=%lld (%s)", (long long)pos0, A::comp_groups(ca) ? "group completes" : "no group"); timeit(nm, [&] { return attn_compress(q, ca); });
      std::snprintf(nm, sizeof nm, "comp_state_save ratio2 R=1 pos0=%lld", (long long)pos0); timeit(nm, [&] { return attn_comp_state_save(q, ca); });
      std::vector<uint16_t> hwk(128 * 512); for (auto &x : hwk) x = bf(nd(rng) * 0.05f);
      std::vector<float> hkn(128, 1.0f);
      auto dwk = dev(hwk); auto dkn = dev(hkn); auto ik = sycl::malloc_device<uint16_t>(static_cast<size_t>(8192) * 128, q);
      if (A::comp_groups(ca)) {
        A::IdxKeyArgs ia; ia.groups = A::comp_groups(ca); ia.ratio = 2; ia.j0 = A::comp_first_group(ca); ia.latent = lat; ia.wk = dwk; ia.knorm = dkn; ia.eps = 1e-20f; ia.inv = dinv; ia.fq_fp4 = true; ia.index_k = ik;
        timeit("idx_key R=1 (1 group)", [&] { return attn_idx_key(q, ia); });
      }
      for (void *p : std::initializer_list<void *>{dkv, dsc, dst, dss, dnw, pool, lat, dwk, dkn, ik}) sycl::free(p, q);
    }
  }
  // ---------------------------------------------------------------- small decode kernels: today's vs _dec, bytes compared
  {
    for (int R : {1, 3}) for (bool fq : {true, false}) {
      std::vector<uint16_t> hq(static_cast<size_t>(R) * 32 * 128); for (auto &x : hq) x = bf(nd(rng) * 2.f);
      std::vector<int64_t> hp(R); for (int t = 0; t < R; ++t) hp[t] = 1000003 + 7 * t;
      auto d1 = dev(hq), d2 = dev(hq); auto dp = dev(hp);
      A::IdxQArgs qa; qa.tokens = R; qa.pos = dp; qa.inv = dinv; qa.fq_fp4 = fq;
      qa.q = d1; attn_idx_q(q, qa).wait(); qa.q = d2; attn_idx_q_dec(q, qa).wait();
      const bool same = host(d1, hq.size()) == host(d2, hq.size());
      std::printf("IDENT idx_q R=%d fq=%d %s\n", R, fq, same ? "PASS" : "FAIL"); if (!same) ++fails;
      qa.q = d1; char nm[100]; std::snprintf(nm, sizeof nm, "idx_q_dec R=%d fq=%d (vs idx_q above)", R, fq); timeit(nm, [&] { return attn_idx_q_dec(q, qa); });
      sycl::free(d1, q); sycl::free(d2, q); sycl::free(dp, q);
    }
    for (int ratio : {2, 1}) for (int64_t pos0 : {int64_t(8191), int64_t(8190)}) for (int n : {1, 3}) {
      std::vector<float> hkv(static_cast<size_t>(n) * 512), hsc(static_cast<size_t>(n) * 512), hst(2 * 512), hss(2 * 512), hnw(512);
      for (auto &x : hkv) x = nd(rng); for (auto &x : hsc) x = nd(rng); for (auto &x : hst) x = nd(rng); for (auto &x : hss) x = nd(rng); for (auto &x : hnw) x = 0.5f + std::fabs(nd(rng));
      auto dkv = dev(hkv); auto dsc = dev(hsc); auto dst = dev(hst); auto dss = dev(hss); auto dnw = dev(hnw);
      const size_t PR = 1 << 24;  // c738: the kernels index the pool by the ABSOLUTE group (no row_base in this tree)
      auto p1 = sycl::malloc_device<uint16_t>(PR, q), p2 = sycl::malloc_device<uint16_t>(PR, q), l1 = sycl::malloc_device<uint16_t>(8 * 512, q), l2 = sycl::malloc_device<uint16_t>(8 * 512, q);
      q.memset(p1, 0, PR * 2); q.memset(p2, 0, PR * 2); q.memset(l1, 0, 8 * 1024); q.memset(l2, 0, 8 * 1024); q.wait();
      A::CompressArgs ca; ca.ratio = ratio; ca.pos0 = pos0; ca.n = n; ca.kv = dkv; ca.score = ratio > 1 ? dsc : nullptr; ca.st_kv = ratio > 1 ? dst : nullptr; ca.st_score = ratio > 1 ? dss : nullptr; ca.norm_w = dnw; ca.eps = 1e-20f; ca.inv = dinv; ca.fq_fp4 = true;
      const int ng = A::comp_groups(ca);
      ca.pool = p1; ca.latent = l1; attn_compress(q, ca).wait(); ca.pool = p2; ca.latent = l2; attn_compress_dec(q, ca).wait();
      const bool same = host(p1, PR) == host(p2, PR) && host(l1, 8 * 512) == host(l2, 8 * 512);
      std::printf("IDENT compress ratio=%d pos0=%lld n=%d groups=%d %s\n", ratio, (long long)pos0, n, ng, same ? "PASS" : "FAIL"); if (!same) ++fails;
      if (ng > 0) {  // idx_key on the latents just produced
        std::vector<uint16_t> hwk(128 * 512); for (auto &x : hwk) x = bf(nd(rng) * 0.05f);
        std::vector<float> hkn(128); for (auto &x : hkn) x = 0.5f + std::fabs(nd(rng));
        auto dwk = dev(hwk); auto dkn = dev(hkn);
        const size_t KN = static_cast<size_t>(A::comp_first_group(ca) + ng + 1) * 128;
        auto k1 = sycl::malloc_device<uint16_t>(KN, q), k2 = sycl::malloc_device<uint16_t>(KN, q);
        q.memset(k1, 0, KN * 2); q.memset(k2, 0, KN * 2); q.wait();
        for (bool fq : {true, false}) {
          A::IdxKeyArgs ia; ia.groups = ng; ia.ratio = ratio; ia.j0 = A::comp_first_group(ca); ia.latent = l1; ia.wk = dwk; ia.knorm = dkn; ia.eps = 1e-20f; ia.inv = dinv; ia.fq_fp4 = fq;
          ia.index_k = k1; attn_idx_key(q, ia).wait(); ia.index_k = k2; attn_idx_key_dec(q, ia).wait();
          const bool s2 = host(k1, KN) == host(k2, KN);
          std::printf("IDENT idx_key ratio=%d pos0=%lld groups=%d fq=%d %s\n", ratio, (long long)pos0, ng, fq, s2 ? "PASS" : "FAIL"); if (!s2) ++fails;
        }
        if (n == 1 && ratio == 2 && pos0 == 8191) { A::IdxKeyArgs ia; ia.groups = 1; ia.ratio = 2; ia.j0 = A::comp_first_group(ca); ia.latent = l1; ia.wk = dwk; ia.knorm = dkn; ia.eps = 1e-20f; ia.inv = dinv; ia.fq_fp4 = true; ia.index_k = k2;
          timeit("idx_key_dec R=1 (1 group) (vs idx_key above)", [&] { return attn_idx_key_dec(q, ia); }); }
        for (void *p : std::initializer_list<void *>{dwk, dkn, k1, k2}) sycl::free(p, q);
      }
      if (n == 1 && ratio == 2 && pos0 == 8191) { ca.pool = p2; ca.latent = l2; timeit("compress_dec ratio2 R=1 group completes (vs compress above)", [&] { return attn_compress_dec(q, ca); }); }
      for (void *p : std::initializer_list<void *>{dkv, dsc, dst, dss, dnw, p1, p2, l1, l2}) sycl::free(p, q);
    }
  }
  std::printf("%s fails=%d\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
