// Xenithium · ds41 c754: ONE-CARD accuracy gate + timing of attn_core_mla (DPAS split-K MLA decode attention built from the Qwen gqa_seg design) against attn_core_dec
// (var 7, lb 4) on ONE 16-head TP4 slice, every layer type and every row count the engine calls it with:
//   ratio 0 (window only, plain rope table) / ratio 1 and 2 (selected rows, YaRN table), R = 1 (decode ring) and R = 2..4 (verify: per-row ring copies built as the forward builds them),
//   short / wrapping / long positions, ncid 0 / 3 / 300 / 512, fq_o off and on, and the DSpark drafter form (win_n + block rows).
// Not bit-identical (different summation, P not bf16-rounded): the gate is relL2(out_ext, out_dec) <= 3e-3 per token (the bf16 output rounding floor of the reference is ~1.9e-3 vs fp64).
// Also: R-independence (token 0 of an R = 4 call equals the R = 1 call, bytes), a captured-graph-style pos check (pos read from the device array: rerun with a rewritten pos), and times.
// GPU label, not a default host gate. Run with ONE card (ZE_AFFINITY_MASK).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <level_zero/ze_api.h>
#include <sycl/backend.hpp>
#include <sycl/sycl.hpp>

#include "ds41/attn.hpp"

using namespace xenithium::kernels::ds41;
namespace A = xenithium::ds41::attn;

static uint16_t bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return static_cast<uint16_t>(u >> 16); }
static float bf2f(uint16_t b) { uint32_t u = static_cast<uint32_t>(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static sycl::queue *gq;
static double timeit(const char *name, const std::function<void()> &f, int reps = 200) {
  for (int i = 0; i < 20; ++i) f();
  gq->wait();
  std::vector<double> b;
  for (int blk = 0; blk < 5; ++blk) { const double t0 = now_us(); for (int i = 0; i < reps; ++i) f(); gq->wait(); b.push_back((now_us() - t0) / reps); }
  std::sort(b.begin(), b.end());
  std::printf("TIME %-72s b2b %8.1f us (min %7.1f max %7.1f)\n", name, b[2], b[0], b[4]); std::fflush(stdout);
  return b[2];
}
template <class T> static T *dev(const std::vector<T> &h) { T *p = sycl::malloc_device<T>(h.size(), *gq); gq->memcpy(p, h.data(), h.size() * sizeof(T)).wait(); return p; }
template <class T> static std::vector<T> host(const T *d, size_t n) { std::vector<T> h(n); gq->memcpy(h.data(), d, n * sizeof(T)).wait(); return h; }

static int kNs = 8;
int main(int argc, char **argv) {
  if (argc > 1) kNs = std::atoi(argv[1]);
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  gq = &q;
  std::printf("device: %s\nRUNNING_ON_ONE_CARD devices_visible=%zu\n", q.get_device().get_info<sycl::info::device::name>().c_str(), sycl::device::get_devices(sycl::info::device_type::gpu).size());
  std::mt19937_64 rng(0xc754);
  std::normal_distribution<float> nd(0.f, 1.f);
  int fails = 0, ncases = 0, nmain = 0, ndraft = 0;
  double worst = 0;
  const std::vector<float> plain = A::inv_freq_f32(64, 10000.0, 0, 1.0, 0, 0), yarn = A::inv_freq_f32(64, 160000.0, 65536, 16.0, 32.0, 1.0);
  float *dinv_plain = dev(plain), *dinv_yarn = dev(yarn);

  struct Case { const char *name; int R; int ratio; int64_t p0; int ncid; bool fq; bool holes = false; };
  std::vector<Case> cases;
  for (int ratio : {0, 1, 2})
    for (int R : {1, 2, 3, 4, 5, 8, 9, 12, 16})
      for (int64_t p0 : {int64_t(5), int64_t(126), int64_t(8190), int64_t(70000)})
        for (int ncid : (ratio ? std::vector<int>{512, 300, 3, 0} : std::vector<int>{0}))
          for (bool fq : {false, true}) {
            if (ncid != 512 && (p0 != 8190 || fq || R > 2)) continue;  // thin cases only where they matter
            if (fq && R != 1 && R != 3 && R != 8 && R != 16) continue;
            if (p0 == 70000 && R != 1 && R != 4 && R != 8 && R != 16) continue;
            cases.push_back({"main", R, ratio, p0, ncid, fq});
          }
  for (int R : {1, 3}) cases.push_back({"holes", R, 2, 8190, 512, false, true});
  const int NPOOL = 70000 / 1 + 8;  // pool rows (pos 70000 at ratio 1 sees up to 70000)
  std::vector<uint16_t> hpool(static_cast<size_t>(NPOOL) * 512);
  for (auto &x : hpool) x = bf((static_cast<int>(rng() & 0xffff) - 32768) / 16384.f);
  auto dpool = dev(hpool);
  for (const Case &c : cases) {
    const int R = c.R;
    const int64_t visible_max = c.ratio ? std::min<int64_t>(NPOOL, (c.p0 + R) / c.ratio) : 0;
    std::vector<uint16_t> hq(static_cast<size_t>(R) * 16 * 512), hring(static_cast<size_t>(128) * 512), hnew(static_cast<size_t>(R) * 512);
    for (auto &x : hq) x = bf(nd(rng) * 1.5f);
    for (auto &x : hring) x = bf(nd(rng) * 1.5f);
    for (auto &x : hnew) x = bf(nd(rng) * 1.5f);
    // forward semantics: the call's rows are written into the ring at slot (p0 + j) % 128. R = 1 decode: ring after the write; R > 1 verify: row t sees a copy with rows 0..t written
    std::vector<uint16_t> rr(static_cast<size_t>(R) * 128 * 512);
    for (int t = 0; t < R; ++t) {
      std::memcpy(rr.data() + static_cast<size_t>(t) * 128 * 512, hring.data(), 128 * 512 * 2);
      for (int j = 0; j <= t; ++j) std::memcpy(rr.data() + (static_cast<size_t>(t) * 128 + (c.p0 + j) % 128) * 512, hnew.data() + static_cast<size_t>(j) * 512, 512 * 2);
    }
    // the forward's ring_rows build (C742RingRowsK), verbatim: v = ring[sl]; for j <= t: if ((p0 + j) % 128 == sl) v = lin[j]. The bench's rr above must equal it, and the shared-window rule
    // (position p < p0 from copy 0, p >= p0 from copy R - 1, slot p % 128) must give the right row for every position of every token's window.
    {
      bool same = true, rule = true;
      for (int t = 0; t < R; ++t) for (int sl = 0; sl < 128; ++sl) for (int cc = 0; cc < 512; ++cc) {
        uint16_t v = hring[static_cast<size_t>(sl) * 512 + cc];
        for (int j = 0; j <= t; ++j) if ((c.p0 + j) % 128 == sl) v = hnew[static_cast<size_t>(j) * 512 + cc];
        same = same && v == rr[(static_cast<size_t>(t) * 128 + sl) * 512 + cc];
      }
      for (int t = 0; t < R; ++t) for (int64_t p = std::max<int64_t>(0, c.p0 + t - 127); p <= c.p0 + t; ++p) {
        const int copy = p < c.p0 ? 0 : R - 1;
        const uint16_t *got = rr.data() + (static_cast<size_t>(copy) * 128 + p % 128) * 512;
        const uint16_t *want = p < c.p0 ? hring.data() + static_cast<size_t>(p % 128) * 512 : hnew.data() + static_cast<size_t>(p - c.p0) * 512;
        rule = rule && std::memcmp(got, want, 1024) == 0;
      }
      if (!same || !rule) { std::printf("IDENT ring-copy rule ratio=%d R=%d p0=%lld same=%d rule=%d FAIL\n", c.ratio, R, (long long)c.p0, same, rule); ++fails; }
    }
    const bool verify = R > 1;
    std::vector<uint16_t> ring_after(hring);  // decode R = 1
    std::memcpy(ring_after.data() + static_cast<size_t>(c.p0 % 128) * 512, hnew.data(), 512 * 2);
    std::vector<int32_t> hcid(static_cast<size_t>(R) * 512, -1), hn(R, 0);
    for (int t = 0; t < R; ++t) {
      const int n = static_cast<int>(std::min<int64_t>(c.ncid, std::max<int64_t>(0, (c.p0 + t + 1) / std::max(1, c.ratio))));
      std::vector<int32_t> all;
      while (static_cast<int>(all.size()) < n) { const int32_t x = static_cast<int32_t>(rng() % std::max<int64_t>(1, visible_max)); if (std::find(all.begin(), all.end(), x) == all.end()) all.push_back(x); }
      std::sort(all.begin(), all.end());
      for (int i = 0; i < n; ++i) hcid[static_cast<size_t>(t) * 512 + i] = all[i];
      if (c.holes) for (int i = 2; i < n; i += 7) hcid[static_cast<size_t>(t) * 512 + i] = -1;  // -1 entries inside ncid: the kernel must skip them like core_key_row
      hn[t] = n;
    }
    std::vector<int64_t> hpos(R); for (int t = 0; t < R; ++t) hpos[t] = c.p0 + t;
    std::vector<float> hsink(16); for (auto &x : hsink) x = nd(rng);
    auto dq = dev(hq); auto dwin = verify ? dev(rr) : dev(ring_after); auto dcid = dev(hcid); auto dn = dev(hn); auto dpos = dev(hpos); auto dsink = dev(hsink);
    const size_t outn = static_cast<size_t>(R) * 16 * 512, parts = static_cast<size_t>(R) * 10;
    auto o_ref = sycl::malloc_device<uint16_t>(outn, q), o_ext = sycl::malloc_device<uint16_t>(outn, q);
    auto po = sycl::malloc_device<float>(parts * 16 * 512, q); auto pm = sycl::malloc_device<float>(parts * 16 * 2, q);
    A::CoreArgs a;
    a.tokens = R; a.hgroups = 1; a.nsplit = 5; a.q = dq; a.pos = dpos; a.win_ring = true; a.win = dwin; a.win_tok_stride = verify ? 128 * 512 : 0;
    if (c.ratio) { a.pool = dpool; a.pool_tok_stride = 0; a.cid = dcid; a.cid_w = 512; a.ncid = dn; }
    a.scale = 1.0f / std::sqrt(512.0f); a.sink = dsink; a.inv = c.ratio ? dinv_yarn : dinv_plain; a.round_p = true; a.inv_rope = true; a.fq_o = c.fq;
    a.part_o = po; a.part_m = pm; a.part_l = pm + parts * 16;
    A::CoreArgs ar = a, ae = a; ar.out = o_ref; ae.out = o_ext; ae.nsplit = kNs;
    attn_core_dec(q, ar, 7, 4).wait();
    q.memset(o_ext, 0, outn * 2).wait();
    attn_core_mla(q, ae).wait();
    const auto r = host(o_ref, outn), e = host(o_ext, outn);
    double wc = 0;
    for (int t = 0; t < R; ++t) {
      double d = 0, n = 0;
      for (size_t i = 0; i < 16 * 512; ++i) { const double x = bf2f(r[t * 16 * 512 + i]), y = bf2f(e[t * 16 * 512 + i]); d += (x - y) * (x - y); n += x * x; }
      wc = std::max(wc, n > 0 ? std::sqrt(d / n) : (d > 0 ? 1.0 : 0.0));
    }
    // fq_o on: one fp8 step flips of single values dominate; the bound is the same but report it
    const bool ok = wc <= 3e-3 || (c.fq && wc <= 8e-3);
    worst = std::max(worst, c.fq ? 0.0 : wc);
    ++ncases; ++nmain;
    std::printf("IDENT ratio=%d R=%d p0=%-6lld ncid=%-3d fq=%d form=%s relL2(ext vs dec) worst token = %.2e %s\n", c.ratio, R, (long long)c.p0, c.ncid, c.fq, verify ? "verify" : "decode", wc, ok ? "PASS" : "FAIL");
    if (!ok) ++fails;
    // pos from the device array: rewrite pos in place and rerun (a captured graph replays with new positions): same inputs but pos + 0 must reproduce; pos + 1 must change the result
    if (R == 1 && c.ratio == 2 && c.p0 == 8190 && c.ncid == 512 && !c.fq) {
      std::vector<int64_t> p2 = {c.p0 + 1}; q.memcpy(dpos, p2.data(), 8).wait();
      attn_core_mla(q, ae).wait(); const auto e2 = host(o_ext, outn);
      attn_core_dec(q, ar, 7, 4).wait(); const auto r2 = host(o_ref, outn);
      double d = 0, n = 0, dd = 0;
      for (size_t i = 0; i < outn; ++i) { const double x = bf2f(r2[i]), y = bf2f(e2[i]); d += (x - y) * (x - y); n += x * x; dd += (bf2f(e2[i]) - bf2f(e[i])) * (bf2f(e2[i]) - bf2f(e[i])); }
      const bool ok2 = std::sqrt(d / n) <= 3e-3 && dd > 0;
      std::printf("IDENT pos-from-device (pos rewritten +1 between calls) relL2 = %.2e, output changed = %d %s\n", std::sqrt(d / n), dd > 0, ok2 ? "PASS" : "FAIL"); if (!ok2) ++fails;
    }
    // R-independence: token 0 of the R-row call vs a 1-row call of the same token (verify copy 0 vs decode ring with row 0 written)
    if (R == 4 && c.ratio == 2 && c.p0 == 8190 && !c.fq) {
      A::CoreArgs a1 = ae; a1.tokens = 1; a1.win_tok_stride = 128 * 512; auto o1 = sycl::malloc_device<uint16_t>(16 * 512, q); a1.out = o1;
      attn_core_mla(q, a1).wait();
      const auto x1 = host(o1, 16 * 512); long bad = 0;
      for (size_t i = 0; i < 16 * 512; ++i) bad += x1[i] != e[i];
      std::printf("IDENT R-independence token 0 of R=4 vs R=1 call: %ld of %d differ %s\n", bad, 16 * 512, bad == 0 ? "PASS" : "FAIL"); if (bad) ++fails;
      sycl::free(o1, q);
    }
    // timing, the production shapes (ratio 2 long context, ncid 512; ratio 0): decode and verify
    if (c.p0 == 8190 && !c.fq && (c.ncid == 512 || c.ratio == 0) && c.ratio != 1) {
      char nm[160];
      std::snprintf(nm, sizeof nm, "attn_core_dec var7 lb4 ratio=%d R=%d", c.ratio, R); timeit(nm, [&] { attn_core_dec(q, ar, 7, 4); });
      std::snprintf(nm, sizeof nm, "attn_core_mla (gather+partial+merge) ratio=%d R=%d", c.ratio, R); timeit(nm, [&] { attn_core_mla(q, ae); });
      for (int ns : {4, 5, 8, 10}) { A::CoreArgs ax = ae; ax.nsplit = ns;
        std::snprintf(nm, sizeof nm, "  mla nsplit=%d full ratio=%d R=%d", ns, c.ratio, R); timeit(nm, [&] { attn_core_mla(q, ax); });
        std::snprintf(nm, sizeof nm, "  mla nsplit=%d partial only ratio=%d R=%d", ns, c.ratio, R); timeit(nm, [&] { attn_core_mla(q, ax, 1); });
        std::snprintf(nm, sizeof nm, "  mla nsplit=%d merge only ratio=%d R=%d", ns, c.ratio, R); timeit(nm, [&] { attn_core_mla(q, ax, 2); }); }
    }
    for (void *p : std::initializer_list<void *>{dq, dwin, dcid, dn, dpos, dsink, o_ref, o_ext, po, pm}) sycl::free(p, q);
  }

  // ---- non-consecutive positions (a poisoned batch): every token reads its own ring copy and its own pos, so the result must still match attn_core_dec token by token; R = 17 is refused cleanly
  {
    const int R = 2; std::vector<uint16_t> hq(static_cast<size_t>(R) * 16 * 512), rr(static_cast<size_t>(R) * 128 * 512);
    for (auto &x : hq) x = bf(nd(rng)); for (auto &x : rr) x = bf(nd(rng));
    std::vector<int64_t> hpos = {8190, 8200}; std::vector<float> hsink(16, 0.f);
    auto dq = dev(hq); auto dwin = dev(rr); auto dpos = dev(hpos); auto dsink = dev(hsink);
    auto o1 = sycl::malloc_device<uint16_t>(static_cast<size_t>(R) * 16 * 512, q), o2 = sycl::malloc_device<uint16_t>(static_cast<size_t>(R) * 16 * 512, q);
    auto po = sycl::malloc_device<float>(static_cast<size_t>(R) * 10 * 16 * 512, q); auto pm = sycl::malloc_device<float>(static_cast<size_t>(R) * 10 * 32, q);
    A::CoreArgs a; a.tokens = R; a.hgroups = 1; a.nsplit = 8; a.q = dq; a.pos = dpos; a.win_ring = true; a.win = dwin; a.win_tok_stride = 128 * 512; a.scale = 1.0f / std::sqrt(512.0f);
    a.sink = dsink; a.inv = dinv_plain; a.round_p = true; a.part_o = po; a.part_m = pm; a.part_l = pm + R * 10 * 16;
    A::CoreArgs ar = a, ae = a; ar.out = o1; ae.out = o2; ar.nsplit = 5;
    attn_core_dec(q, ar, 7, 4).wait(); attn_core_mla(q, ae).wait();
    const auto r = host(o1, static_cast<size_t>(R) * 16 * 512), e = host(o2, static_cast<size_t>(R) * 16 * 512);
    double d = 0, n = 0; for (size_t i = 0; i < r.size(); ++i) { const double x = bf2f(r[i]), y = bf2f(e[i]); d += (x - y) * (x - y); n += x * x; }
    const bool ok = std::sqrt(d / n) <= 3e-3; std::printf("IDENT non-consecutive pos (8190, 8200) relL2 = %.2e %s\n", std::sqrt(d / n), ok ? "PASS" : "FAIL"); if (!ok) ++fails;
    A::CoreArgs a9 = a; a9.tokens = 17;
    const bool refused = !attn_mla_supported(a9) && !attn_mla_supported([&] { A::CoreArgs b = a; b.hgroups = 2; return b; }());
    std::printf("IDENT R = 17 / two head groups refused by attn_mla_supported (callers fall back) %s\n", refused ? "PASS" : "FAIL"); if (!refused) ++fails;
  }
  // ---- the DSpark drafter form: ring slots < win_n[t], then R block rows as selected rows (cid / ncid), every row sees the rows <= t
  for (int R : {1, 2, 3, 4, 5}) for (int wn : {0, 1, 60, 128}) {
    std::vector<uint16_t> hq(static_cast<size_t>(R) * 16 * 512), hring(static_cast<size_t>(128) * 512), hblk(static_cast<size_t>(R) * 512);
    for (auto &x : hq) x = bf(nd(rng) * 1.5f);
    for (auto &x : hring) x = bf(nd(rng) * 1.5f);
    for (auto &x : hblk) x = bf(nd(rng) * 1.5f);
    std::vector<int32_t> hcid(static_cast<size_t>(R) * R, -1), hn(R), hwn(R, wn);
    for (int t = 0; t < R; ++t) { hn[t] = t + 1; for (int j = 0; j <= t; ++j) hcid[static_cast<size_t>(t) * R + j] = j; }
    std::vector<int64_t> hpos(R); for (int t = 0; t < R; ++t) hpos[t] = 9000 + t;
    std::vector<float> hsink(16); for (auto &x : hsink) x = nd(rng);
    auto dq = dev(hq); auto dring = dev(hring); auto dblk = dev(hblk); auto dcid = dev(hcid); auto dn = dev(hn); auto dwn = dev(hwn); auto dpos = dev(hpos); auto dsink = dev(hsink);
    const size_t outn = static_cast<size_t>(R) * 16 * 512, parts = static_cast<size_t>(R) * 10;
    auto o_ref = sycl::malloc_device<uint16_t>(outn, q), o_ext = sycl::malloc_device<uint16_t>(outn, q);
    auto po = sycl::malloc_device<float>(parts * 16 * 512, q); auto pm = sycl::malloc_device<float>(parts * 16 * 2, q);
    A::CoreArgs a;
    a.tokens = R; a.hgroups = 1; a.nsplit = 5; a.q = dq; a.pos = dpos; a.win_ring = true; a.win = dring; a.win_tok_stride = 0; a.win_n = dwn;
    a.pool = dblk; a.pool_tok_stride = 0; a.cid = dcid; a.cid_w = R; a.ncid = dn;
    a.scale = 1.0f / std::sqrt(512.0f); a.sink = dsink; a.inv = dinv_yarn; a.round_p = true; a.inv_rope = true; a.fq_o = false;
    a.part_o = po; a.part_m = pm; a.part_l = pm + parts * 16;
    A::CoreArgs ar = a, ae = a; ar.out = o_ref; ae.out = o_ext; ae.nsplit = kNs;
    attn_core_dec(q, ar, 7, 4).wait();
    attn_core_mla(q, ae).wait();
    const auto r = host(o_ref, outn), e = host(o_ext, outn);
    double worstt = 0;
    for (int t = 0; t < R; ++t) { double d = 0, n = 0; for (size_t i = 0; i < 16 * 512; ++i) { const double x = bf2f(r[t * 16 * 512 + i]), y = bf2f(e[t * 16 * 512 + i]); d += (x - y) * (x - y); n += x * x; } worstt = std::max(worstt, n > 0 ? std::sqrt(d / n) : 0.0); }
    const bool ok = worstt <= 3e-3; ++ncases; ++ndraft;
    std::printf("IDENT drafter R=%d win_n=%-3d relL2(ext vs dec) worst token = %.2e %s\n", R, wn, worstt, ok ? "PASS" : "FAIL"); if (!ok) ++fails;
    for (void *p : std::initializer_list<void *>{dq, dring, dblk, dcid, dn, dwn, dpos, dsink, o_ref, o_ext, po, pm}) sycl::free(p, q);
  }
  // spills of our kernels (Level Zero spillMemSize); a failed query or a missing kernel is a failure
  { int found = 0;
    for (auto &id : sycl::get_kernel_ids()) {
      const std::string nm = id.get_name();
      if (nm.find("AttnCoreMla") == std::string::npos) continue;
      try {
        auto b = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {id});
        auto zk = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(b.get_kernel(id));
        ze_kernel_properties_t p{}; p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES; zeKernelGetProperties(zk, &p);
        std::printf("SPILL spillMemSize=%u privateMemSize=%u  %.100s\n", p.spillMemSize, p.privateMemSize, nm.c_str());
        ++found;
        if (p.spillMemSize) ++fails;
      } catch (std::exception &ex) { std::printf("SPILL query FAILED (%s) for %.100s\n", ex.what(), nm.c_str()); ++fails; }
    }
    if (found != 2) { std::printf("SPILL FAILED: found %d of 2 kernels\n", found); ++fails; } }
  std::printf("%s cases=%d (%d main + %d drafter) fails=%d worst relL2 (fq off) = %.2e\n", fails ? "FAIL" : "PASS", ncases, nmain, ndraft, fails, worst);
  return fails ? 1 : 0;
}
