// ds41 CPU expert kernel: fast path == scalar reference bit for bit; thread-count independence; mutation; bench (--bench).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "cpu_experts.hpp"

using namespace xenithium::arch::ds41;
static int g_pass = 0, g_fail = 0;
#define CHECK(c, ...) do { if (c) ++g_pass; else { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static uint16_t f2bf_bits(float f) {
  uint32_t u; std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

struct Slot { std::vector<uint8_t> b; };
// smin..smax: e8m0 range; edge: sprinkle 0 / 1 / 254 (and 255 if nan)
static Slot make_slot(int hidden, int inter, std::mt19937 &rng, int smin, int smax, bool edge, bool nan) {
  const CpuExpertLayout L = cpu_expert_layout(hidden, inter);
  Slot s; s.b.resize(L.bytes);
  for (int64_t i = 0; i < L.gu_s8; ++i) s.b[i] = rng() & 255;
  for (int64_t i = L.dn_codes; i < L.dn_s8; ++i) s.b[i] = rng() & 255;
  auto fill_scales = [&](int64_t o, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
      int v = smin + static_cast<int>(rng() % (smax - smin + 1));
      if (edge && rng() % 50 == 0) { const int e[3] = {0, 1, 2}; v = e[rng() % 3]; }
      if (nan && rng() % 5000 == 0) v = 255;
      s.b[o + i] = static_cast<uint8_t>(v);
    }
  };
  fill_scales(L.gu_s8, static_cast<int64_t>(hidden / 32) * 2 * inter);
  fill_scales(L.dn_s8, static_cast<int64_t>(inter / 32) * hidden);
  return s;
}
static std::vector<uint16_t> make_x(int hidden, std::mt19937 &rng, float mag) {
  std::normal_distribution<float> nd(0.f, mag);
  std::vector<uint16_t> x(hidden);
  for (auto &v : x) v = (rng() % 20 == 0) ? 0 : f2bf_bits(nd(rng));
  return x;
}
static bool same(const float *a, const float *b, int n, bool nan_equiv) {
  if (!nan_equiv) return std::memcmp(a, b, n * sizeof(float)) == 0;
  for (int i = 0; i < n; ++i) { if (std::isnan(a[i]) && std::isnan(b[i])) continue; if (std::memcmp(a + i, b + i, 4)) return false; }
  return true;
}

static void run_case(const char *name, int hidden, int inter, int smin, int smax, bool edge, bool nan, float xmag, float limit, std::mt19937 &rng) {
  const int nmax = 6;
  std::vector<Slot> slots; for (int j = 0; j < nmax; ++j) slots.push_back(make_slot(hidden, inter, rng, smin, smax, edge, nan));
  const std::vector<uint16_t> x = make_x(hidden, rng, xmag);
  const float ws[6] = {0.37f, 1.f, 0.0625f, 2.5f, 0.9f, 0.11f};
  std::vector<std::vector<float>> ref(nmax, std::vector<float>(hidden));
  for (int j = 0; j < nmax; ++j) cpu_expert_xf4_ref(slots[j].b.data(), hidden, inter, limit, x.data(), ws[j], ref[j].data());
  int nanc = 0; for (auto &r : ref) for (float f : r) nanc += std::isnan(f);
  int nonzero = 0; for (float f : ref[0]) nonzero += f != 0.f;
  CHECK(nan || nanc == 0, "%s: unexpected NaN %d", name, nanc);
  CHECK(nonzero > hidden / 4 || nan || limit == 0.f, "%s: output mostly zero (%d)", name, nonzero);
  std::vector<float> first;  // thread independence, per n
  for (int n : {1, 3, 6}) {
    std::vector<float> prev;
    for (int th : {1, 4, 14}) {
      CpuExpertPool pool(hidden, inter, limit, th);
      std::vector<std::vector<float>> out(n, std::vector<float>(hidden, -7.f));
      std::vector<CpuExpertJob> jobs(n);
      for (int j = 0; j < n; ++j) jobs[j] = {slots[j].b.data(), ws[j], out[j].data()};
      pool.run(x.data(), jobs.data(), n);
      bool ok = true;
      for (int j = 0; j < n; ++j) ok &= same(out[j].data(), ref[j].data(), hidden, nan);
      CHECK(ok, "%s n=%d th=%d: fast != ref", name, n, th);
      std::vector<float> flat; for (auto &o : out) flat.insert(flat.end(), o.begin(), o.end());
      if (!prev.empty()) CHECK(same(prev.data(), flat.data(), static_cast<int>(flat.size()), nan), "%s n=%d th=%d differs from other thread count", name, n, th);
      prev = flat;
      pool.run(x.data(), jobs.data(), n);  // pool reuse
      ok = true; for (int j = 0; j < n; ++j) ok &= same(out[j].data(), ref[j].data(), hidden, nan);
      CHECK(ok, "%s n=%d th=%d: second run differs", name, n, th);
    }
  }
  // mutation: flip one down-code byte and one gate-up code byte
  if (!nan) {
    const CpuExpertLayout L = cpu_expert_layout(hidden, inter);
    for (int64_t off : {L.dn_codes, int64_t(0)}) {
      Slot m = slots[0]; for (int i = 0; i < 65536 && off + i < (int64_t)m.b.size(); ++i) m.b[off + i] ^= 0x77;  // a 64 KB run of tiles
      std::vector<float> o(hidden), o2(hidden);
      CpuExpertPool pool(hidden, inter, limit, 4);
      CpuExpertJob job{m.b.data(), ws[0], o.data()};
      pool.run(x.data(), &job, 1);
      CHECK(!same(o.data(), ref[0].data(), hidden, false), "%s: mutation at %lld not detected", name, static_cast<long long>(off));
      cpu_expert_xf4_ref(m.b.data(), hidden, inter, limit, x.data(), ws[0], o2.data());
      CHECK(same(o.data(), o2.data(), hidden, false), "%s: mutated fast != mutated ref", name);
    }
  }
}

static void bench() {
  const int hidden = 5120, inter = 2304, nslots = 64;
  std::mt19937 rng(7);
  const CpuExpertLayout L = cpu_expert_layout(hidden, inter);
  std::vector<uint8_t *> slots;
  for (int i = 0; i < nslots; ++i) {
    Slot s = make_slot(hidden, inter, rng, 118, 126, false, false);
    uint8_t *p = static_cast<uint8_t *>(std::aligned_alloc(4096, (L.bytes + 4095) / 4096 * 4096));
    std::memcpy(p, s.b.data(), L.bytes);
    slots.push_back(p);
  }
  const auto x = make_x(hidden, rng, 1.f);
  std::vector<std::vector<float>> out(6, std::vector<float>(hidden));
  std::printf("slot bytes %lld (%.2f MB), %d slots cycled\n", static_cast<long long>(L.bytes), L.bytes / 1e6, nslots);
  std::printf("threads  ms/expert  GB/s\n");
  for (int th : {1, 8, 14, 15}) {
    CpuExpertPool pool(hidden, inter, 10.f, th);
    const int iters = th == 1 ? 6 : 40;
    int cur = 0;
    auto step = [&] {
      CpuExpertJob jobs[6];
      for (int j = 0; j < 6; ++j) { jobs[j] = {slots[cur % nslots], 0.3f, out[j].data()}; ++cur; }
      pool.run(x.data(), jobs, 6);
    };
    for (int i = 0; i < 3; ++i) step();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) step();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double ms = sec * 1e3 / (iters * 6.0);
    std::printf("%5d  %9.3f  %6.1f\n", th, ms, L.bytes / (ms * 1e-3) / 1e9);
  }
}

int main(int argc, char **argv) {
  if (!cpu_experts_supported()) { std::printf("no AVX2\n"); return 2; }
  if (argc > 1 && std::string(argv[1]) == "--bench") { bench(); return 0; }
  std::mt19937 rng(12345);
  // layout sanity against the documented ExpertSlot::make rule (hidden 5120, inter 2304)
  { const CpuExpertLayout L = cpu_expert_layout(5120, 2304);
    CHECK(L.gu_s8 == 5120LL * 2304 && L.dn_codes > L.gu_s8 && L.bytes % 256 == 0, "layout"); std::printf("slot bytes 5120/2304: %lld\n", (long long)L.bytes); }
  run_case("small 256/256 limit10", 256, 256, 110, 130, false, false, 1.f, 10.f, rng);
  run_case("small limit0", 256, 256, 112, 130, false, false, 1.f, 0.f, rng);
  run_case("small clamp-heavy", 256, 256, 124, 132, false, false, 4.f, 10.f, rng);
  run_case("small edge-scales", 256, 256, 112, 128, true, false, 1.f, 10.f, rng);
  run_case("small nan-scales", 256, 256, 112, 128, true, true, 1.f, 10.f, rng);
  run_case("real 5120/2304 limit10", 5120, 2304, 110, 130, false, false, 1.f, 10.f, rng);
  run_case("real clamp-heavy", 5120, 2304, 118, 128, false, false, 2.f, 10.f, rng);
  run_case("real limit0 edge", 5120, 2304, 112, 128, true, false, 0.5f, 0.f, rng);
  // clamp exercised?  (small clamp-heavy: values beyond limit)
  { std::vector<float> o(256); Slot s = make_slot(256, 256, rng, 124, 132, false, false); auto x = make_x(256, rng, 4.f);
    CpuExpertPool pool(256, 256, 10.f, 2); CpuExpertJob j{s.b.data(), 1.f, o.data()}; pool.run(x.data(), &j, 1);
    CpuExpertPool pool2(256, 256, 0.5f, 2); std::vector<float> o2(256); CpuExpertJob j2{s.b.data(), 1.f, o2.data()}; pool2.run(x.data(), &j2, 1);
    CHECK(std::memcmp(o.data(), o2.data(), 1024) != 0, "limit has no effect: clamp branch not exercised"); }
  std::printf("%d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
