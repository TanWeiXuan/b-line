// c749 one-card gate: the fused undo kernel (rollback_kernel.hpp) with the REAL row sizes (attn::kD, attn::kWindow), the ratio-2 plan, random data,
// every (pos0, n, keep) of a sweep; result must equal the plain per-copy path byte for byte. Also a 4096-word task (> 512 work items) and the alignment refusal.
// Needs one Level Zero card (run under a per-card lock). usage: ds41-rollback-card
#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "attn_args.hpp"
#include "rollback_kernel.hpp"
#include "rollback_plan.hpp"

namespace A = xenithium::ds41::attn;
using namespace xenithium::arch::ds41;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
  sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
  const int D = A::kD, W = A::kWindow, MV = 8;
  std::printf("device %s kD=%d window=%d\n", q.get_device().get_info<sycl::info::device::name>().c_str(), D, W);
  std::mt19937_64 rng(7);
  const int LAYERS = 6;
  struct L { uint16_t *ring, *rsave; float *kv, *sc, *csave; int ratio; };
  std::vector<L> ls(LAYERS);
  auto rnd16 = [&](size_t n) { std::vector<uint16_t> v(n); for (auto &x : v) x = static_cast<uint16_t>(rng()); return v; };
  auto rndf = [&](size_t n) { std::vector<uint32_t> v(n); for (auto &x : v) x = static_cast<uint32_t>(rng()); return v; };
  for (int i = 0; i < LAYERS; ++i) {
    ls[i].ratio = (i % 2) ? 2 : 0;
    ls[i].ring = sycl::malloc_device<uint16_t>(static_cast<size_t>(W) * D, q);
    ls[i].rsave = sycl::malloc_device<uint16_t>(static_cast<size_t>(MV) * D, q);
    ls[i].kv = sycl::malloc_device<float>(2 * D, q);
    ls[i].sc = sycl::malloc_device<float>(2 * D, q);
    ls[i].csave = sycl::malloc_device<float>(static_cast<size_t>(2) * MV * D, q);
  }
  int64_t *dev_tasks = sycl::malloc_device<int64_t>(1024 * 3, q);
  int cases = 0;
  for (int64_t pos0 = 1; pos0 < 300; pos0 += 11)
    for (int n = 2; n <= 6; ++n)
      for (int keep = 1; keep < n; ++keep) {
        std::vector<std::vector<uint16_t>> hring(LAYERS), hrsave(LAYERS);
        std::vector<std::vector<uint32_t>> hkv(LAYERS), hsc(LAYERS), hcs(LAYERS);
        for (int i = 0; i < LAYERS; ++i) {
          hring[i] = rnd16(static_cast<size_t>(W) * D); hrsave[i] = rnd16(static_cast<size_t>(MV) * D);
          hkv[i] = rndf(2 * D); hsc[i] = rndf(2 * D); hcs[i] = rndf(static_cast<size_t>(2) * MV * D);
          q.memcpy(ls[i].ring, hring[i].data(), hring[i].size() * 2); q.memcpy(ls[i].rsave, hrsave[i].data(), hrsave[i].size() * 2);
          q.memcpy(ls[i].kv, hkv[i].data(), hkv[i].size() * 4); q.memcpy(ls[i].sc, hsc[i].data(), hsc[i].size() * 4); q.memcpy(ls[i].csave, hcs[i].data(), hcs[i].size() * 4);
        }
        q.wait();
        std::vector<int64_t> tasks;
        for (int i = 0; i < LAYERS; ++i) {
          const auto plan = rollback_plan(pos0, n, keep, ls[i].ratio, W, D, MV);
          for (const UndoCopy &u : plan) {
            void *dst; const void *src; 
            if (u.kind == UndoCopy::kRing) { dst = ls[i].ring + u.dst_elem; src = ls[i].rsave + u.src_elem;
              std::memcpy(hring[i].data() + u.dst_elem, hrsave[i].data() + u.src_elem, static_cast<size_t>(u.bytes)); }
            else if (u.kind == UndoCopy::kKv) { dst = ls[i].kv + u.dst_elem; src = ls[i].csave + u.src_elem;
              std::memcpy(hkv[i].data() + u.dst_elem, hcs[i].data() + u.src_elem, static_cast<size_t>(u.bytes)); }
            else { dst = ls[i].sc + u.dst_elem; src = ls[i].csave + u.src_elem;
              std::memcpy(hsc[i].data() + u.dst_elem, hcs[i].data() + u.src_elem, static_cast<size_t>(u.bytes)); }
            rollback_task_check(dst, src, u.bytes);
            tasks.push_back(static_cast<int64_t>(reinterpret_cast<intptr_t>(dst))); tasks.push_back(static_cast<int64_t>(reinterpret_cast<intptr_t>(src))); tasks.push_back(u.bytes / 4);
          }
        }
        q.memcpy(dev_tasks, tasks.data(), tasks.size() * 8);
        run_rollback_tasks(q, dev_tasks, static_cast<int>(tasks.size() / 3));
        q.wait();
        for (int i = 0; i < LAYERS; ++i) {
          std::vector<uint16_t> r(hring[i].size()); std::vector<uint32_t> k(2 * D), s(2 * D);
          q.memcpy(r.data(), ls[i].ring, r.size() * 2); q.memcpy(k.data(), ls[i].kv, k.size() * 4); q.memcpy(s.data(), ls[i].sc, s.size() * 4); q.wait();
          CHECK(r == hring[i]); CHECK(k == hkv[i]); CHECK(s == hsc[i]);
        }
        ++cases;
      }
  // one task bigger than the 512 work items: 4096 words
  {
    uint32_t *a = sycl::malloc_device<uint32_t>(4096, q), *b = sycl::malloc_device<uint32_t>(4096, q);
    std::vector<uint32_t> h = rndf(4096), o(4096);
    q.memcpy(a, h.data(), 4096 * 4); q.memset(b, 0, 4096 * 4).wait();
    int64_t t[3] = {static_cast<int64_t>(reinterpret_cast<intptr_t>(b)), static_cast<int64_t>(reinterpret_cast<intptr_t>(a)), 4096};
    q.memcpy(dev_tasks, t, 24); run_rollback_tasks(q, dev_tasks, 1); q.memcpy(o.data(), b, 4096 * 4).wait();
    CHECK(o == h);
  }
  // no-wait ordering (Forward::rollback issues no q.wait()): 24 iterations are enqueued back to back on the in-order queue with NO wait in between; each is
  // upload state -> task list -> fused undo -> snapshot copy of the result. Host buffers live until the single wait at the end. Every snapshot must show its own undo.
  {
    const int IT = 24;
    struct It { std::vector<uint16_t> ring, rsave, ring_exp, snap; std::vector<int64_t> tasks; };
    std::vector<It> its(IT);
    uint16_t *dring = sycl::malloc_device<uint16_t>(static_cast<size_t>(W) * D, q), *drsave = sycl::malloc_device<uint16_t>(static_cast<size_t>(MV) * D, q);
    int64_t *dtasks = sycl::malloc_device<int64_t>(static_cast<size_t>(IT) * 64 * 3, q);
    for (int it = 0; it < IT; ++it) {
      It &x = its[static_cast<size_t>(it)];
      x.ring = rnd16(static_cast<size_t>(W) * D); x.rsave = rnd16(static_cast<size_t>(MV) * D); x.ring_exp = x.ring; x.snap.assign(x.ring.size(), 0);
      const int64_t pos0 = 3 + it * 7; const int n = 2 + it % 6, keep = 1 + it % (n - 1);
      for (const UndoCopy &u : rollback_plan(pos0, n, keep, 0, W, D, MV)) {
        std::memcpy(x.ring_exp.data() + u.dst_elem, x.rsave.data() + u.src_elem, static_cast<size_t>(u.bytes));
        x.tasks.push_back(static_cast<int64_t>(reinterpret_cast<intptr_t>(dring + u.dst_elem))); x.tasks.push_back(static_cast<int64_t>(reinterpret_cast<intptr_t>(drsave + u.src_elem))); x.tasks.push_back(u.bytes / 4);
      }
      q.memcpy(dring, x.ring.data(), x.ring.size() * 2); q.memcpy(drsave, x.rsave.data(), x.rsave.size() * 2);
      int64_t *slot = dtasks + static_cast<size_t>(it) * 64 * 3;
      q.memcpy(slot, x.tasks.data(), x.tasks.size() * 8);
      run_rollback_tasks(q, slot, static_cast<int>(x.tasks.size() / 3));
      q.memcpy(x.snap.data(), dring, x.snap.size() * 2);
    }
    q.wait();
    for (int it = 0; it < IT; ++it) CHECK(its[static_cast<size_t>(it)].snap == its[static_cast<size_t>(it)].ring_exp);
    ++cases;
  }
  bool threw = false;
  try { rollback_task_check(reinterpret_cast<void *>(0x1002), reinterpret_cast<void *>(0x2000), 8); } catch (const std::exception &) { threw = true; }
  CHECK(threw);
  threw = false;
  try { rollback_task_check(reinterpret_cast<void *>(0x1000), reinterpret_cast<void *>(0x2000), 6); } catch (const std::exception &) { threw = true; }
  CHECK(threw);
  std::printf(fails ? "ds41_rollback_card: %d FAILED (%d cases)\n" : "ds41_rollback_card: all passed (%d cases)\n", fails ? fails : cases, cases);
  return fails ? 1 : 0;
}
