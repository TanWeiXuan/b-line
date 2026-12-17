// Xenithium · ds41 CPU routed-expert kernel. See cpu_experts.hpp. Vectorised ACROSS columns (16 per tile, 2 x __m256); the additions of
// every column keep the scalar order of xf4_col_groups exactly (32-k sub-sum from 0.f in k order, times the e8m0 scale, added per
// sub-block per group). Separate mul / add intrinsics, no FMA (build with -ffp-contract=off).
#include "cpu_experts.hpp"

#include <immintrin.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "ds41/moe_body.hpp"
#include "attn_core.hpp"
#include "xf4_v8.hpp"

namespace xenithium::arch::ds41 {
namespace kd = xenithium::kernels::ds41;
namespace {
constexpr int64_t up256(int64_t v) { return (v + 255) / 256 * 256; }
constexpr int kTile = 16, kGroup = 128, kBlockBytes = 1024, kSplits = 8;

inline float bf16_to_f(uint16_t b) { return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16); }

void check_shape(int hidden, int inter) {
  if (hidden <= 0 || inter <= 0 || hidden % 128 || inter % 128) throw std::invalid_argument("cpu_experts: hidden and inter must be multiples of 128");
}

// ---- the vector core -------------------------------------------------------------------------------------------------------------
struct Luts {
  __m128i b2, b3;  // E2M1 code -> float bits, byte 2 and byte 3 (bytes 0 / 1 are zero)
  Luts() {
    alignas(16) uint8_t l2[16], l3[16];
    constexpr uint32_t mag[8] = {0x00000000u, 0x3f000000u, 0x3f800000u, 0x3fc00000u, 0x40000000u, 0x40400000u, 0x40800000u, 0x40c00000u};
    for (int c = 0; c < 16; ++c) {
      const uint32_t bits = mag[c & 7] | ((c & 8) ? 0x80000000u : 0u);
      l2[c] = static_cast<uint8_t>(bits >> 16);
      l3[c] = static_cast<uint8_t>(bits >> 24);
    }
    b2 = _mm_load_si128(reinterpret_cast<const __m128i *>(l2));
    b3 = _mm_load_si128(reinterpret_cast<const __m128i *>(l3));
  }
};

// 16 nibbles (16 columns of one k) -> 2 x 8 floats.
__attribute__((always_inline)) inline void decode16(const Luts &L, __m128i nib, __m256 &f0, __m256 &f1) {
  const __m128i a = _mm_shuffle_epi8(L.b2, nib), b = _mm_shuffle_epi8(L.b3, nib);
  f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_unpacklo_epi8(a, b)), 16));
  f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_unpackhi_epi8(a, b)), 16));
}

// 16 e8m0 bytes -> 2 x 8 floats (e8m0_value: 0 -> 2^-127 subnormal, 255 -> NaN, else 2^(b-127)).
__attribute__((always_inline)) inline void scale16(const uint8_t *p, __m256 &s0, __m256 &s1) {
  const __m256i zero = _mm256_setzero_si256(), c255 = _mm256_set1_epi32(255), sub = _mm256_set1_epi32(0x00400000), nan = _mm256_set1_epi32(0x7fc00000);
  auto one = [&](const uint8_t *q) {
    const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q)));
    __m256i v = _mm256_slli_epi32(b, 23);
    v = _mm256_blendv_epi8(v, sub, _mm256_cmpeq_epi32(b, zero));
    v = _mm256_blendv_epi8(v, nan, _mm256_cmpeq_epi32(b, c255));
    return _mm256_castsi256_ps(v);
  };
  s0 = one(p);
  s1 = one(p + 8);
}

// XEN_DS41_XF4_V8: the same 16 scales of sub-block sb from the re-laid 64 bytes of a (group, tile) block [lane 16][4] (p = the block's first byte).
__attribute__((always_inline)) inline void scale16_v8(const uint8_t *p, int sb, __m256 &s0, __m256 &s1) {
  const __m256i zero = _mm256_setzero_si256(), c255 = _mm256_set1_epi32(255), sub = _mm256_set1_epi32(0x00400000), nan = _mm256_set1_epi32(0x7fc00000);
  const __m256i sh = _mm256_set1_epi32(8 * sb), m255 = c255;
  auto one = [&](const uint8_t *q) {
    const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q));  // 8 lanes x 4 sub-block bytes
    const __m256i b = _mm256_and_si256(_mm256_srlv_epi32(w, sh), m255);
    __m256i v = _mm256_slli_epi32(b, 23);
    v = _mm256_blendv_epi8(v, sub, _mm256_cmpeq_epi32(b, zero));
    v = _mm256_blendv_epi8(v, nan, _mm256_cmpeq_epi32(b, c255));
    return _mm256_castsi256_ps(v);
  };
  s0 = one(p);
  s1 = one(p + 32);
}

// T tiles of one matrix (n columns) at once: a[t][h] = xf4_col_groups(.. g_first, g_step, g_end, x, 0) for the 16 columns of tile[t].
// x = fp32 activations (bf16-exact values), index k = g * 128 + kk.
template <int T, bool V8>
__attribute__((always_inline)) inline void col_groups(const Luts &L, const uint8_t *codes, const uint8_t *s8, int n, const int *tile, int g_first, int g_step, int g_end,
                                                      const float *x, __m256 (&a)[T][2]) {
  const int ntile = n / kTile;
  for (int t = 0; t < T; ++t) a[t][0] = a[t][1] = _mm256_setzero_ps();
  const __m128i m0f = _mm_set1_epi8(0x0f);
  for (int g = g_first; g < g_end; g += g_step) {
    const uint8_t *blk[T];
    for (int t = 0; t < T; ++t) blk[t] = codes + (static_cast<int64_t>(g) * ntile + tile[t]) * kBlockBytes;
    const float *xg = x + static_cast<int64_t>(g) * kGroup;
    for (int sb = 0; sb < 4; ++sb) {
      __m256 s[T][2];
      for (int t = 0; t < T; ++t) s[t][0] = s[t][1] = _mm256_setzero_ps();
      for (int kp = 0; kp < 16; ++kp) {
        const int row = sb * 16 + kp;
        const __m256 xe = _mm256_broadcast_ss(xg + 2 * row), xo = _mm256_broadcast_ss(xg + 2 * row + 1);
        for (int t = 0; t < T; ++t) {
          const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(blk[t] + row * 16));
          __m256 e0, e1;
          decode16(L, _mm_and_si128(v, m0f), e0, e1);
          s[t][0] = _mm256_add_ps(s[t][0], _mm256_mul_ps(e0, xe));
          s[t][1] = _mm256_add_ps(s[t][1], _mm256_mul_ps(e1, xe));
          decode16(L, _mm_and_si128(_mm_srli_epi16(v, 4), m0f), e0, e1);
          s[t][0] = _mm256_add_ps(s[t][0], _mm256_mul_ps(e0, xo));
          s[t][1] = _mm256_add_ps(s[t][1], _mm256_mul_ps(e1, xo));
        }
      }
      const int64_t srow = (static_cast<int64_t>(g) * 4 + sb) * n;
      for (int t = 0; t < T; ++t) {
        __m256 c0, c1;
        if constexpr (V8) scale16_v8(s8 + (static_cast<int64_t>(g) * ntile + tile[t]) * (kTile * 4), sb, c0, c1);
        else scale16(s8 + srow + tile[t] * kTile, c0, c1);
        a[t][0] = _mm256_add_ps(a[t][0], _mm256_mul_ps(s[t][0], c0));
        a[t][1] = _mm256_add_ps(a[t][1], _mm256_mul_ps(s[t][1], c1));
      }
    }
  }
}

// gate_up for 32 act columns [32 u, 32 u + 32): swiglu + bf16 round + fp8 fake quant of that 32-block, into act.
template <bool V8>
void gate_up_unit(const Luts &L, const uint8_t *slot, const CpuExpertLayout &lay, int hidden, int inter, float limit, const float *xf, float weight, int u, float *act) {
  const uint8_t *codes = slot + lay.gu_codes, *s8 = slot + lay.gu_s8;
  const int nt = 2 * inter, kg = hidden / kGroup;
  const int tiles[4] = {2 * u, 2 * u + 1, inter / kTile + 2 * u, inter / kTile + 2 * u + 1};
  __m256 sum[4][2];
  for (int t = 0; t < 4; ++t) sum[t][0] = sum[t][1] = _mm256_setzero_ps();
  for (int ks = 0; ks < kSplits; ++ks) {
    __m256 a[4][2];
    col_groups<4, V8>(L, codes, s8, nt, tiles, ks, kSplits, kg, xf, a);
    for (int t = 0; t < 4; ++t) {
      sum[t][0] = _mm256_add_ps(sum[t][0], a[t][0]);
      sum[t][1] = _mm256_add_ps(sum[t][1], a[t][1]);
    }
  }
  alignas(32) float g[32], up[32];
  for (int t = 0; t < 2; ++t) {
    _mm256_store_ps(g + t * 16, sum[t][0]);
    _mm256_store_ps(g + t * 16 + 8, sum[t][1]);
    _mm256_store_ps(up + t * 16, sum[2 + t][0]);
    _mm256_store_ps(up + t * 16 + 8, sum[2 + t][1]);
  }
  float t32[32];
  for (int i = 0; i < 32; ++i) t32[i] = xenithium::ds41::attn::bfround(kd::swiglu_clamped_ref(g[i], up[i], limit, weight));
  // fq_fp8_rows_f32: t = bfround(act) then fq_fp8_block(t, 32, 32) (the swiglu output is already bf16-exact; keep the explicit round)
  for (int i = 0; i < 32; ++i) t32[i] = xenithium::ds41::attn::bfround(t32[i]);
  xenithium::ds41::attn::fq_fp8_block(t32, 32, 32);
  std::memcpy(act + 32 * u, t32, sizeof t32);
}

// down for tiles [4 q, 4 q + 4) of the hidden columns.
template <bool V8>
void down_unit(const Luts &L, const uint8_t *slot, const CpuExpertLayout &lay, int hidden, int inter, const float *act, int q, float *out) {
  const int tiles[4] = {4 * q, 4 * q + 1, 4 * q + 2, 4 * q + 3};
  __m256 a[4][2];
  col_groups<4, V8>(L, slot + lay.dn_codes, slot + lay.dn_s8, hidden, tiles, 0, 1, inter / kGroup, act, a);
  alignas(32) float r[64];
  for (int t = 0; t < 4; ++t) {
    _mm256_store_ps(r + t * 16, a[t][0]);
    _mm256_store_ps(r + t * 16 + 8, a[t][1]);
  }
  for (int i = 0; i < 64; ++i) out[64 * q + i] = kd::bf16_round(r[i]);
}
}  // namespace

CpuExpertLayout cpu_expert_layout(int hidden, int inter) {
  CpuExpertLayout s;
  const int64_t gu_c = static_cast<int64_t>(hidden) * inter, gu_e = static_cast<int64_t>(hidden / 32) * 2 * inter;
  const int64_t dn_c = static_cast<int64_t>(inter) * hidden / 2, dn_e = static_cast<int64_t>(inter / 32) * hidden;
  s.gu_codes = 0;
  s.gu_s8 = up256(gu_c);
  s.dn_codes = s.gu_s8 + up256(gu_e);
  s.dn_s8 = s.dn_codes + up256(dn_c);
  s.bytes = s.dn_s8 + up256(dn_e);
  return s;
}

bool cpu_experts_supported() { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c"); }

void cpu_expert_xf4_ref(const uint8_t *slot, int hidden, int inter, float limit, const uint16_t *x_bf16, float weight, float *out, int v8) {
  const bool V = xenithium::ds41::xf4_v8::resolve(v8);
  auto col = [&](const uint8_t *codes, const uint8_t *s8, int n, int c, int gf, int gs, int ge, const float *xx) {
    return V ? kd::xf4_col_groups_v8(codes, s8, n, c, gf, gs, ge, xx, 0) : kd::xf4_col_groups(codes, s8, n, c, gf, gs, ge, xx, 0);
  };
  check_shape(hidden, inter);
  const CpuExpertLayout lay = cpu_expert_layout(hidden, inter);
  std::vector<float> x(hidden), act(inter);
  for (int i = 0; i < hidden; ++i) x[i] = bf16_to_f(x_bf16[i]);
  const int nt = 2 * inter, kg = hidden / 128;
  for (int c = 0; c < inter; ++c) {
    float pg[kSplits], pu[kSplits];
    for (int ks = 0; ks < kSplits; ++ks) {
      pg[ks] = col(slot + lay.gu_codes, slot + lay.gu_s8, nt, c, ks, kSplits, kg, x.data());
      pu[ks] = col(slot + lay.gu_codes, slot + lay.gu_s8, nt, inter + c, ks, kSplits, kg, x.data());
    }
    float g = 0.f, u = 0.f;
    for (int j = 0; j < kSplits; ++j) {
      g += pg[j];
      u += pu[j];
    }
    act[c] = kd::swiglu_clamped_ref(g, u, limit, weight);
  }
  for (int b = 0; b < inter; b += 32) {  // fq_fp8_rows_f32
    float t[32];
    for (int i = 0; i < 32; ++i) t[i] = xenithium::ds41::attn::bfround(act[b + i]);
    xenithium::ds41::attn::fq_fp8_block(t, 32, 32);
    for (int i = 0; i < 32; ++i) act[b + i] = t[i];
  }
  for (int d = 0; d < hidden; ++d)
    out[d] = kd::bf16_round(col(slot + lay.dn_codes, slot + lay.dn_s8, hidden, d, 0, 1, inter / 128, act.data()));
}

// ---- the pool --------------------------------------------------------------------------------------------------------------------
struct CpuExpertPool::Impl {
  int hidden, inter, nthreads;
  bool v8 = false;  // XEN_DS41_XF4_V8: the slots carry re-laid e8m0 scales
  float limit;
  CpuExpertLayout lay;
  Luts luts;
  std::vector<std::thread> workers;
  // batch state
  const CpuExpertJob *jobs = nullptr;
  int njobs = 0;
  std::vector<float> xf;                      // hidden fp32
  std::vector<float> act;                     // njobs * inter
  std::unique_ptr<std::atomic<int>[]> gu_done;  // per job
  size_t gu_cap = 0;
  int gu_units = 0, dn_units = 0;
  std::atomic<int> next{0};
  std::atomic<int> finished{0};
  std::atomic<uint64_t> gen{0}, done_gen{0};
  std::atomic<bool> stop{false};
  uint64_t submitted = 0;

  void process(int u) {
    const int per_job = gu_units + dn_units;  // gate_up units first for every job, then down units
    (void)per_job;
    const int total_gu = njobs * gu_units;
    if (u < total_gu) {
      const int j = u / gu_units, uu = u % gu_units;
      (v8 ? gate_up_unit<true> : gate_up_unit<false>)(luts, jobs[j].slot, lay, hidden, inter, limit, xf.data(), jobs[j].weight, uu, act.data() + static_cast<size_t>(j) * inter);
      gu_done[j].fetch_add(1, std::memory_order_release);
    } else {
      const int d = u - total_gu, j = d / dn_units, q = d % dn_units;
      int spins = 0;
      while (gu_done[j].load(std::memory_order_acquire) < gu_units) {
        _mm_pause();
        if (++spins > 4096) { std::this_thread::yield(); spins = 0; }
      }
      (v8 ? down_unit<true> : down_unit<false>)(luts, jobs[j].slot, lay, hidden, inter, act.data() + static_cast<size_t>(j) * inter, q, jobs[j].out);
    }
  }

  void worker(int idx, const std::vector<int> &cpus) {
    if (!cpus.empty()) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cpus[idx % cpus.size()], &set);
      sched_setaffinity(0, sizeof set, &set);
    }
    uint64_t seen = 0;
    for (;;) {
      int spins = 0;
      while (gen.load(std::memory_order_acquire) == seen && !stop.load(std::memory_order_acquire)) {
        if (++spins < 20000) _mm_pause();
        else gen.wait(seen, std::memory_order_acquire);
      }
      if (stop.load(std::memory_order_acquire)) return;
      seen = gen.load(std::memory_order_acquire);
      const int total = njobs * (gu_units + dn_units);
      for (;;) {
        const int u = next.fetch_add(1, std::memory_order_relaxed);
        if (u >= total) break;
        process(u);
      }
      if (finished.fetch_add(1, std::memory_order_acq_rel) + 1 == nthreads) {
        done_gen.store(seen, std::memory_order_release);
        done_gen.notify_all();
      }
    }
  }
};

CpuExpertPool::CpuExpertPool(int hidden, int inter, float limit, int threads, const std::vector<int> &cpus, int v8) : p_(new Impl) {
  if (!cpu_experts_supported()) throw std::runtime_error("cpu_experts: this CPU has no AVX2 + F16C");
  check_shape(hidden, inter);
  if (threads < 1) throw std::invalid_argument("cpu_experts: threads < 1");
  p_->hidden = hidden;
  p_->inter = inter;
  p_->limit = limit;
  p_->nthreads = threads;
  p_->v8 = xenithium::ds41::xf4_v8::resolve(v8);
  p_->lay = cpu_expert_layout(hidden, inter);
  p_->gu_units = inter / 32;
  p_->dn_units = hidden / 64;
  p_->xf.resize(hidden);
  for (int i = 0; i < threads; ++i) p_->workers.emplace_back([this, i, cpus] { p_->worker(i, cpus); });
}

CpuExpertPool::~CpuExpertPool() {
  wait();
  p_->stop.store(true, std::memory_order_release);
  p_->gen.fetch_add(1, std::memory_order_release);
  p_->gen.notify_all();
  for (auto &t : p_->workers) t.join();
}

int CpuExpertPool::threads() const { return p_->nthreads; }

void CpuExpertPool::submit(const uint16_t *x_bf16, const CpuExpertJob *jobs, int n) {
  wait();
  Impl &s = *p_;
  if (n <= 0) return;
  for (int i = 0; i < s.hidden; ++i) s.xf[i] = bf16_to_f(x_bf16[i]);
  if (s.act.size() < static_cast<size_t>(n) * s.inter) s.act.resize(static_cast<size_t>(n) * s.inter);
  if (s.gu_cap < static_cast<size_t>(n)) {
    s.gu_done.reset(new std::atomic<int>[n]);
    s.gu_cap = n;
  }
  for (int j = 0; j < n; ++j) s.gu_done[j].store(0, std::memory_order_relaxed);
  s.jobs = jobs;
  s.njobs = n;
  s.next.store(0, std::memory_order_relaxed);
  s.finished.store(0, std::memory_order_relaxed);
  s.submitted = s.gen.load(std::memory_order_relaxed) + 1;
  s.gen.store(s.submitted, std::memory_order_release);
  s.gen.notify_all();
}

void CpuExpertPool::wait() {
  Impl &s = *p_;
  for (;;) {
    const uint64_t d = s.done_gen.load(std::memory_order_acquire);
    if (d == s.submitted) return;
    s.done_gen.wait(d, std::memory_order_acquire);
  }
}

}  // namespace xenithium::arch::ds41
