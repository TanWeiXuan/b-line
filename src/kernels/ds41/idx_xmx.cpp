// Xenithium · ds41 indexer score on XMX (ESIMD, bf16 DPAS). See idx_xmx.hpp. Own TU: 256 GRF (-doubleGRF at link) like iqk_xmx.cpp / trunk_xmx.cpp.
// One work-item = NT tokens x one 16-key tile: acc[NT][4 head groups of 8] = 8 GRF each; the key tile (16 keys x 128 dims) is gathered once per 16-dim step and
// reused for all NT x 4 DPAS. Tiles wholly beyond a token's visible rows only write -inf / the masked keys.
#include <sycl/ext/intel/esimd.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "ds41/id_range_guard.hpp"
#include "ds41/idx_xmx.hpp"

namespace xenithium::kernels::ds41 {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
namespace A = xenithium::ds41::attn;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace {
template <int NT> class IdxScoreXmxK;
constexpr int kH = 32, kD = 128, kHG = 4, kWg = 4, kCB = 8;
constexpr int kNT = 2;

inline float bf16_to_f(uint16_t b) { return __builtin_bit_cast(float, static_cast<uint32_t>(b) << 16); }
inline float bfround_f(float f) {
  const uint32_t u = __builtin_bit_cast(uint32_t, f);
  const uint32_t r = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
  return __builtin_bit_cast(float, r);
}
// c840: e2m1 nibble -> float (exact; magnitudes {0,.5,1,1.5,2,3,4,6}, sign bit 3), vectorised, no table: the same values as
// attn_core.hpp e2m1_val. Bit assembly for m >= 2: exponent 126 + (m >> 1), mantissa bit 22 = m & 1; m = 0 / 1 special-cased. Sign =
// nibble bit 3, so code 8 stays -0.0. Used by the nvfp4 compressed-row decode (XEN_DS41_KV_FP4 pools).
template <int N>
inline esimd::simd<float, N> e2m1_f32(const esimd::simd<uint32_t, N> &nib) {
  const esimd::simd<uint32_t, N> m = nib & 7u;
  esimd::simd<uint32_t, N> bits = ((esimd::simd<uint32_t, N>(126u) + (m >> 1)) << 23) | ((m & 1u) << 22);
  bits.merge(esimd::simd<uint32_t, N>(0u), m == 0u);
  bits.merge(esimd::simd<uint32_t, N>(0x3f000000u), m == 1u);
  bits |= (nib & 8u) << 28;
  return bits.template bit_cast_view<float>();
}

std::atomic<uint64_t> &launch_counter() { static std::atomic<uint64_t> n{0}; return n; }
}  // namespace

bool idx_xmx_enabled() {
  static const bool on = [] { const char *e = std::getenv("XEN_DS41_IDX_XMX"); return e && std::strcmp(e, "1") == 0; }();
  return on;
}
// c840: ported from the c707/c727 branch (XEN_DS41_IDX_XMX=1, default off); the full-row score of prompt chunks at 1M context is the indexer's dominant term.
bool idx_xmx_supported(const A::IdxScoreArgs &a) {
  // c840: the full-row variant with bf16 or nvfp4 index keys (XEN_DS41_KV_FP4; the nvfp4 rows are decoded to bf16 in the gather). The candidate-block
  // variant (layers 24..36, <= 16K rows per token) and the step-graph fixed grids (dyn_width / grid_rows) keep the scalar fast kernel.
  return a.cblk == nullptr && (a.keys != nullptr || (a.keysq != nullptr && a.keyss != nullptr)) && !(a.keys && a.keysq) && a.keys_tok_stride == 0 && a.width > 0 && a.tokens > 0 && a.width < (1 << 30) &&
         a.stride >= a.width && !a.dyn_width && a.grid_rows == 0 && a.q && a.w && a.visible && a.score;
}

uint64_t idx_xmx_launch_count() { return launch_counter().load(); }

sycl::event attn_idx_score_xmx(sycl::queue &q, const A::IdxScoreArgs &args, uint32_t *tm, uint32_t *bm, uint32_t *bk) {
  if (!idx_xmx_supported(args) || !args.q || !args.w || !args.visible || !args.score) throw std::invalid_argument("attn_idx_score_xmx: unsupported arguments");
  if (const uint64_t n = launch_counter().fetch_add(1) + 1; n == 1 || n % 4096 == 0)
    std::fprintf(stderr, "c840: XEN_DS41_IDX_XMX indexer score launch #%llu (tokens %d, width %d, %s keys)\n", static_cast<unsigned long long>(n), args.tokens, args.width,
                 args.keysq ? "nvfp4" : "bf16");
  const A::IdxScoreArgs a = args;
  const int tiles = (a.width + 15) / 16;
  const int tilesP = (tiles + kWg - 1) / kWg * kWg;
  const int tgroups = (a.tokens + kNT - 1) / kNT;
  const size_t nwork = static_cast<size_t>(static_cast<int64_t>(tgroups) * tilesP);  // exactly tgroups * tilesP work-items (tilesP is a multiple of kWg)
  const int64_t tmst = (a.stride + 15) / 16, bkst = (a.stride + 7) / 8;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<IdxScoreXmxK<kNT>>(sycl::nd_range<1>(nwork, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      // Work-group geometry: the 4 work-items of a group are 4 consecutive 16-key tiles of the SAME token pair (tiles padded to a multiple of 4), so the
      // DPAS branch below depends only on (token pair, first tile of the group): uniform over the work-group (c691 rule: every DPAS is entered by the whole group).
      // c840 L2 ordering: the work-group id is (tile strip, token pair) with the token pair INNER, so the work-groups that read the same 64-key strip (16 KB)
      // for all tgroups token pairs are consecutive and run together: the strip is fetched from DRAM once and reused by the other pairs. Token-pair-major
      // order (the c707 port) swept the whole key row for one pair before the next, i.e. tgroups x the key bytes from DRAM (8 GB for T=64 at width 1M).
      const int64_t gid = static_cast<int64_t>(it.get_global_id(0));
      const int64_t G = gid / kWg;
      const int jt = static_cast<int>(gid % kWg);  // the 16-key tile within the group's 4
      const int tg = static_cast<int>(G % tgroups), tgrp = static_cast<int>(G / tgroups);
      const int tl_raw = tgrp * kWg + jt;
      const bool valid = tl_raw < tiles;
      const int tl = tl_raw < tiles ? tl_raw : tiles - 1;  // padded tiles recompute the last real tile; their stores are masked
      const int row0 = tl * 16;

      int tok[kNT], vis[kNT];
      bool tok_ok[kNT];
      bool any_vis = false;
      const int grp_row0 = tgrp * kWg * 16;  // first row of the group's first tile
#pragma unroll
      for (int j = 0; j < kNT; ++j) {
        const int t = tg * kNT + j;
        tok_ok[j] = t < a.tokens;
        tok[j] = tok_ok[j] ? t : a.tokens - 1;
        vis[j] = a.visible[tok[j]];
        any_vis = any_vis || (tok_ok[j] && vis[j] > grp_row0);
      }

      esimd::simd<float, 128> acc[kNT * kHG];
#pragma unroll
      for (int i = 0; i < kNT * kHG; ++i) acc[i] = 0.f;

      if (any_vis) {
        // 64-bit pointer to this tile's first key row; the gather offsets inside the tile (<= 16 rows) stay 32-bit
        const uint32_t *k32 = a.keys ? reinterpret_cast<const uint32_t *>(a.keys) + static_cast<int64_t>(row0) * (kD / 2) : nullptr;
        const uint8_t *kq = a.keysq ? a.keysq + static_cast<int64_t>(row0) * A::kIdxQBytes : nullptr;  // c840: nvfp4 keys (64 code bytes + 4 e8m0 scales per row)
        const uint8_t *ksq = a.keysq ? a.keyss + static_cast<int64_t>(row0) * A::kIdxSBytes : nullptr;
        const esimd::simd<int32_t, 16> lane(0, 1);
        esimd::simd<int32_t, 16> rowc = lane + row0;
        rowc = esimd::min<int32_t, 16>(rowc, a.width - 1);
        esimd::simd<int32_t, 16> rel = rowc - row0;
        const esimd::simd<uint32_t, 16> kbase = rel.template bit_cast_view<uint32_t>() * 256u;  // byte offset of the key row inside the tile
        const esimd::simd<uint32_t, 16> relq = rel.template bit_cast_view<uint32_t>() * static_cast<uint32_t>(A::kIdxQBytes);
        const esimd::simd<uint32_t, 16> rels = rel.template bit_cast_view<uint32_t>() * static_cast<uint32_t>(A::kIdxSBytes);
        for (int ks = 0; ks < kD / 16; ++ks) {
          esimd::simd<uint32_t, 128> Bu;
          if (a.keysq) {
            // c840: decode 16 keys x 16 dims of nvfp4 (8 code bytes + one e8m0 scale per key) to bf16 VNNI dwords, same arithmetic as the scalar nvfp4 path
            const esimd::simd<uint8_t, 16> sb = esimd::gather<uint8_t, 16>(ksq, rels + static_cast<uint32_t>(ks >> 1));
            esimd::simd<uint32_t, 16> sbit = (esimd::simd<uint32_t, 16>)sb << 23;  // e8m0: 2^(b-127)
            const esimd::simd<float, 16> sv = sbit.template bit_cast_view<float>();
#pragma unroll
            for (int p = 0; p < 8; ++p) {
              const esimd::simd<uint8_t, 16> by = esimd::gather<uint8_t, 16>(kq, relq + static_cast<uint32_t>(ks * 8 + p));
              const esimd::simd<uint32_t, 16> nlo = by & 0x0fu, nhi = by >> 4;
              esimd::simd<bf16, 16> blo = e2m1_f32(nlo) * sv, bhi = e2m1_f32(nhi) * sv;
              const esimd::simd<uint32_t, 16> ulo = blo.template bit_cast_view<uint16_t>(), uhi = bhi.template bit_cast_view<uint16_t>();
              Bu.template select<16, 1>(p * 16) = ulo | (uhi << 16);
            }
          } else {
#pragma unroll
            for (int p = 0; p < 8; ++p) Bu.template select<16, 1>(p * 16) = esimd::gather<uint32_t, 16>(k32, kbase + static_cast<uint32_t>((ks * 8 + p) * 4));
          }
          const esimd::simd<bf16, 256> B = Bu.template bit_cast_view<bf16>();
#pragma unroll
          for (int j = 0; j < kNT; ++j) {
            const uint32_t *qrow = reinterpret_cast<const uint32_t *>(a.q + static_cast<int64_t>(tok[j]) * kH * kD);
#pragma unroll
            for (int hg = 0; hg < kHG; ++hg) {
              esimd::simd<uint32_t, 64> Au;
#pragma unroll
              for (int m = 0; m < 8; ++m) Au.template select<8, 1>(m * 8) = esimd::block_load<uint32_t, 8>(qrow + (hg * 8 + m) * (kD / 2) + ks * 8);
              const esimd::simd<bf16, 128> Ab = Au.template bit_cast_view<bf16>();
              acc[j * kHG + hg] = xmx::dpas<8, 8, float, float, bf16, bf16>(acc[j * kHG + hg], B, Ab);
            }
          }
        }
      }

      const esimd::simd<int32_t, 16> lane(0, 1);
      const esimd::simd<int32_t, 16> row = lane + row0;
#pragma unroll
      for (int j = 0; j < kNT; ++j) {
        const int t = tok[j];
        esimd::simd<float, 16> s(0.f);
        if (any_vis) {
#pragma unroll
          for (int hg = 0; hg < kHG; ++hg)
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              const int hh = hg * 8 + m;
              const float wv = bfround_f(bf16_to_f(a.w[static_cast<int64_t>(t) * kH + hh]) * a.wscale);
              esimd::simd<float, 16> v = acc[j * kHG + hg].template select<16, 1>(m * 16);
              v = esimd::max<float, 16>(v, 0.f);
              s = s + v * wv;
            }
        }
        const esimd::simd_mask<16> vm = (row < vis[j]) && (row < a.width);
        s.merge(esimd::simd<float, 16>(-__builtin_huge_valf()), !vm);
        const esimd::simd_mask<16> inw = row < a.width;
        if (valid && tok_ok[j]) {
          esimd::simd<uint32_t, 16> off(0u, 4u);  // lane byte offsets only; the 64-bit part (token row, tile row) is in the pointer
          esimd::scatter<float, 16>(a.score + static_cast<int64_t>(t) * a.stride + static_cast<int64_t>(row0), off, s, inw);
          if (tm) {
            const esimd::simd<uint32_t, 16> u = s.template bit_cast_view<uint32_t>();
            const esimd::simd<uint32_t, 16> msk = (u >> 31) * 0x7fffffffu + 0x80000000u;
            esimd::simd<uint32_t, 16> key = u ^ msk;
            const uint32_t ninf_u = __builtin_bit_cast(uint32_t, -__builtin_huge_valf());
            const uint32_t ninf = ninf_u ^ ((ninf_u >> 31) * 0x7fffffffu + 0x80000000u);
            key.merge(esimd::simd<uint32_t, 16>(ninf), !inw);
            const uint32_t m16 = esimd::hmax<uint32_t, uint32_t, 16>(key);
            const int pin = vis[j] >= 1 ? (vis[j] - 1) / kCB : -1;
            tm[static_cast<int64_t>(t) * tmst + tl] = m16;
            if (bm) bm[static_cast<int64_t>(t) * tmst + tl] = (pin >= 0 && tl == pin / 2) ? 0xFFFFFFFFu : m16;
            if (bk) {
#pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                const int b = tl * 2 + hf;
                if (b * 8 < a.width) {
                  const uint32_t m8 = esimd::hmax<uint32_t, uint32_t, 8>(key.template select<8, 1>(hf * 8));
                  bk[static_cast<int64_t>(t) * bkst + b] = b == pin ? 0xFFFFFFFFu : m8;
                }
              }
            }
          }
        }
      }
    });
  });
}
}  // namespace xenithium::kernels::ds41
