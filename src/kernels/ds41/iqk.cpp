// Xenithium - ds41 compact-expert launches. See iqk.hpp. Our port on Xenithium (Niluthon, Apache-2.0).
#include "ds41/iqk.hpp"
#include "ds41/id_range_guard.hpp"

#ifndef IQ_CH
#define IQ_CH 2
#endif
namespace xenithium::kernels::ds41 {
namespace {
constexpr int kSg = 16;
template <class T> class IqMoeGateUp;
class IqMoeDown;
template <class T, int R> class IqGemvRows;

// Lane partial of the row: sub-blocks lane, lane + 16, ... (iq_row_lane with a runtime format, device-side).
template <class T>
inline float lane_dot(int fmt, const uint8_t *row, int nb, int lane, const T *x) { return iq_row_lane(fmt, row, nb, lane, x); }

// xor butterfly across the 16 lanes of a sub-group (iq_butterfly16's order).
inline float butterfly(sycl::sub_group sg, float v) {
  for (int off = 8; off >= 1; off >>= 1) v += sycl::permute_group_by_xor(sg, v, off);
  return v;
}
}  // namespace

template <class T>
sycl::event iq_moe_gate_up(sycl::queue &q, const IqMoeShape &s, int rows, const T *x, const int *idx, const float *weight, const IqExpertTable &t, float *act) {
  const IqMoeShape sh = s;
  constexpr int kColsPerWg = 8;  // one sub-group per column (gate and up)
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<IqMoeGateUp<T>>(
        sycl::nd_range<2>({static_cast<size_t>(rows) * s.topk, static_cast<size_t>(s.inter / kColsPerWg) * kColsPerWg * kSg}, {1, kColsPerWg * kSg}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
          const int rj = static_cast<int>(it.get_group(0)), wg = static_cast<int>(it.get_group(1));
          sycl::sub_group sg = it.get_sub_group();
          const int lane = static_cast<int>(sg.get_local_linear_id()), sgi = static_cast<int>(sg.get_group_linear_id());
          const int col = wg * kColsPerWg + sgi;
          const int e = idx[rj], row = rj / sh.topk, nb = sh.hidden / kIqBlock;
          if (e < 0) {
            if (lane == 0) act[static_cast<int64_t>(rj) * sh.inter + col] = 0.f;
            return;
          }
          const int fmt = t.gu_fmt[e];
          const int64_t rb = static_cast<int64_t>(nb) * kIqBlockBytes[fmt];
          const uint8_t *base = t.gu[e];
          const T *xr = x + static_cast<int64_t>(row) * sh.hidden;
          const float g = butterfly(sg, lane_dot(fmt, base + col * rb, nb, lane, xr));
          const float u = butterfly(sg, lane_dot(fmt, base + (static_cast<int64_t>(sh.inter) + col) * rb, nb, lane, xr));
          if (lane == 0) {
            float gg = sh.ref_round ? iq_bf16_round(g) : g, uu = sh.ref_round ? iq_bf16_round(u) : u;
            if (sh.limit > 0.f) {
              uu = uu > sh.limit ? sh.limit : (uu < -sh.limit ? -sh.limit : uu);
              gg = gg > sh.limit ? sh.limit : gg;
            }
            float v = gg / (1.f + sycl::exp(-gg)) * uu * weight[rj];
            act[static_cast<int64_t>(rj) * sh.inter + col] = sh.ref_round ? iq_bf16_round(v) : v;
          }
        });
  });
}

sycl::event iq_moe_down(sycl::queue &q, const IqMoeShape &s, int rows, const int *idx, const IqExpertTable &t, const float *act, float *y) {
  const IqMoeShape sh = s;
  constexpr int kColsPerWg = 4;  // sub-group per (column, pick): 4 * topk sub-groups per work-group (<= 32)
  const int wgsz = kColsPerWg * s.topk * kSg;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(kColsPerWg * 8), h);
    h.parallel_for<IqMoeDown>(
        sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(s.hidden / kColsPerWg) * wgsz}, {1, static_cast<size_t>(wgsz)}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
          const int row = static_cast<int>(it.get_group(0)), wg = static_cast<int>(it.get_group(1));
          sycl::sub_group sg = it.get_sub_group();
          const int lane = static_cast<int>(sg.get_local_linear_id()), sgi = static_cast<int>(sg.get_group_linear_id());
          const int cl = sgi / sh.topk, j = sgi % sh.topk, col = wg * kColsPerWg + cl;
          const int e = idx[static_cast<int64_t>(row) * sh.topk + j], nb = sh.inter / kIqBlock;
          float part = 0.f;
          if (e >= 0) {
            const int fmt = t.dn_fmt[e];
            const uint8_t *rowp = t.dn[e] + static_cast<int64_t>(col) * nb * kIqBlockBytes[fmt];
            const float *ax = act + (static_cast<int64_t>(row) * sh.topk + j) * sh.inter;
            part = butterfly(sg, lane_dot(fmt, rowp, nb, lane, ax));
          }
          if (lane == 0) slm[cl * 8 + j] = sh.ref_round ? iq_bf16_round(part) : part;
          sycl::group_barrier(it.get_group());
          if (j == 0 && lane == 0) {
            float a = 0.f;
            if (sh.ref_round) {
              int ord[8];
              const int n = iq_pick_order(idx + static_cast<int64_t>(row) * sh.topk, sh.topk, ord);
              for (int i = 0; i < n; ++i) a += slm[cl * 8 + ord[i]];
            } else {
              for (int i = 0; i < sh.topk; ++i) a += slm[cl * 8 + i];
            }
            y[static_cast<int64_t>(row) * sh.hidden + col] = a;
          }
        });
  });
}

namespace {
// One launch: RR activation rows r0 .. r0 + RR - 1 share one pass over the weights.
template <class T, int RR>
sycl::event gemv_launch(sycl::queue &q, int fmt, int N, int nb, const T *x, int r0, const uint8_t *W, float *y) {
  const int K = nb * kIqBlock, bb = kIqBlockBytes[fmt];
  const int64_t rb = static_cast<int64_t>(nb) * bb;
  constexpr int kRowsPerWg = 8;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<IqGemvRows<T, RR>>(sycl::nd_range<1>({static_cast<size_t>(N / kRowsPerWg) * kRowsPerWg * kSg}, {kRowsPerWg * kSg}),
                                      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      sycl::sub_group sg = it.get_sub_group();
      const int lane = static_cast<int>(sg.get_local_linear_id());
      const int n = static_cast<int>(it.get_group(0)) * kRowsPerWg + static_cast<int>(sg.get_group_linear_id());
      const uint8_t *row = W + n * rb;
      const int nsub = nb * 8;
      float acc[RR];
      for (int r = 0; r < RR; ++r) acc[r] = 0.f;
      for (int sidx = lane; sidx < nsub; sidx += kSg) {
        float w[32];
        iq_sub_dequant(fmt, row + static_cast<int64_t>(sidx >> 3) * bb, sidx & 7, w);
        for (int r = 0; r < RR; ++r) {
          const T *xr = x + static_cast<int64_t>(r0 + r) * K + sidx * 32;
          float g[4];
          for (int l = 0; l < 4; ++l) {
            float a = 0.f;
            for (int j = 0; j < 8; ++j) a += w[8 * l + j] * static_cast<float>(xr[8 * l + j]);
            g[l] = a;
          }
          acc[r] += (g[0] + g[1]) + (g[2] + g[3]);
        }
      }
      for (int r = 0; r < RR; ++r) {
        const float v = butterfly(sg, acc[r]);
        if (lane == 0) y[static_cast<int64_t>(r0 + r) * N + n] = v;
      }
    });
  });
}
}  // namespace

template <class T>
sycl::event iq_gemv(sycl::queue &q, int fmt, int N, int nb, int R, const T *x, const uint8_t *W, float *y, bool rows_kernel) {
  sycl::event ev;
  int r0 = 0;
  while (r0 < R) {
    const int left = R - r0;
    if (!rows_kernel || left < 2) { ev = gemv_launch<T, 1>(q, fmt, N, nb, x, r0, W, y); r0 += 1; }
    else if (left >= 16) { ev = gemv_launch<T, 16>(q, fmt, N, nb, x, r0, W, y); r0 += 16; }
    else if (left >= 8) { ev = gemv_launch<T, 8>(q, fmt, N, nb, x, r0, W, y); r0 += 8; }
    else if (left >= 4) { ev = gemv_launch<T, 4>(q, fmt, N, nb, x, r0, W, y); r0 += 4; }
    else { ev = gemv_launch<T, 2>(q, fmt, N, nb, x, r0, W, y); r0 += 2; }
  }
  return ev;
}

// ---- FAST path -----------------------------------------------------------------------------------------------------------------------------
namespace {
template <class T> class IqQuantRows;
class IqMoeGateUpQ8;
class IqMoeDownQ8;
template <int RR> class IqGemvQ8;
}  // namespace

template <class T>
sycl::event iq_quant_rows(sycl::queue &q, int rows, int K, const T *x, const IqQ8Buf &out) {
  const int nblk = K / 32;
  return q.parallel_for<IqQuantRows<T>>(sycl::range<1>(static_cast<size_t>(rows) * nblk), [=](sycl::id<1> id) {
    const int64_t b = static_cast<int64_t>(id[0]);
    float xv[32];
    for (int j = 0; j < 32; ++j) xv[j] = static_cast<float>(x[b * 32 + j]);
    iq_q8_block(xv, out.q + b * 32, out.d[b], out.gs + b * 4);
  });
}

sycl::event iq_moe_gate_up_q8(sycl::queue &q, const IqMoeShape &s, int rows, const IqQ8 &x, const int *idx, const float *weight, const IqExpertTable &t, const IqQ8Buf &act8) {
  const IqMoeShape sh = s;
  const IqQ8 xin = x;
  const IqQ8Buf ao = act8;
  constexpr int kCols = 32;  // one q8 block of act per work-group: 32 sub-groups, one per column
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(kCols), h);
    h.parallel_for<IqMoeGateUpQ8>(
        sycl::nd_range<2>({static_cast<size_t>(rows) * s.topk, static_cast<size_t>(s.inter / kCols) * kCols * kSg}, {1, kCols * kSg}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
          const int rj = static_cast<int>(it.get_group(0)), wg = static_cast<int>(it.get_group(1));
          const IqGrids gr = iq_host_grids();
          sycl::sub_group sg = it.get_sub_group();
          const int lane = static_cast<int>(sg.get_local_linear_id()), sgi = static_cast<int>(sg.get_group_linear_id());
          const int col = wg * kCols + sgi;
          const int e = idx[rj], row = rj / sh.topk, nb = sh.hidden / kIqBlock;
          float v = 0.f;
          if (e >= 0) {
            const int fmt = t.gu_fmt[e];
            const int64_t rb = static_cast<int64_t>(nb) * kIqBlockBytes[fmt];
            const uint8_t *base = t.gu[e];
            const IqQ8 xr{xin.q + static_cast<int64_t>(row) * sh.hidden, xin.d + static_cast<int64_t>(row) * (sh.hidden / 32), xin.gs + static_cast<int64_t>(row) * (sh.hidden / 8)};
            const float g = butterfly(sg, iq_row_lane_q8_pl<IQ_CH>(gr, fmt, base + col * rb, nb, lane, xr));
            const float u = butterfly(sg, iq_row_lane_q8_pl<IQ_CH>(gr, fmt, base + (static_cast<int64_t>(sh.inter) + col) * rb, nb, lane, xr));
            float gg = sh.ref_round ? iq_bf16_round(g) : g, uu = sh.ref_round ? iq_bf16_round(u) : u;
            if (sh.limit > 0.f) {
              uu = uu > sh.limit ? sh.limit : (uu < -sh.limit ? -sh.limit : uu);
              gg = gg > sh.limit ? sh.limit : gg;
            }
            v = gg / (1.f + sycl::exp(-gg)) * uu * weight[rj];
            if (sh.ref_round) v = iq_bf16_round(v);
          }
          if (lane == 0) slm[sgi] = v;
          sycl::group_barrier(it.get_group());
          if (sgi == 0 && lane == 0) {
            float xv[32];
            for (int j = 0; j < 32; ++j) xv[j] = slm[j];
            const int64_t b = static_cast<int64_t>(rj) * (sh.inter / 32) + wg;
            iq_q8_block(xv, ao.q + b * 32, ao.d[b], ao.gs + b * 4);
          }
        });
  });
}

sycl::event iq_moe_down_q8(sycl::queue &q, const IqMoeShape &s, int rows, const int *idx, const IqExpertTable &t, const IqQ8 &act8, float *y) {
  const IqMoeShape sh = s;
  const IqQ8 ai = act8;
  constexpr int kColsPerWg = 4;
  const int wgsz = kColsPerWg * s.topk * kSg;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(kColsPerWg * 8), h);
    h.parallel_for<IqMoeDownQ8>(
        sycl::nd_range<2>({static_cast<size_t>(rows), static_cast<size_t>(s.hidden / kColsPerWg) * wgsz}, {1, static_cast<size_t>(wgsz)}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
          const int row = static_cast<int>(it.get_group(0)), wg = static_cast<int>(it.get_group(1));
          const IqGrids gr = iq_host_grids();
          sycl::sub_group sg = it.get_sub_group();
          const int lane = static_cast<int>(sg.get_local_linear_id()), sgi = static_cast<int>(sg.get_group_linear_id());
          const int cl = sgi / sh.topk, j = sgi % sh.topk, col = wg * kColsPerWg + cl;
          const int64_t rj = static_cast<int64_t>(row) * sh.topk + j;
          const int e = idx[rj], nb = sh.inter / kIqBlock;
          float part = 0.f;
          if (e >= 0) {
            const int fmt = t.dn_fmt[e];
            const uint8_t *rowp = t.dn[e] + static_cast<int64_t>(col) * nb * kIqBlockBytes[fmt];
            const IqQ8 a{ai.q + rj * sh.inter, ai.d + rj * (sh.inter / 32), ai.gs + rj * (sh.inter / 8)};
            part = butterfly(sg, iq_row_lane_q8_pl<IQ_CH>(gr, fmt, rowp, nb, lane, a));
          }
          if (lane == 0) slm[cl * 8 + j] = sh.ref_round ? iq_bf16_round(part) : part;
          sycl::group_barrier(it.get_group());
          if (j == 0 && lane == 0) {
            float a = 0.f;
            if (sh.ref_round) {
              int ord[8];
              const int n = iq_pick_order(idx + static_cast<int64_t>(row) * sh.topk, sh.topk, ord);
              for (int i = 0; i < n; ++i) a += slm[cl * 8 + ord[i]];
            } else {
              for (int i = 0; i < sh.topk; ++i) a += slm[cl * 8 + i];
            }
            y[static_cast<int64_t>(row) * sh.hidden + col] = a;
          }
        });
  });
}

namespace {
template <int RR>
sycl::event gemv_q8_launch(sycl::queue &q, int fmt, int N, int nb, const IqQ8 &x, int r0, const uint8_t *W, float *y) {
  const int K = nb * kIqBlock, bb = kIqBlockBytes[fmt];
  const int64_t rb = static_cast<int64_t>(nb) * bb;
  const IqQ8 xi = x;
  constexpr int kRowsPerWg = 8;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<IqGemvQ8<RR>>(sycl::nd_range<1>({static_cast<size_t>(N / kRowsPerWg) * kRowsPerWg * kSg}, {kRowsPerWg * kSg}), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const IqGrids gr = iq_host_grids();
      sycl::sub_group sg = it.get_sub_group();
      const int lane = static_cast<int>(sg.get_local_linear_id());
      const int n = static_cast<int>(it.get_group(0)) * kRowsPerWg + static_cast<int>(sg.get_group_linear_id());
      const uint8_t *row = W + n * rb;
      const int nsub = nb * 8;
      float acc[RR];
      for (int r = 0; r < RR; ++r) acc[r] = 0.f;
      if constexpr (RR == 1) {
        const IqQ8 xr{xi.q + static_cast<int64_t>(r0) * K, xi.d + static_cast<int64_t>(r0) * (K / 32), xi.gs + static_cast<int64_t>(r0) * (K / 8)};
        acc[0] = iq_row_lane_q8_pl<IQ_CH>(gr, fmt, row, nb, lane, xr);
      } else
      for (int sidx = lane; sidx < nsub; sidx += kSg) {
        const uint8_t *blk = row + static_cast<int64_t>(sidx >> 3) * bb;
        for (int r = 0; r < RR; ++r) {
          uint32_t xw[8];
#ifdef IQ_EXP_NOX
          for (int i = 0; i < 8; ++i) xw[i] = 0x01010101u * (sidx + i);
#else
          std::memcpy(xw, xi.q + static_cast<int64_t>(r0 + r) * K + sidx * 32, 32);
#endif
          acc[r] += iq_sub_dot_q8(gr, fmt, blk, sidx & 7, xw, xi.d[static_cast<int64_t>(r0 + r) * (K / 32) + sidx], xi.gs + (static_cast<int64_t>(r0 + r) * (K / 8) + sidx * 4));
        }
      }
      for (int r = 0; r < RR; ++r) {
        const float v = butterfly(sg, acc[r]);
        if (lane == 0) y[static_cast<int64_t>(r0 + r) * N + n] = v;
      }
    });
  });
}
}  // namespace

sycl::event iq_gemv_q8(sycl::queue &q, int fmt, int N, int nb, int R, const IqQ8 &x, const uint8_t *W, float *y, bool rows_kernel) {
  sycl::event ev;
  int r0 = 0;
  while (r0 < R) {
    const int left = R - r0;
    if (!rows_kernel || left < 2) { ev = gemv_q8_launch<1>(q, fmt, N, nb, x, r0, W, y); r0 += 1; }
    else if (left >= 16) { ev = gemv_q8_launch<16>(q, fmt, N, nb, x, r0, W, y); r0 += 16; }
    else if (left >= 8) { ev = gemv_q8_launch<8>(q, fmt, N, nb, x, r0, W, y); r0 += 8; }
    else if (left >= 4) { ev = gemv_q8_launch<4>(q, fmt, N, nb, x, r0, W, y); r0 += 4; }
    else { ev = gemv_q8_launch<2>(q, fmt, N, nb, x, r0, W, y); r0 += 2; }
  }
  return ev;
}

template sycl::event iq_quant_rows<float>(sycl::queue &, int, int, const float *, const IqQ8Buf &);
template sycl::event iq_quant_rows<bf16>(sycl::queue &, int, int, const bf16 *, const IqQ8Buf &);

#define IQ_INST(T)                                                                                                                              \
  template sycl::event iq_moe_gate_up<T>(sycl::queue &, const IqMoeShape &, int, const T *, const int *, const float *, const IqExpertTable &, float *); \
  template sycl::event iq_gemv<T>(sycl::queue &, int, int, int, int, const T *, const uint8_t *, float *, bool);
IQ_INST(float)
IQ_INST(bf16)
#undef IQ_INST

}  // namespace xenithium::kernels::ds41
