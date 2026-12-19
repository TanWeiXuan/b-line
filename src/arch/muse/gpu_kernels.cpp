// Xenithium · muse arch: the B70 (SYCL) kernels of the Muse-Glimmer-1.5-30B GPU path.
// Changed in 2026 by nxtlvltech: new file for the GPU path (not upstream; see NOTICE, CHANGES.md).
//
// The numeric contract is the M1 host forward over the w4g32 pack (the CPU "w4g32 reference"):
//   W4 ct_zp g32: w = bf16_round((q - z) * s)   (one BF16 rounding per weight, then F32)
//   everything else F32: RMSNorm (centered gains precomputed 1 + w), per-head Q/K norms, RoPE, softmax attention,
//   SwiGLU, final norm, head softcap. F32 KV cache.
// Orderings differ from the CPU's sequential sums, so logits agree to F32 summation noise, not bit for bit.
#include "gpu_kernels.hpp"

#include <cmath>
#include <cstdint>

namespace xenithium::arch::muse::gpu {
namespace {

inline float bf16_round(float f) {
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  return __builtin_bit_cast(float, u);
}

inline float butterfly16(sycl::sub_group sg, float v) {
  v += sycl::permute_group_by_xor(sg, v, 8);
  v += sycl::permute_group_by_xor(sg, v, 4);
  v += sycl::permute_group_by_xor(sg, v, 2);
  v += sycl::permute_group_by_xor(sg, v, 1);
  return v;
}

}  // namespace

// ---- embedding row: W4 dequant + weight-less RMSNorm -----------------------------------------------------------------
namespace {
class EmbedK;
}
void embed_norm(sycl::queue &q, const W4Mat &embed, int32_t token, float eps, float *h) {
  const int D = embed.k;
  const int nb = D / 32;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(256), cgh);
    cgh.parallel_for<EmbedK>(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const uint32_t *cw = embed.codes + static_cast<int64_t>(token) * (D / 8);
      const uint32_t *zw = embed.zp + static_cast<int64_t>(token >> 3) * nb;
      const sycl::half *sc = embed.scale + static_cast<int64_t>(token) * nb;
      const int zsh = 4 * (token & 7);
      const int per = (D + 255) / 256;
      float ss = 0.0f;
      for (int i = 0; i < per; ++i) {
        const int j = tid + i * 256;
        if (j >= D) break;
        const int g = j >> 5;
        const uint32_t w = cw[j >> 3];
        const float qv = static_cast<float>((w >> (4 * (j & 7))) & 15u);
        const float z = static_cast<float>((zw[g] >> zsh) & 15u);
        const float v = bf16_round((qv - z) * static_cast<float>(sc[g]));
        h[j] = v;
        ss += v * v;
      }
      red[tid] = ss;
      it.barrier(sycl::access::fence_space::local_space);
      for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        it.barrier(sycl::access::fence_space::local_space);
      }
      const float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(D) + eps);
      for (int i = 0; i < per; ++i) {
        const int j = tid + i * 256;
        if (j >= D) break;
        h[j] *= inv;
      }
    });
  });
}

// ---- W4 GEMV: y[r][n] = W4[n,k] x[r][k]; 16-lane sub-group per output row, 4 rows per work-group; a work-group
// keeps RMAX input rows' accumulators so the weight bytes are read once per RMAX rows ----------------------------
namespace {
template <int RMAX> class GemvW4K;
template <int RMAX>
void gemv_w4_impl(sycl::queue &q, const W4Mat &w, const float *x, int rows, float *y) {
  const int n = w.n, k = w.k, nb = k / 32;
  const int ncg = (n + 3) / 4;
  const int nrb = (rows + RMAX - 1) / RMAX;
  const int64_t wgs = static_cast<int64_t>(ncg) * nrb;
  q.parallel_for<GemvW4K<RMAX>>(sycl::nd_range<1>(static_cast<size_t>(wgs) * 64, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
    const sycl::sub_group sg = it.get_sub_group();
    const int lane = static_cast<int>(sg.get_local_linear_id());
    const int64_t wid = static_cast<int64_t>(it.get_group(0));
    const int cb = static_cast<int>(wid % ncg), rb = static_cast<int>(wid / ncg);
    const int row = cb * 4 + static_cast<int>(sg.get_group_linear_id());
    if (row >= n) return;
    const int r0 = rb * RMAX;
    const uint32_t *cw = w.codes + static_cast<int64_t>(row) * (k / 8);
    const sycl::half *sc = w.scale + static_cast<int64_t>(row) * nb;
    const uint32_t *zw = w.zp + static_cast<int64_t>(row >> 3) * nb;
    const int zsh = 4 * (row & 7);
    float acc[RMAX];
#pragma unroll
    for (int r = 0; r < RMAX; ++r) acc[r] = 0.0f;
    for (int g = lane; g < nb; g += 16) {
      const sycl::uint4 c = *reinterpret_cast<const sycl::uint4 *>(cw + g * 4);
      const float s = static_cast<float>(sc[g]);
      const float z = static_cast<float>((zw[g] >> zsh) & 15u);
      const uint32_t words[4] = {c[0], c[1], c[2], c[3]};
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        const uint32_t wd = words[wi];
        float wv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = bf16_round((static_cast<float>((wd >> (4 * i)) & 15u) - z) * s);
        const int kb = g * 32 + wi * 8;
#pragma unroll
        for (int r = 0; r < RMAX; ++r) {
          if (r0 + r < rows) {
            const float *xr = x + static_cast<int64_t>(r0 + r) * k + kb;
            const sycl::float4 a = *reinterpret_cast<const sycl::float4 *>(xr);
            const sycl::float4 b = *reinterpret_cast<const sycl::float4 *>(xr + 4);
            acc[r] += wv[0] * a[0] + wv[1] * a[1] + wv[2] * a[2] + wv[3] * a[3] + wv[4] * b[0] + wv[5] * b[1] + wv[6] * b[2] + wv[7] * b[3];
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RMAX; ++r) {
      if (r0 + r < rows) {
        const float v = butterfly16(sg, acc[r]);
        if (lane == 0) y[static_cast<int64_t>(r0 + r) * n + row] = v;
      }
    }
  });
}
}  // namespace

void gemv_w4(sycl::queue &q, const W4Mat &w, const float *x, int rows, float *y) {
  if (rows <= 1)
    gemv_w4_impl<1>(q, w, x, rows, y);
  else
    gemv_w4_impl<kGemvRows>(q, w, x, rows, y);
}

// ---- Q/K per-head RMSNorm, RoPE (local layers only) and KV write ------------------------------------------------------
namespace {
class QkRopeKvK;
}
void qk_rope_kv(sycl::queue &q, const float *q_in, const float *k_in, const float *v_in, float *q_out, float *k_cache, float *v_cache, int rows,
                int64_t pos0, const float *inv_freq, int heads, int kv_heads, int head_dim, float qk_scale, float eps, bool local,
                int64_t cap) {
  const int half = head_dim / 2;
  const int groups = heads + kv_heads;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(half), cgh);
    cgh.parallel_for<QkRopeKvK>(sycl::nd_range<1>(static_cast<size_t>(rows) * groups * half, half), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int64_t gid = static_cast<int64_t>(it.get_group(0));
      const int hi = static_cast<int>(gid % groups);
      const int row = static_cast<int>(gid / groups);
      const int64_t pos = pos0 + row;
      const int64_t slot = local ? (pos % cap) : pos;
      float a, b;
      const float *src;
      if (hi < heads) {
        src = q_in + (static_cast<int64_t>(row) * heads + hi) * head_dim;
      } else {
        src = k_in + (static_cast<int64_t>(row) * kv_heads + (hi - heads)) * head_dim;
      }
      a = src[tid];
      b = src[tid + half];
      red[tid] = a * a + b * b;
      it.barrier(sycl::access::fence_space::local_space);
      for (int stride = half / 2; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        it.barrier(sycl::access::fence_space::local_space);
      }
      float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(head_dim) + eps);
      if (hi < heads) {
        float *dst = q_out + (static_cast<int64_t>(row) * heads + hi) * head_dim;
        const float aa = a * (inv * qk_scale), bb = b * (inv * qk_scale);
        if (local) {
          const float f = static_cast<float>(pos) * inv_freq[tid];
          const float c = sycl::cos(f), s = sycl::sin(f);
          dst[tid] = aa * c - bb * s;
          dst[tid + half] = bb * c + aa * s;
        } else {
          dst[tid] = aa;
          dst[tid + half] = bb;
        }
      } else {
        const int kh = hi - heads;
        float *kdst = k_cache + (slot * kv_heads + kh) * head_dim;
        const float aa = a * inv, bb = b * inv;
        if (local) {
          const float f = static_cast<float>(pos) * inv_freq[tid];
          const float c = sycl::cos(f), s = sycl::sin(f);
          kdst[tid] = aa * c - bb * s;
          kdst[tid + half] = bb * c + aa * s;
        } else {
          kdst[tid] = aa;
          kdst[tid + half] = bb;
        }
        const float *vsrc = v_in + (static_cast<int64_t>(row) * kv_heads + kh) * head_dim;
        float *vdst = v_cache + (slot * kv_heads + kh) * head_dim;
        vdst[tid] = vsrc[tid];
        vdst[tid + half] = vsrc[tid + half];
      }
    });
  });
}

// ---- gated GQA attention ---------------------------------------------------------------------------------------------
namespace {
class GatedAttnK;
}
void gated_attn(sycl::queue &q, const float *q_in, const float *k_cache, const float *v_cache, const float *gate, float *out, int rows,
                int64_t pos0, int heads, int kv_heads, int head_dim, bool local, int64_t cap, int64_t window) {
  // head_dim 128: 16 lanes x 8 dims, 8 sub-groups per work-group (128 items).
  const int per = head_dim / 16;
  const int rep = heads / kv_heads;
  const float attn_scale = 1.0f / sycl::sqrt(static_cast<float>(head_dim));
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> slm(sycl::range<1>(8 * head_dim + 16), cgh);
    cgh.parallel_for<GatedAttnK>(sycl::nd_range<1>(static_cast<size_t>(rows) * heads * 128, 128),
                                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int tid = static_cast<int>(it.get_local_id(0));
      const sycl::sub_group sg = it.get_sub_group();
      const int s = static_cast<int>(sg.get_group_linear_id());  // 0..7
      const int lane = static_cast<int>(sg.get_local_linear_id());
      const int64_t gid = static_cast<int64_t>(it.get_group(0));
      const int row = static_cast<int>(gid / heads), h = static_cast<int>(gid % heads);
      const int kvh = h / rep;
      const int64_t pos = pos0 + row;
      const int64_t j0 = local ? sycl::max<int64_t>(0, pos - (window - 1)) : 0;
      const int64_t end = pos + 1;
      const float *qb = q_in + (static_cast<int64_t>(row) * heads + h) * head_dim + lane * per;
      float qv[8];
      float acc[8];
      for (int i = 0; i < per; ++i) {
        qv[i] = qb[i];
        acc[i] = 0.0f;
      }
      float m = -3.402823466e+38f, l = 0.0f;
      for (int64_t j = j0 + s; j < end; j += 8) {
        const int64_t slot = local ? (j % cap) : j;
        const float *kj = k_cache + (slot * kv_heads + kvh) * head_dim + lane * per;
        float dot = 0.0f;
        for (int i = 0; i < per; ++i) dot += qv[i] * kj[i];
        dot = butterfly16(sg, dot);
        const float sc = dot * attn_scale;
        const float mnew = sc > m ? sc : m;
        const float alpha = sycl::exp(m - mnew);
        const float p = sycl::exp(sc - mnew);
        l = l * alpha + p;
        const float *vj = v_cache + (slot * kv_heads + kvh) * head_dim + lane * per;
        for (int i = 0; i < per; ++i) acc[i] = acc[i] * alpha + p * vj[i];
        m = mnew;
      }
      for (int i = 0; i < per; ++i) slm[s * head_dim + lane * per + i] = acc[i];
      if (lane == 0) {
        slm[8 * head_dim + s] = m;
        slm[8 * head_dim + 8 + s] = l;
      }
      it.barrier(sycl::access::fence_space::local_space);
      float M = -3.402823466e+38f;
      for (int k = 0; k < 8; ++k) M = sycl::max(M, slm[8 * head_dim + k]);
      float sum = 0.0f, lsum = 0.0f;
      for (int k = 0; k < 8; ++k) {
        const float w = sycl::exp(slm[8 * head_dim + k] - M);
        sum += w * slm[k * head_dim + tid];
        lsum += w * slm[8 * head_dim + 8 + k];
      }
      const int64_t ob = (static_cast<int64_t>(row) * heads + h) * head_dim + tid;
      const float gv = gate[ob];
      out[ob] = (sum / lsum) * (1.0f / (1.0f + sycl::exp(-gv)));
    });
  });
}

// ---- RMSNorm rows (one work-group of 256 items per row) --------------------------------------------------------------
namespace {
class RmsNormRowsK;
class RmsNormAddRowsK;
}
void rms_norm_rows(sycl::queue &q, const float *x, const float *gain, int n, float eps, int rows, float *out) {
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(256), cgh);
    cgh.parallel_for<RmsNormRowsK>(sycl::nd_range<1>(static_cast<size_t>(rows) * 256, 256), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const float *xr = x + static_cast<int64_t>(row) * n;
      float *yr = out + static_cast<int64_t>(row) * n;
      const int per = (n + 255) / 256;
      float ss = 0.0f;
      for (int i = 0; i < per; ++i) {
        const int j = tid + i * 256;
        if (j >= n) break;
        ss += xr[j] * xr[j];
      }
      red[tid] = ss;
      it.barrier(sycl::access::fence_space::local_space);
      for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        it.barrier(sycl::access::fence_space::local_space);
      }
      const float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(n) + eps);
      for (int i = 0; i < per; ++i) {
        const int j = tid + i * 256;
        if (j >= n) break;
        yr[j] = (xr[j] * inv) * gain[j];
      }
    });
  });
}

void rms_norm_add_rows(sycl::queue &q, const float *x, const float *gain, int n, float eps, const float *resid, int rows, float *out) {
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(256), cgh);
    cgh.parallel_for<RmsNormAddRowsK>(sycl::nd_range<1>(static_cast<size_t>(rows) * 256, 256), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      const int row = static_cast<int>(it.get_group(0));
      const float *xr = x + static_cast<int64_t>(row) * n;
      const float *rr = resid + static_cast<int64_t>(row) * n;
      float *yr = out + static_cast<int64_t>(row) * n;
      const int per = (n + 255) / 256;
      float ss = 0.0f;
      for (int i = 0; i < per; ++i) {
        const int j = tid + i * 256;
        if (j >= n) break;
        ss += xr[j] * xr[j];
      }
      red[tid] = ss;
      it.barrier(sycl::access::fence_space::local_space);
      for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) red[tid] += red[tid + stride];
        it.barrier(sycl::access::fence_space::local_space);
      }
      const float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(n) + eps);
      for (int i = 0; i < per; ++i) {
        const int j = tid + i * 256;
        if (j >= n) break;
        yr[j] = rr[j] + (xr[j] * inv) * gain[j];
      }
    });
  });
}

// ---- elementwise: SwiGLU and the head softcap ------------------------------------------------------------------------
namespace {
class SwiGluK;
class SoftcapK;
}
void swiglu_rows(sycl::queue &q, const float *gate, const float *up, int n, int rows, float *out) {
  const int64_t total = static_cast<int64_t>(n) * rows;
  q.parallel_for<SwiGluK>(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    const float g = gate[i];
    out[i] = (g / (1.0f + sycl::exp(-g))) * up[i];
  });
}

void softcap_rows(sycl::queue &q, float *logits, int n, int rows, float mult, float cap) {
  const int64_t total = static_cast<int64_t>(n) * rows;
  q.parallel_for<SoftcapK>(sycl::range<1>(static_cast<size_t>(total)), [=](sycl::id<1> id) {
    const int64_t i = static_cast<int64_t>(id[0]);
    logits[i] = sycl::tanh((logits[i] * mult) / cap) * cap;
  });
}

}  // namespace xenithium::arch::muse::gpu
