// Xenithium · ds41 attention: compressor and indexer phases (shared by the SYCL kernels and the host path, see attn_core.hpp).
// Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT), see NOTICE.
#pragma once

#include "attn_core.hpp"

namespace xenithium::ds41::attn {

// ---- compressor: one work-group (128 items, item li owns channels 4li .. 4li+3) per OUTPUT group ----------------------------
// ratio 2: softmax over the group's scores per channel (fp32), pooled kv; ratio 1: the projected row itself. Then bf16, rmsnorm
// (the latent, pre-rope: the indexer key reads it), rope on the tail at the group's first position, fp4 fake-quant (block 16,
// E4M3 scales: the reference's compressed-KV round trip), store bf16.
// kvp[m], scp[m]: the group's member rows (fp32 [512]), m < ratio; scp unused for ratio 1.
struct CompSlm {
  float row[kD];
  float part[kPrepWG];
};
inline void comp_pool(CompSlm &S, int li, int ratio, const float *const *kvp, const float *const *scp) {
  float ss = 0.f;
  for (int i = 0; i < 4; ++i) {
    const int c = li * 4 + i;
    float v;
    if (ratio == 1) {
      v = kvp[0][c];
    } else {
      float mx = kNegInf;
      for (int m = 0; m < ratio; ++m) mx = fmax_(mx, scp[m][c]);
      float sum = 0.f, acc = 0.f;
      for (int m = 0; m < ratio; ++m) {
        const float e = fexp(scp[m][c] - mx);
        sum += e;
        acc += e * kvp[m][c];
      }
      v = acc / sum;
    }
    v = bfround(v);  // norm(kv.to(dtype))
    S.row[c] = v;
    ss += v * v;
  }
  S.part[li] = ss;
}
inline void comp_norm(CompSlm &S, int li, const float *w, float eps) {
  const float r = frsqrt(sum_partials(S.part, kPrepWG) / static_cast<float>(kD) + eps);
  for (int i = 0; i < 4; ++i) {
    const int c = li * 4 + i;
    S.row[c] = bfround(S.row[c] * r * w[c]);
  }
}
// after comp_norm: S.row is the latent. latent_out (nullable, bf16 [512]) gets it before the rope / quant.
inline void comp_emit_latent(const CompSlm &S, int li, uint16_t *latent_out) {
  if (!latent_out) return;
  for (int i = 0; i < 4; ++i) latent_out[li * 4 + i] = f2bf(S.row[li * 4 + i]);
}
inline void comp_rope(CompSlm &S, int li, const float *inv, int64_t group_pos, bool f64 = false) {
  if (li != 0) return;
  if (f64) rope_tail<false, true>(S.row + kD - kRope, inv, group_pos);
  else rope_tail<false>(S.row + kD - kRope, inv, group_pos);
  for (int i = kD - kRope; i < kD; ++i) S.row[i] = bfround(S.row[i]);  // the reference rotates a bf16 tensor in place
}
inline void comp_quant(CompSlm &S, int li, bool fq) {
  if (fq && li < kD / 16) fq_fp4_block(S.row + li * 16, 16, 16, true);
}
inline void comp_store(const CompSlm &S, int li, uint16_t *row) {
  for (int i = 0; i < 4; ++i) row[li * 4 + i] = f2bf(S.row[li * 4 + i]);
}

// ---- indexer key: one work-group per group: k = rmsnorm(wk . latent), rope on the last 64 of 128 at group_pos, fp4 fake-quant (E8M0, block 32)
struct alignas(16) IdxKeySlm {  // c738: the decode key kernel reads lat through float4 (16 B) loads
  float lat[kD];
  float t[kIdxDim];
  float part[kIdxDim];
};
inline void idxk_load(IdxKeySlm &S, int li, const uint16_t *latent) {
  for (int i = 0; i < 4; ++i) S.lat[li * 4 + i] = bf16f(latent[li * 4 + i]);
}
inline void idxk_proj(IdxKeySlm &S, int li, const uint16_t *wk /*[128][512] bf16*/) {
  float a = 0.f;
  const uint16_t *w = wk + static_cast<int64_t>(li) * kD;
  for (int d = 0; d < kD; ++d) a += bf16f(w[d]) * S.lat[d];
  a = bfround(a);
  S.t[li] = a;
  S.part[li] = a * a;
}
inline void idxk_norm(IdxKeySlm &S, int li, const float *w, float eps) {
  const float r = frsqrt(sum_partials(S.part, kIdxDim) / static_cast<float>(kIdxDim) + eps);
  S.t[li] = bfround(S.t[li] * r * w[li]);
}
inline void idxk_rope(IdxKeySlm &S, int li, const float *inv, int64_t group_pos, bool f64 = false) {
  if (li != 0) return;
  if (f64) rope_tail<false, true>(S.t + kIdxDim - kRope, inv, group_pos);
  else rope_tail<false>(S.t + kIdxDim - kRope, inv, group_pos);
  for (int i = kIdxDim - kRope; i < kIdxDim; ++i) S.t[i] = bfround(S.t[i]);
}
inline void idxk_quant(IdxKeySlm &S, int li, bool fq) {
  if (fq && li < kIdxDim / 32) fq_fp4_block(S.t + li * 32, 32, 32, false);
}

// ---- indexer q prep: one work-group per (token, head), 128 items = the head's 128 channels
struct IdxQSlm {
  float t[kIdxDim];
};
inline void idxq_load(IdxQSlm &S, int li, const uint16_t *q) { S.t[li] = bf16f(q[li]); }
inline void idxq_rope(IdxQSlm &S, int li, const float *inv, int64_t pos, bool f64 = false) {
  if (li != 0) return;
  if (f64) rope_tail<false, true>(S.t + kIdxDim - kRope, inv, pos);
  else rope_tail<false>(S.t + kIdxDim - kRope, inv, pos);
  for (int i = kIdxDim - kRope; i < kIdxDim; ++i) S.t[i] = bfround(S.t[i]);
}
inline void idxq_quant(IdxQSlm &S, int li, bool fq) {
  if (fq && li < kIdxDim / 32) fq_fp4_block(S.t + li * 32, 32, 32, false);
}

// ---- indexer score: work-group (128 items) = (token, 128 keys); item = one key, 32 heads in registers.
// score = sum_h relu(q_h . k) * w_h ; keys at or past `visible` score -inf. q: bf16 [32][128], w: fp32 [32] (already scaled).
struct IdxScoreSlm {
  uint16_t q[kIdxHeads * kIdxDim];
  float w[kIdxHeads];
};
// w: weights_proj(x) as bf16 [32]; the reference multiplies the bf16 tensor by a python float, result bf16
inline void idxs_load(IdxScoreSlm &S, int li, const uint16_t *q, const uint16_t *w, float wscale) {
  for (int i = li; i < kIdxHeads * kIdxDim; i += kWG) S.q[i] = q[i];
  if (li < kIdxHeads) S.w[li] = bfround(bf16f(w[li]) * wscale);
}
inline float idxs_score(const IdxScoreSlm &S, const uint16_t *key /*[128] bf16*/) {
  float acc[kIdxHeads];
  for (int h = 0; h < kIdxHeads; ++h) acc[h] = 0.f;
  for (int d = 0; d < kIdxDim; ++d) {
    const float kd = bf16f(key[d]);
    for (int h = 0; h < kIdxHeads; ++h) acc[h] += bf16f(S.q[h * kIdxDim + d]) * kd;
  }
  float s = 0.f;
  for (int h = 0; h < kIdxHeads; ++h) s += (acc[h] > 0.f ? acc[h] : 0.f) * S.w[h];
  return s;
}

// c715: the same score over an nvfp4 index row (64 code bytes + 4 e8m0 scales): decoded to bf16 first, so the sum is bit-identical to idxs_score on the bf16 row
inline float idxs_score_fp4(const IdxScoreSlm &S, const uint8_t *codes, const uint8_t *scales) {
  uint16_t key[kIdxDim];
  for (int d = 0; d < kIdxDim; ++d) key[d] = f2bf(fp4_dec_elem(codes, scales, d, 32, false));
  return idxs_score(S, key);
}

// monotone float -> uint32 key (larger float, larger key; -inf smallest of the non-NaN keys), for the radix select
inline uint32_t score_key(float f) {
  const uint32_t u = __builtin_bit_cast(uint32_t, f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
inline float key_score(uint32_t k) {
  const uint32_t u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
  return __builtin_bit_cast(float, u);
}

}  // namespace xenithium::ds41::attn

#include "attn_fp_end.hpp"
