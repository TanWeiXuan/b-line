#pragma once
// =============================================================================
// engram_host.hpp — host (CPU) forward path for the Engram layers (1, 14) of the
// DeepSeek-4.1 (xenithium) stack. Sub-3 of job 45-ds41-host-layers, landed in the tree by c360
// (ds41-ready) from ~/dsh-jobs/45-ds41-host-layers/subtasks/sub-3/forward.hpp (unchanged below the
// namespace line; 16/16 against the sub-2 golden: 2 layers x fq1/fq0 x embed/wkv/out). It is the ORACLE of
// the device flow in engram_flow.hpp; the device never includes it.
// Our port on Niluthon's Xenithium (Apache-2.0); the formulas follow the DeepSeek-V4.1 reference (MIT).
//
// Mirrors, line for line:
//   * vendor/deepseek_ref/model.py `ParallelEngramEmbedding.forward` (:312-325)
//       fp8_e4m3 row gather, dequant with per-32-block e8m0 scale, -> bf16.
//     (The golden run uses the row-gather equivalent `LazyEngramEmbedding`
//      in tools/ds41_golden/ds41_full40.py; same math, no out-of-range mask.)
//   * vendor/deepseek_ref/model.py `Engram.forward` (:350-365)
//       kv = wkv(embed(hash_ids).flatten(-2)); key/value split;
//       rstd = rsqrt(mean(h^2)+eps) * rsqrt(mean(key^2)+eps) per (token, hc);
//       dot = sum(h * (q_w*k_w) * key) * rstd / sqrt(dim);
//       gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot));
//       out = bf16(h + gate * value).
//   * the gate arithmetic matches the existing device-side reference
//     `xenithium::arch::deepseek41::ref::engram_gate` in
//     src/arch/deepseek41/ref_engram.cpp (double accumulators).
//
// Geometry (config text_config, gsq1017-huihui): dim=5120, hc_mult=4,
// engram_n_heads=8, engram_max_ngram_size=4 -> n_hash_cols=24,
// engram_head_dim=256, fp8 block=32, eps=rms_norm_eps=1e-20, clamp=1e-6.
// CPU only; no SYCL, no GPU.
// =============================================================================
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace xenithium::arch::deepseek41::host {

// ----------------------------- narrow-float helpers -------------------------
inline float bf16_to_f32(uint16_t h) {
  const uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// round-to-nearest-even float32 -> bfloat16, matching torch `.to(torch.bfloat16)`
inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if (((u >> 23) & 0xffu) == 0xffu) return static_cast<uint16_t>(u >> 16);  // Inf/NaN
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

// fp8_e4m3fn -> double, exact (256-entry table built once).
inline const double* e4m3_table() {
  static const double* tbl = [] {
    static double t[256];
    for (int i = 0; i < 256; ++i) {
      const int s = (i >> 7) & 1, e = (i >> 3) & 0xf, m = i & 7;
      double d;
      if (e == 0) d = static_cast<double>(m) * std::ldexp(1.0, -9);  // subnormal m*2^-9
      else if (e == 15 && m == 7) d = std::nan("");                  // e4m3fn NaN
      else d = (1.0 + static_cast<double>(m) / 8.0) * std::ldexp(1.0, e - 7);
      t[i] = s ? -d : d;
    }
    return t;
  }();
  return tbl;
}

// e8m0 (uint8 exponent, bias 127) -> double power of two; 255 = NaN.
inline double e8m0_to_f64(uint8_t s) {
  return s == 255 ? std::nan("") : std::ldexp(1.0, static_cast<int>(s) - 127);
}

// ------------------------------- geometry -----------------------------------
struct EngramShape {
  int dim = 5120;
  int hc_mult = 4;
  int n_heads = 8;
  int max_ngram_size = 4;
  int head_dim = 256;
  int block_size = 32;
  double eps = 1e-20;       // text_config.rms_norm_eps
  double clamp_value = 1e-6;
  int n_hash_cols() const { return (max_ngram_size - 1) * n_heads; }  // 24
  int wkv_in() const { return n_hash_cols() * head_dim; }             // 6144
  int wkv_out() const { return dim * (hc_mult + 1); }                 // 25600
};

// The subset of the fp8 hash table needed by a batch: rows pre-gathered from
// `engram-tables/engram-L{lid}.safetensors` (embed.weight e4m3 [N,head_dim],
// embed.scale e8m0 [N,head_dim/32]), sorted by hash id.
struct EngramTable {
  const uint8_t* w = nullptr;    // [n_rows][head_dim]         fp8_e4m3fn
  const uint8_t* s = nullptr;    // [n_rows][head_dim/32]      e8m0
  const int64_t* ids = nullptr;  // [n_rows] ascending
  int n_rows = 0;

  int row_of(int64_t id) const {
    int lo = 0, hi = n_rows - 1;
    while (lo <= hi) {
      const int mid = lo + (hi - lo) / 2;
      if (ids[mid] == id) return mid;
      if (ids[mid] < id) lo = mid + 1;
      else hi = mid - 1;
    }
    return -1;
  }
};

struct EngramWeights {
  const uint16_t* wkv = nullptr;   // [wkv_out][wkv_in] bf16 row-major (GGUF enram_kv -> bf16)
  const float* q_weight = nullptr; // [hc_mult][dim] f32
  const float* k_weight = nullptr; // [hc_mult][dim] f32
  EngramTable table;
};

// One row gather + dequant -> bf16 (model.py ParallelEngramEmbedding.forward).
// e4m3 x e8m0 values are exactly representable in float32, so the bf16 result
// is bit-exact with the torch reference for every entry.
inline void engram_embed_row(const EngramShape& sh, const EngramTable& tab,
                             int64_t hash_id, uint16_t* out /*head_dim*/) {
  const int r = tab.row_of(hash_id);
  if (r < 0) {  // out-of-range / missing row -> zeros (masked_fill semantics)
    std::memset(out, 0, static_cast<size_t>(sh.head_dim) * sizeof(uint16_t));
    return;
  }
  const double* e = e4m3_table();
  const int srow = sh.head_dim / sh.block_size;
  for (int b = 0; b < srow; ++b) {
    const double sc = e8m0_to_f64(tab.s[static_cast<size_t>(r) * srow + b]);
    const size_t base = static_cast<size_t>(r) * sh.head_dim + static_cast<size_t>(b) * sh.block_size;
    for (int i = 0; i < sh.block_size; ++i)
      out[static_cast<size_t>(b) * sh.block_size + i] = f32_to_bf16(static_cast<float>(e[tab.w[base + i]] * sc));
  }
}

// One token: x [hc*dim] bf16, hash_ids [n_hash_cols] -> out [hc*dim] bf16.
// Optional embed_out [wkv_in] bf16 / kv_out [wkv_out] bf16 for intermediate checks.
inline void engram_forward_token(const EngramWeights& W, const EngramShape& sh,
                                 const uint16_t* x, const int64_t* hash_ids, uint16_t* out,
                                 uint16_t* embed_out = nullptr, uint16_t* kv_out = nullptr) {
  const int d = sh.dim, hc = sh.hc_mult, nin = sh.wkv_in(), nout = sh.wkv_out();

  // 1. embedding gather + fp8 dequant -> bf16
  std::vector<uint16_t> emb(static_cast<size_t>(nin));
  for (int c = 0; c < sh.n_hash_cols(); ++c)
    engram_embed_row(sh, W.table, hash_ids[c], emb.data() + static_cast<size_t>(c) * sh.head_dim);

  // 2. wkv Linear: kv[o] = sum_i emb[i] * wkv[o][i], fp32 accumulate
  //    (torch bf16 Linear accumulates in fp32), output rounded to bf16.
  std::vector<uint16_t> kv(static_cast<size_t>(nout));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int o = 0; o < nout; ++o) {
    const uint16_t* wr = W.wkv + static_cast<size_t>(o) * nin;
    float acc = 0.f;
    for (int i = 0; i < nin; ++i) acc += bf16_to_f32(emb[i]) * bf16_to_f32(wr[i]);
    kv[o] = f32_to_bf16(acc);
  }

  // 3. gate per (token, hc copy) over dim — same math as ref_engram.cpp
  //    `engram_gate`, double accumulators.
  const uint16_t* vrow = kv.data() + static_cast<size_t>(hc) * d;  // shared value [dim]
  for (int c = 0; c < hc; ++c) {
    const uint16_t* xr = x + static_cast<size_t>(c) * d;
    const uint16_t* kr = kv.data() + static_cast<size_t>(c) * d;
    double hh = 0.0, kk = 0.0, dot = 0.0;
    for (int i = 0; i < d; ++i) {
      const double hv = bf16_to_f32(xr[i]);
      const double kvv = bf16_to_f32(kr[i]);
      hh += hv * hv;
      kk += kvv * kvv;
      dot += hv * (static_cast<double>(W.q_weight[static_cast<size_t>(c) * d + i]) *
                   static_cast<double>(W.k_weight[static_cast<size_t>(c) * d + i])) * kvv;
    }
    const double rstd = (1.0 / std::sqrt(hh / d + sh.eps)) * (1.0 / std::sqrt(kk / d + sh.eps));
    dot = dot * rstd / std::sqrt(static_cast<double>(d));
    const double sq = std::sqrt(std::max(std::fabs(dot), sh.clamp_value));
    const double gate = 1.0 / (1.0 + std::exp(-std::copysign(sq, dot)));
    uint16_t* orow = out + static_cast<size_t>(c) * d;
    for (int i = 0; i < d; ++i)
      orow[i] = f32_to_bf16(static_cast<float>(bf16_to_f32(xr[i]) + gate * bf16_to_f32(vrow[i])));
  }

  if (embed_out) std::memcpy(embed_out, emb.data(), static_cast<size_t>(nin) * sizeof(uint16_t));
  if (kv_out) std::memcpy(kv_out, kv.data(), static_cast<size_t>(nout) * sizeof(uint16_t));
}

// Sequence wrapper: x [L][hc][dim] bf16, hash_ids [L][n_hash_cols] i64 -> out.
inline void engram_forward_seq(const EngramWeights& W, const EngramShape& sh,
                               const uint16_t* x, const int64_t* hash_ids, int L, uint16_t* out,
                               uint16_t* embed_out = nullptr, uint16_t* kv_out = nullptr) {
  for (int t = 0; t < L; ++t)
    engram_forward_token(W, sh,
                         x + static_cast<size_t>(t) * sh.hc_mult * sh.dim,
                         hash_ids + static_cast<size_t>(t) * sh.n_hash_cols(),
                         out + static_cast<size_t>(t) * sh.hc_mult * sh.dim,
                         embed_out ? embed_out + static_cast<size_t>(t) * sh.wkv_in() : nullptr,
                         kv_out ? kv_out + static_cast<size_t>(t) * sh.wkv_out() : nullptr);
}

}  // namespace xenithium::arch::deepseek41::host
