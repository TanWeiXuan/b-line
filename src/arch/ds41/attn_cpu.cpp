// Xenithium · ds41 attention: the CPU path. Runs the SAME phase functions as the SYCL kernels (attn_core.hpp, attn_comp.hpp), with
// the work-group emulated by looping every phase over all items before the next phase (= the barrier). Host only; never opens a
// device. Our port on Xenithium (Niluthon, Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT), see NOTICE.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <memory>
#include <numeric>

#include "attn_args.hpp"
#include "attn_comp.hpp"

namespace xenithium::ds41::attn {

std::vector<float> inv_freq_f32(int rope_dim, double base, int64_t original_len, double factor, double beta_fast, double beta_slow) {
  const int n = rope_dim / 2;
  std::vector<float> f(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) f[i] = 1.0f / std::pow(static_cast<float>(base), static_cast<float>(2 * i) / static_cast<float>(rope_dim));
  if (original_len > 0) {
    auto corrected = [&](double rot) { return rope_dim * std::log(static_cast<double>(original_len) / (rot * 2 * M_PI)) / (2 * std::log(base)); };
    const double low = std::max(std::floor(corrected(beta_fast)), 0.0);
    const double high = std::min(std::ceil(corrected(beta_slow)), static_cast<double>(rope_dim - 1));
    for (int i = 0; i < n; ++i) {
      float ramp = (static_cast<float>(i) - static_cast<float>(low)) / static_cast<float>(std::max(high - low, 1e-3));
      ramp = std::min(std::max(ramp, 0.f), 1.f);
      const float smooth = 1.f - ramp;
      f[i] = f[i] / static_cast<float>(factor) * (1.f - smooth) + f[i] * smooth;
    }
  }
  return f;
}

void q_rope_cpu(const QRopeArgs &a) {
  for (int t = 0; t < a.tokens; ++t)
    for (int h = 0; h < a.heads; ++h) {
      uint16_t *row = a.q + (static_cast<int64_t>(t) * a.heads + h) * kD + kD - kRope;
      float tail[kRope];
      for (int i = 0; i < kRope; ++i) tail[i] = bf16f(row[i]);
      if (a.f64) rope_tail<false, true>(tail, a.inv, a.pos[t]);
      else rope_tail<false>(tail, a.inv, a.pos[t]);
      for (int i = 0; i < kRope; ++i) row[i] = f2bf(tail[i]);
    }
}

void kv_prep_cpu(const KvPrepArgs &a) {
  auto S = std::make_unique<PrepSlm>();
  std::vector<float> tmp(kD);
  for (int t = 0; t < a.tokens; ++t) {
    const uint16_t *x = a.x + static_cast<int64_t>(t) * kD;
    for (int li = 0; li < kPrepWG; ++li) {
      prep_load_bf16(li, x, tmp.data());
      rmsnorm_a(*S, li, tmp.data(), kD);
    }
    for (int li = 0; li < kPrepWG; ++li) rmsnorm_b(*S, li, a.norm_w, kD, a.eps);
    {  // rope on the tail (item 0), the reference rotates a bf16 tensor
      if (a.f64) rope_tail<false, true>(S->row + kD - kRope, a.inv, a.pos[t]);
      else rope_tail<false>(S->row + kD - kRope, a.inv, a.pos[t]);
      for (int i = kD - kRope; i < kD; ++i) S->row[i] = bfround(S->row[i]);
    }
    if (a.fq_fp8)
      for (int li = 0; li < kD / 32; ++li) fq_fp8_block(S->row + li * 32, 32, 32);
    if (a.ring) {
      uint16_t *dst = a.ring + static_cast<int64_t>(t) * a.ring_tok_stride + static_cast<int64_t>(a.pos[t] % kWindow) * kD;
      for (int i = 0; i < kD; ++i) dst[i] = f2bf(S->row[i]);
    }
    if (a.lin) {
      uint16_t *dst = a.lin + (a.lin_by_token ? static_cast<int64_t>(t) : a.pos[t] - a.lin0) * kD;  // c774: lin_by_token
      for (int i = 0; i < kD; ++i) dst[i] = f2bf(S->row[i]);
    }
  }
}

void compress_cpu(const CompressArgs &a) {
  const int ng = comp_groups(a);
  const int64_t j0 = comp_first_group(a);
  auto S = std::make_unique<CompSlm>();
  for (int g = 0; g < ng; ++g) {
    const int64_t j = j0 + g, gstart = j * a.ratio;
    const float *kvp[2], *scp[2];
    for (int m = 0; m < a.ratio; ++m) {
      const int64_t p = gstart + m;
      if (p >= a.pos0) {
        kvp[m] = a.kv + (p - a.pos0) * kD;
        scp[m] = a.score ? a.score + (p - a.pos0) * kD : nullptr;
      } else {
        kvp[m] = a.st_kv + (p % a.ratio) * kD;
        scp[m] = a.st_score + (p % a.ratio) * kD;
      }
    }
    for (int li = 0; li < kPrepWG; ++li) comp_pool(*S, li, a.ratio, kvp, scp);
    for (int li = 0; li < kPrepWG; ++li) comp_norm(*S, li, a.norm_w, a.eps);
    for (int li = 0; li < kPrepWG; ++li) comp_emit_latent(*S, li, a.latent ? a.latent + static_cast<int64_t>(g) * kD : nullptr);
    for (int li = 0; li < kPrepWG; ++li) comp_rope(*S, li, a.inv, gstart, a.f64);
    for (int li = 0; li < kPrepWG; ++li) comp_quant(*S, li, a.fq_fp4);
    for (int li = 0; li < kPrepWG; ++li) comp_store(*S, li, a.pool + j * kD);
  }
}

void comp_state_save_cpu(const CompressArgs &a) {
  if (a.ratio < 2) return;
  const int64_t end = a.pos0 + a.n, tail = end / a.ratio * a.ratio;
  for (int64_t p = std::max<int64_t>(tail, a.pos0); p < end; ++p) {
    const int slot = static_cast<int>(p % a.ratio);
    std::copy(a.kv + (p - a.pos0) * kD, a.kv + (p - a.pos0 + 1) * kD, a.st_kv + static_cast<int64_t>(slot) * kD);
    std::copy(a.score + (p - a.pos0) * kD, a.score + (p - a.pos0 + 1) * kD, a.st_score + static_cast<int64_t>(slot) * kD);
  }
}

void idx_key_cpu(const IdxKeyArgs &a) {
  auto S = std::make_unique<IdxKeySlm>();
  for (int g = 0; g < a.groups; ++g) {
    const int64_t j = a.j0 + g;
    for (int li = 0; li < kWG; ++li) idxk_load(*S, li, a.latent + static_cast<int64_t>(g) * kD);
    for (int li = 0; li < kIdxDim; ++li) idxk_proj(*S, li, a.wk);
    for (int li = 0; li < kIdxDim; ++li) idxk_norm(*S, li, a.knorm, a.eps);
    for (int li = 0; li < kIdxDim; ++li) idxk_rope(*S, li, a.inv, j * a.ratio, a.f64);
    for (int li = 0; li < kIdxDim; ++li) idxk_quant(*S, li, a.fq_fp4);
    for (int i = 0; i < kIdxDim; ++i) a.index_k[j * kIdxDim + i] = f2bf(S->t[i]);
  }
}

void idx_q_cpu(const IdxQArgs &a) {
  IdxQSlm S;
  for (int t = 0; t < a.tokens; ++t)
    for (int h = 0; h < kIdxHeads; ++h) {
      uint16_t *q = a.q + (static_cast<int64_t>(t) * kIdxHeads + h) * kIdxDim;
      for (int li = 0; li < kIdxDim; ++li) idxq_load(S, li, q);
      for (int li = 0; li < kIdxDim; ++li) idxq_rope(S, li, a.inv, a.pos[t], a.f64);
      for (int li = 0; li < kIdxDim; ++li) idxq_quant(S, li, a.fq_fp4);
      for (int i = 0; i < kIdxDim; ++i) q[i] = f2bf(S.t[i]);
    }
}

void idx_score_cpu(const IdxScoreArgs &a) {
  auto S = std::make_unique<IdxScoreSlm>();
  for (int t = 0; t < a.tokens; ++t) {
    for (int li = 0; li < kWG; ++li) idxs_load(*S, li, a.q + static_cast<int64_t>(t) * kIdxHeads * kIdxDim, a.w + static_cast<int64_t>(t) * kIdxHeads, a.wscale);
    const uint16_t *keys = a.keys ? a.keys + static_cast<int64_t>(t) * a.keys_tok_stride : nullptr;
    auto score_row = [&](int row) { return keys ? idxs_score(*S, keys + static_cast<int64_t>(row) * kIdxDim) : idxs_score_fp4(*S, a.keysq + static_cast<int64_t>(row) * kIdxQBytes, a.keyss + static_cast<int64_t>(row) * kIdxSBytes); };
    float *sc = a.score + static_cast<int64_t>(t) * a.stride;
    const int vis = a.visible[t];
    if (!a.cblk) {
      for (int r = 0; r < a.width; ++r) sc[r] = r < vis ? score_row(r) : kNegInf;
    } else {
      const int nb = a.ncblk[t];
      const int32_t *cb = a.cblk + static_cast<int64_t>(t) * a.cblk_w;
      for (int i = 0; i < nb * kCandBlock; ++i) {
        const int row = cb[i / kCandBlock] * kCandBlock + i % kCandBlock;
        sc[i] = row < vis ? score_row(row) : kNegInf;
      }
    }
  }
}

namespace {
// exact top-k of keys[0..n): (key desc, index asc), returned ascending by index
std::vector<int> topk_ids(const std::vector<uint32_t> &key, const std::vector<uint8_t> *valid, int k) {
  std::vector<int> idx;
  idx.reserve(key.size());
  for (int i = 0; i < static_cast<int>(key.size()); ++i)
    if (!valid || (*valid)[i]) idx.push_back(i);
  auto better = [&](int x, int y) { return key[x] != key[y] ? key[x] > key[y] : x < y; };
  if (static_cast<int>(idx.size()) > k) {
    std::nth_element(idx.begin(), idx.begin() + k, idx.end(), better);
    idx.resize(static_cast<size_t>(k));
  }
  std::sort(idx.begin(), idx.end());
  return idx;
}
}  // namespace

void idx_block_select_cpu(const BlockSelectArgs &a) {
  const uint32_t ninf = score_key(kNegInf);
  for (int t = 0; t < a.tokens; ++t) {
    const float *sc = a.score + static_cast<int64_t>(t) * a.stride;
    const int nb = (a.width + kCandBlock - 1) / kCandBlock, vis = a.visible[t];
    std::vector<uint32_t> key(static_cast<size_t>(nb), ninf);
    for (int r = 0; r < a.width; ++r) key[r / kCandBlock] = std::max(key[r / kCandBlock], score_key(sc[r]));
    if (vis >= 1 && (vis - 1) / kCandBlock < nb) key[(vis - 1) / kCandBlock] = 0xFFFFFFFFu;  // the newest block is pinned in
    std::vector<uint8_t> valid(static_cast<size_t>(nb));
    for (int b = 0; b < nb; ++b) valid[b] = key[b] > ninf;
    const std::vector<int> pick = topk_ids(key, &valid, a.blocks);
    int32_t *out = a.cblk + static_cast<int64_t>(t) * a.blocks;
    for (size_t i = 0; i < pick.size(); ++i) out[i] = pick[i];
    a.ncblk[t] = static_cast<int32_t>(pick.size());
  }
}

void idx_select_cpu(const SelectArgs &a) {
  for (int t = 0; t < a.tokens; ++t) {
    const float *sc = a.score + static_cast<int64_t>(t) * a.stride;
    const int vis = a.visible[t];
    const int n = a.cblk ? a.ncblk[t] * kCandBlock : a.width;
    std::vector<uint32_t> key(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) key[i] = score_key(sc[i]);
    const std::vector<int> pick = topk_ids(key, nullptr, a.topk);
    int32_t *out = a.ids + static_cast<int64_t>(t) * a.topk;
    int nv = 0;
    for (int j = 0; j < a.topk; ++j) out[j] = -1;
    for (size_t j = 0; j < pick.size(); ++j) {
      const int i = pick[j];
      const int pos = a.cblk ? a.cblk[static_cast<int64_t>(t) * a.cblk_w + i / kCandBlock] * kCandBlock + i % kCandBlock : i;
      out[j] = pos < vis ? pos : -1;
      nv += pos < vis;
    }
    a.nvalid[t] = nv;
  }
}

void core_cpu(const CoreArgs &a) {
  auto L = std::make_unique<CoreSlm>();
  std::vector<CoreReg> R(kWG);
  const int64_t per_wg_o = kHG * kD;
  for (int t = 0; t < a.tokens; ++t) {
    const TokDesc d = core_desc(a, t);
    const int T = core_tiles(d);
    for (int hg = 0; hg < a.hgroups; ++hg)
      for (int sp = 0; sp < a.nsplit; ++sp) {
        const int64_t g = (static_cast<int64_t>(t) * a.hgroups + hg) * a.nsplit + sp;
        const uint16_t *q = a.q + (static_cast<int64_t>(t) * a.hgroups + hg) * per_wg_o;
        for (int li = 0; li < kWG; ++li) core_init(*L, R[li], li, q);
        const int t0 = sp * T / a.nsplit, t1 = (sp + 1) * T / a.nsplit;
        for (int lt = t0; lt < t1; ++lt) {
          const int key0 = core_tile_key0(d, lt);
          // the kernel's order (attn_core.cpp): scores of sub-tile 1, then 0 (stays resident), softmax, P V sub 0, reload sub 1, P V sub 1
          for (int li = 0; li < kWG; ++li) core_load(*L, li, d, key0, 1);
          for (int li = 0; li < kWG; ++li) core_scores(*L, li, a.scale, 1);
          for (int li = 0; li < kWG; ++li) core_load(*L, li, d, key0, 0);
          for (int li = 0; li < kWG; ++li) core_scores(*L, li, a.scale, 0);
          for (int li = 0; li < kWG; ++li) core_softmax(*L, li);
          for (int li = 0; li < kWG; ++li) core_pv(*L, R[li], li, a.round_p, 0);
          for (int li = 0; li < kWG; ++li) core_load(*L, li, d, key0, 1);
          for (int li = 0; li < kWG; ++li) core_pv(*L, R[li], li, a.round_p, 1);
        }
        for (int li = 0; li < kWG; ++li) core_store(*L, R[li], li, a.part_o + g * per_wg_o, a.part_m + g * kHG, a.part_l + g * kHG);
      }
    if (a.part_only) continue;  // c715: token split, the merge runs over every card's partials
    MergeOpts mo;
    mo.inverse_rope = a.inv_rope;
    mo.fq_fp8 = a.fq_o;
    // host study switch for the D2 candidates (never read by the device launchers): XEN_DS41_MERGE_ORDER = ref | legacy | pre | post
    if (const char *e = std::getenv("XEN_DS41_MERGE_ORDER")) {
      const std::string m = e;
      mo.round_pre = (m == "ref" || m == "pre");
      mo.round_post = (m == "ref" || m == "post");
    }
    for (int hg = 0; hg < a.hgroups; ++hg) {
      const int64_t g0 = (static_cast<int64_t>(t) * a.hgroups + hg) * a.nsplit;
      for (int li = 0; li < kWG; ++li)
        merge_item(li, a.nsplit, a.part_o + g0 * per_wg_o, a.part_m + g0 * kHG, a.part_l + g0 * kHG, static_cast<int>(per_wg_o), a.sink + hg * kHG, a.inv, d.pos, mo,
                   a.out + (static_cast<int64_t>(t) * a.hgroups + hg) * per_wg_o);
    }
  }
}

}  // namespace xenithium::ds41::attn
