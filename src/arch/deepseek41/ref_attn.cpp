// Host reference ops, part 2: compressor, indexer (two-level top-k), window + sink attention on the shared K = V head, grouped output.
// Formulas from the DeepSeek-V4.1 reference (model.py Compressor / Indexer / Attention, kernel.py sparse_attn; DeepSeek, MIT licence).
// Our port on Xenithium (Niluthon, Apache-2.0).
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "xenithium/arch/deepseek41/ref.hpp"
#include "xenithium/arch/deepseek41/topk.hpp"

namespace xenithium::arch::deepseek41::ref {

namespace {
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
}

Compressor::Compressor(int r, int d) : ratio(r), dim(d), kv_state(static_cast<size_t>(r) * d, 0.f), score_state(static_cast<size_t>(r) * d, kNegInf) {}

bool Compressor::push(int64_t pos, const float *kv, const float *score, float *pooled) {
  const int slot = static_cast<int>(pos % ratio);
  std::copy(kv, kv + dim, kv_state.begin() + static_cast<int64_t>(slot) * dim);
  std::copy(score, score + dim, score_state.begin() + static_cast<int64_t>(slot) * dim);
  if ((pos + 1) % ratio != 0) return false;
  for (int c = 0; c < dim; ++c) {  // softmax over the group, per channel
    double mx = -1e300;
    for (int j = 0; j < ratio; ++j) mx = std::max<double>(mx, score_state[static_cast<int64_t>(j) * dim + c]);
    double sum = 0, acc = 0;
    for (int j = 0; j < ratio; ++j) {
      const double e = std::exp(score_state[static_cast<int64_t>(j) * dim + c] - mx);
      sum += e;
      acc += e * kv_state[static_cast<int64_t>(j) * dim + c];
    }
    pooled[c] = static_cast<float>(acc / sum);
  }
  return true;
}

void indexer_key(const float *latent, int head_dim, const float *wk, const float *k_norm, int idx_dim, int rope_dim, const float *inv_freq, int64_t group_pos, double eps,
                 float *out) {
  std::vector<float> t(static_cast<size_t>(idx_dim));
  linear(wk, idx_dim, head_dim, latent, t.data());
  rmsnorm(t.data(), k_norm, idx_dim, eps, out);
  rope_apply(out + idx_dim - rope_dim, rope_dim, inv_freq, group_pos, false);
}

void indexer_query(const float *qr, int q_lora, const float *wq_b, int heads, int idx_dim, int rope_dim, const float *inv_freq, int64_t qpos, float *q) {
  linear(wq_b, static_cast<int64_t>(heads) * idx_dim, q_lora, qr, q);
  for (int h = 0; h < heads; ++h) rope_apply(q + static_cast<int64_t>(h) * idx_dim + idx_dim - rope_dim, rope_dim, inv_freq, qpos, false);
}

void indexer_weights(const float *x, int d, const float *wproj, int heads, int idx_dim, float *w) {
  linear(wproj, heads, d, x, w);
  const double s = std::pow(static_cast<double>(idx_dim), -0.5) * std::pow(static_cast<double>(heads), -0.5);
  for (int h = 0; h < heads; ++h) w[h] = static_cast<float>(w[h] * s);
}

void indexer_scores(const float *q, const float *keys, int n, int heads, int idx_dim, const float *w, int visible, float *score) {
  for (int t = 0; t < n; ++t) {
    if (t >= visible) {
      score[t] = kNegInf;
      continue;
    }
    double s = 0;
    for (int h = 0; h < heads; ++h) {
      double dot = 0;
      for (int i = 0; i < idx_dim; ++i) dot += static_cast<double>(q[static_cast<int64_t>(h) * idx_dim + i]) * keys[static_cast<int64_t>(t) * idx_dim + i];
      s += std::max(dot, 0.0) * w[h];
    }
    score[t] = static_cast<float>(s);
  }
}

void select_candidate_blocks(const float *score, int width, int compress_len, int topk_blocks, int block_size, uint8_t *mask) {
  const int nb = (width + block_size - 1) / block_size;
  std::vector<float> bs(static_cast<size_t>(nb), kNegInf);
  for (int t = 0; t < width; ++t) bs[t / block_size] = std::max(bs[t / block_size], score[t]);
  // the block with the newest visible position is pinned in (python floor division: (len - 1) // size)
  const int last = compress_len >= 1 ? (compress_len - 1) / block_size : -1;
  if (last >= 0 && last < nb) bs[last] = std::numeric_limits<float>::infinity();
  // scores.topk(min(topk_blocks, nb)): torch CPU tie order; leftover picks that came back -inf are dropped
  const int kb = std::min(topk_blocks, nb);
  std::vector<int> order(static_cast<size_t>(std::max(kb, 1)));
  topk_torch_cpu(bs.data(), nb, kb, true, order.data());
  std::vector<uint8_t> keep(static_cast<size_t>(nb), 0);
  for (int j = 0; j < kb; ++j)
    if (bs[order[j]] > kNegInf) keep[order[j]] = 1;
  for (int t = 0; t < width; ++t) mask[t] = keep[t / block_size];
}

void indexer_topk(const float *score, int width, int compress_len, const uint8_t *cand, int topk, int offset, int *out) {
  std::vector<float> s(score, score + width);
  if (cand)
    for (int t = 0; t < width; ++t)
      if (!cand[t]) s[t] = kNegInf;
  const int kw = std::min(topk, width);
  // index_score.topk(topk, sorted=False).indices.sort(): the chosen SET follows torch CPU tie order, then ids ascend
  std::vector<int> pick(static_cast<size_t>(std::max(kw, 1)));
  topk_torch_cpu(s.data(), width, kw, false, pick.data());
  pick.resize(static_cast<size_t>(kw));
  std::sort(pick.begin(), pick.end());
  for (int j = 0; j < kw; ++j) out[j] = pick[j] < compress_len ? pick[j] + offset : -1;
}

void window_topk_prefill(int window, int seqlen, int *out) {
  const int w = std::min(seqlen, window);
  for (int i = 0; i < seqlen; ++i)
    for (int j = 0; j < w; ++j) {
      const int idx = std::max(i - window + 1, 0) + j;
      out[static_cast<int64_t>(i) * w + j] = idx > i ? -1 : idx;
    }
}

void window_topk_decode(int window, int64_t start_pos, int *out) {
  const int oldest = static_cast<int>(start_pos % window) + 1;
  int n = 0;
  for (int i = oldest; i < window; ++i) out[n++] = i;
  for (int i = 0; i < oldest; ++i) out[n++] = i;
  for (int i = 0; i < window; ++i)
    if (out[i] > start_pos) out[i] = -1;
}

void sparse_attn(const float *q, const float *kv, const float *sink, const int *idxs, int m, int h, int d, float scale, float *out) {
  std::vector<double> s(static_cast<size_t>(m));
  for (int hh = 0; hh < h; ++hh) {
    const float *qh = q + static_cast<int64_t>(hh) * d;
    double mx = -1e300;
    bool any = false;
    for (int j = 0; j < m; ++j) {
      if (idxs[j] < 0) {
        s[j] = -1e300;
        continue;
      }
      const float *k = kv + static_cast<int64_t>(idxs[j]) * d;
      double dot = 0;
      for (int i = 0; i < d; ++i) dot += static_cast<double>(qh[i]) * k[i];
      s[j] = dot * scale;
      mx = std::max(mx, s[j]);
      any = true;
    }
    float *o = out + static_cast<int64_t>(hh) * d;
    if (!any) {  // the training kernel's convention: an empty row gives zeros
      std::fill(o, o + d, 0.f);
      continue;
    }
    double sum = 0;
    std::vector<double> acc(static_cast<size_t>(d), 0.0);
    for (int j = 0; j < m; ++j) {
      if (idxs[j] < 0) continue;
      const double e = std::exp(s[j] - mx);
      sum += e;
      const float *k = kv + static_cast<int64_t>(idxs[j]) * d;
      for (int i = 0; i < d; ++i) acc[i] += e * k[i];  // K = V
    }
    sum += std::exp(static_cast<double>(sink[hh]) - mx);  // the sink only joins the denominator
    for (int i = 0; i < d; ++i) o[i] = static_cast<float>(acc[i] / sum);
  }
}

void wo_grouped(const float *o, int h, int d, int groups, int o_lora, const float *wo_a, const float *wo_b, int D, float *out) {
  const int64_t in = static_cast<int64_t>(h) * d / groups;
  std::vector<float> r(static_cast<size_t>(groups) * o_lora);
  for (int g = 0; g < groups; ++g) linear(wo_a + static_cast<int64_t>(g) * o_lora * in, o_lora, in, o + g * in, r.data() + static_cast<int64_t>(g) * o_lora);
  linear(wo_b, D, static_cast<int64_t>(groups) * o_lora, r.data(), out);
}

void attention_prefill(const AttnShape &s, const AttnWeights &w, const float *x, int n, AttnShared &sh, float *out) {
  const int D = s.D, H = s.heads, hd = s.head_dim, rd = s.rope_dim;
  const std::vector<float> inv = rope_inv_freqs(rd, s.rope_base, s.ratio ? s.yarn_original : 0, s.yarn_factor, s.yarn_fast, s.yarn_slow);
  const float scale = static_cast<float>(std::pow(static_cast<double>(hd), -0.5));

  std::vector<float> qr(static_cast<size_t>(n) * s.q_lora), q(static_cast<size_t>(n) * H * hd), kv(static_cast<size_t>(n) * hd), tmp(static_cast<size_t>(std::max(s.q_lora, hd)));
  for (int i = 0; i < n; ++i) {
    linear(w.wq_a.data(), s.q_lora, D, x + static_cast<int64_t>(i) * D, tmp.data());
    rmsnorm(tmp.data(), w.q_norm.data(), s.q_lora, s.eps, qr.data() + static_cast<int64_t>(i) * s.q_lora);
    float *qi = q.data() + static_cast<int64_t>(i) * H * hd;
    linear(w.wq_b.data(), static_cast<int64_t>(H) * hd, s.q_lora, qr.data() + static_cast<int64_t>(i) * s.q_lora, qi);
    for (int h = 0; h < H; ++h) rope_apply(qi + static_cast<int64_t>(h) * hd + hd - rd, rd, inv.data(), i, false);
    linear(w.wkv.data(), hd, D, x + static_cast<int64_t>(i) * D, tmp.data());
    float *ki = kv.data() + static_cast<int64_t>(i) * hd;
    rmsnorm(tmp.data(), w.kv_norm.data(), hd, s.eps, ki);
    rope_apply(ki + hd - rd, rd, inv.data(), i, false);
  }

  const int ww = std::min(n, s.window);
  std::vector<int> win(static_cast<size_t>(n) * ww);
  window_topk_prefill(s.window, n, win.data());

  std::vector<float> all_kv = kv;  // window rows, then the compressed rows
  std::vector<int> comp_idx;
  int comp_w = 0;
  if (s.ratio > 0) {
    const int ratio = s.ratio, g = n / ratio;
    std::vector<float> latent;  // pre-rope rows [g][hd]
    if (s.kv_source) {
      std::vector<float> row(static_cast<size_t>(hd)), pooled(static_cast<size_t>(hd));
      if (ratio == 1) {
        for (int i = 0; i < n; ++i) {
          linear(w.comp_wkv.data(), hd, D, x + static_cast<int64_t>(i) * D, row.data());
          latent.resize(latent.size() + hd);
          rmsnorm(row.data(), w.comp_norm.data(), hd, s.eps, latent.data() + latent.size() - hd);
        }
      } else {
        Compressor comp(ratio, hd);
        std::vector<float> score(static_cast<size_t>(hd));
        for (int i = 0; i < n; ++i) {
          linear(w.comp_wkv.data(), hd, D, x + static_cast<int64_t>(i) * D, row.data());
          linear(w.comp_wgate.data(), hd, D, x + static_cast<int64_t>(i) * D, score.data());
          if (comp.push(i, row.data(), score.data(), pooled.data())) {
            latent.resize(latent.size() + hd);
            rmsnorm(pooled.data(), w.comp_norm.data(), hd, s.eps, latent.data() + latent.size() - hd);
          }
        }
      }
    }
    // indexer / top-k (before the latent is rotated: the indexer keys come from the pre-rope latent)
    if (s.index_source) {
      if (s.index_keys && !latent.empty()) {
        sh.index_k.assign(static_cast<size_t>(g) * s.idx_dim, 0.f);
        for (int j = 0; j < g; ++j)
          indexer_key(latent.data() + static_cast<int64_t>(j) * hd, hd, w.idx_wk.data(), w.idx_knorm.data(), s.idx_dim, rd, inv.data(), static_cast<int64_t>(j) * ratio, s.eps,
                      sh.index_k.data() + static_cast<int64_t>(j) * s.idx_dim);
      }
      sh.topk_w = std::min(s.idx_topk, g);
      sh.topk.assign(static_cast<size_t>(n) * sh.topk_w, -1);
      if (g > 0) {
        if (s.cand_source) {
          sh.cand_w = g;
          sh.cand.assign(static_cast<size_t>(n) * g, 0);
        }
        std::vector<float> qq(static_cast<size_t>(s.idx_heads) * s.idx_dim), ww_(static_cast<size_t>(s.idx_heads)), score(static_cast<size_t>(g));
        for (int i = 0; i < n; ++i) {
          indexer_query(qr.data() + static_cast<int64_t>(i) * s.q_lora, s.q_lora, w.idx_wq_b.data(), s.idx_heads, s.idx_dim, rd, inv.data(), i, qq.data());
          indexer_weights(x + static_cast<int64_t>(i) * D, D, w.idx_wproj.data(), s.idx_heads, s.idx_dim, ww_.data());
          const int clen = (i + 1) / ratio;
          indexer_scores(qq.data(), sh.index_k.data(), g, s.idx_heads, s.idx_dim, ww_.data(), clen, score.data());
          const uint8_t *cand = nullptr;
          if (s.cand_source) {
            select_candidate_blocks(score.data(), g, clen, s.cand_blocks, s.cand_block, sh.cand.data() + static_cast<int64_t>(i) * g);
          } else if (s.uses_cand) {
            cand = sh.cand.data() + static_cast<int64_t>(i) * sh.cand_w;
          }
          indexer_topk(score.data(), g, clen, cand, s.idx_topk, n, sh.topk.data() + static_cast<int64_t>(i) * sh.topk_w);
        }
      }
    }
    if (s.kv_source) {
      sh.compress_kv = latent;
      for (int j = 0; j < g; ++j) rope_apply(sh.compress_kv.data() + static_cast<int64_t>(j) * hd + hd - rd, rd, inv.data(), static_cast<int64_t>(j) * ratio, false);
    }
    comp_w = sh.topk_w;
    all_kv.insert(all_kv.end(), sh.compress_kv.begin(), sh.compress_kv.begin() + static_cast<int64_t>(g) * hd);
  }

  std::vector<float> o(static_cast<size_t>(H) * hd);
  std::vector<int> idxs(static_cast<size_t>(ww + comp_w));
  for (int i = 0; i < n; ++i) {
    std::copy(win.begin() + static_cast<int64_t>(i) * ww, win.begin() + static_cast<int64_t>(i + 1) * ww, idxs.begin());
    if (comp_w) std::copy(sh.topk.begin() + static_cast<int64_t>(i) * comp_w, sh.topk.begin() + static_cast<int64_t>(i + 1) * comp_w, idxs.begin() + ww);
    sparse_attn(q.data() + static_cast<int64_t>(i) * H * hd, all_kv.data(), w.sink.data(), idxs.data(), ww + comp_w, H, hd, scale, o.data());
    for (int h = 0; h < H; ++h) rope_apply(o.data() + static_cast<int64_t>(h) * hd + hd - rd, rd, inv.data(), i, true);
    wo_grouped(o.data(), H, hd, s.o_groups, s.o_lora, w.wo_a.data(), w.wo_b.data(), D, out + static_cast<int64_t>(i) * D);
  }
}

}  // namespace xenithium::arch::deepseek41::ref
