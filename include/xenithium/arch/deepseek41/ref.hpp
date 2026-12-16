// Xenithium · deepseek41: host reference ops ("the math"), fp32 in and out, double accumulation inside.
// Ported formula by formula from the DeepSeek-V4.1 reference (model.py, kernel.py, engram.py; DeepSeek, MIT licence).
// Deliberately NOT modelled: the reference's fake-quantisation round trips (act_quant, fp4_act_quant on K/V, indexer q/k,
// o): this is the fp32 math the quantised engine is judged against. Row-major everywhere; one token at a time unless
// a function says "prefill". No device code.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace xenithium::arch::deepseek41::ref {

// ---- number formats (SPEC 2: fp8 e4m3fn, e8m0 scales, fp4 e2m1) --------------------------------------------------------
float decode_e4m3fn(uint8_t b);  // NaN for exp 15 / mantissa 7
float decode_e8m0(uint8_t b);    // 2^(b - 127), NaN for 255
float decode_e2m1(uint8_t nib);  // {0, .5, 1, 1.5, 2, 3, 4, 6}, bit 3 = sign
// One fp4 row: packed[k/2] (even index in the LOW nibble: SPEC; nibble order is not yet proved on real bytes), one E8M0 scale per 32.
void dequant_fp4_row(const uint8_t *packed, const uint8_t *scales, int64_t k, float *out);
// One fp8 row of a 32 x 32 block-scaled matrix: row r uses scale row r / 32, column block c / 32.
void dequant_fp8_row(const uint8_t *w, const uint8_t *scale_row, int64_t k, float *out);

// ---- small linear algebra ------------------------------------------------------------------------------------------------
void linear(const float *w, int64_t n, int64_t k, const float *x, float *out);  // out[n] = W[n][k] x
void rmsnorm(const float *x, const float *w, int n, double eps, float *out);    // w * x * rsqrt(mean(x^2) + eps)
float softplus(float x);                                                         // torch: x > 20 -> x
float sigmoid(float x);
float silu(float x);

// ---- hyper-connections (hc_split_sinkhorn_kernel, Block.hc_mixes / hc_pre / hc_post) -------------------------------------
// mixes[(2 + hc) * hc] -> pre[hc], post[hc], comb[hc * hc] (comb[j][k]: j = source stream, k = destination)
void hc_split_sinkhorn(const float *mixes, const float scale[3], const float *base, int hc, int iters, float eps, float *pre, float *post, float *comb);
// x[hc * d] flattened streams, fn[(2+hc)*hc][hc*d]: mixes = (fn x) * rsqrt(mean(x^2) + norm_eps), then the split
void hc_mixes(const float *x, int hc, int d, const float *fn, const float scale[3], const float *base, int iters, double norm_eps, float hc_eps, float *pre, float *post,
              float *comb);
void hc_pre(const float *x, int hc, int d, const float *pre, float *y);  // y[d] = sum_h pre[h] x[h]
// out[h][i] = post[h] y[i] + sum_j comb[j][h] residual[j][i]
void hc_post(const float *y, const float *residual, int hc, int d, const float *post, const float *comb, float *out);

// ---- rope (interleaved pairs on the LAST rope_dim values, YaRN when original_len > 0) --------------------------------
std::vector<float> rope_inv_freqs(int rope_dim, double base, int64_t original_len, double factor, double beta_fast, double beta_slow);
// x points at the rope_dim values (the tail of a head). inverse = conjugate rotation (removes the query rotation again).
void rope_apply(float *x, int rope_dim, const float *inv_freq, int64_t pos, bool inverse);

// ---- compressor (Compressor.forward) ---------------------------------------------------------------------------------------
// ratio > 1: gated pooling of `ratio` tokens. Feed one projected (kv, score) row per token; a pooled row (before the
// norm) comes back when the group completes ((pos + 1) % ratio == 0). State = the group's rows, slot pos % ratio.
struct Compressor {
  int ratio = 2, dim = 0;
  std::vector<float> kv_state, score_state;
  Compressor(int ratio, int dim);
  bool push(int64_t pos, const float *kv, const float *score, float *pooled);
};

// ---- indexer (Indexer.forward) ---------------------------------------------------------------------------------------------
// k = rmsnorm(wk latent), rope on its last rope_dim at position group * ratio.
void indexer_key(const float *latent, int head_dim, const float *wk, const float *k_norm, int idx_dim, int rope_dim, const float *inv_freq, int64_t group_pos, double eps,
                 float *out);
// q = wq_b qr [heads][idx_dim] with rope on each head's last rope_dim at the query position
void indexer_query(const float *qr, int q_lora, const float *wq_b, int heads, int idx_dim, int rope_dim, const float *inv_freq, int64_t qpos, float *q);
// weights[h] = (wproj x)[h] * idx_dim^-0.5 * heads^-0.5
void indexer_weights(const float *x, int d, const float *wproj, int heads, int idx_dim, float *w);
// score[t] = sum_h relu(q_h . key_t) * w[h], t < n; positions t >= visible are -inf
void indexer_scores(const float *q, const float *keys, int n, int heads, int idx_dim, const float *w, int visible, float *score);
// Level one of the two-level top-k: keep the `topk_blocks` best blocks (a block scores its best position; the block holding
// the newest visible position is pinned in). mask[width] = 1 for kept positions.
void select_candidate_blocks(const float *score, int width, int compress_len, int topk_blocks, int block_size, uint8_t *mask);
// Top-k by score (ties: lowest index), re-sorted by position; ids >= compress_len -> -1, the rest + offset.
// `cand` (nullable) masks scores outside the candidate blocks first. Writes kw = min(topk, width) ids.
void indexer_topk(const float *score, int width, int compress_len, const uint8_t *cand, int topk, int offset, int *out);

// ---- sparse attention (sparse_attn_kernel; K = V) ---------------------------------------------------------------------------
// Which window slots a query sees. Prefill: row i of [seqlen][min(seqlen, window)], -1 = nothing. Decode: the ring, oldest first.
void window_topk_prefill(int window, int seqlen, int *out);
void window_topk_decode(int window, int64_t start_pos, int *out);
// q[h][d], kv[n][d] (K = V), sink[h] joins the denominator only; idxs[m] with -1 = empty. A row without any valid index -> zeros.
void sparse_attn(const float *q, const float *kv, const float *sink, const int *idxs, int m, int h, int d, float scale, float *out);
// o[h][d] -> grouped low-rank output: wo_a[groups * o_lora][h*d/groups], wo_b[D][groups * o_lora]
void wo_grouped(const float *o, int h, int d, int groups, int o_lora, const float *wo_a, const float *wo_b, int D, float *out);

struct AttnShape {
  int D = 0, heads = 0, head_dim = 0, rope_dim = 0, q_lora = 0, o_groups = 0, o_lora = 0, window = 0;
  int ratio = 0;  // this layer's compress ratio
  bool kv_source = false, index_source = false, index_keys = false, cand_source = false, uses_cand = false;
  int idx_heads = 0, idx_dim = 0, idx_topk = 0, cand_blocks = 0, cand_block = 0;
  double eps = 1e-20, rope_base = 10000;
  int64_t yarn_original = 0;  // 0 = no YaRN
  double yarn_factor = 1, yarn_fast = 32, yarn_slow = 1;
};
struct AttnWeights {
  std::vector<float> wq_a, q_norm, wq_b, wkv, kv_norm, wo_a, wo_b, sink;
  std::vector<float> comp_wkv, comp_wgate, comp_norm;       // kv source layers
  std::vector<float> idx_wq_b, idx_wproj, idx_wk, idx_knorm;  // index source layers (wk, knorm: key owners)
};
// What attention layers hand down the stack (SharedAttentionRuntime): one slot each, written by the source, read after.
struct AttnShared {
  std::vector<float> compress_kv;  // [n_compress][head_dim] after rope
  std::vector<float> index_k;      // [n_compress][idx_dim] after rope
  std::vector<int> topk;           // [n][topk_w] ids already offset (-1 = none)
  int topk_w = 0;
  std::vector<uint8_t> cand;       // [n][width] candidate masks
  int cand_w = 0;
};
// Attention.forward at start_pos 0 for x[n][D] (the normed block input): out[n][D].
void attention_prefill(const AttnShape &s, const AttnWeights &w, const float *x, int n, AttnShared &shared, float *out);

// ---- MoE (Gate, Expert, MoE.forward) ---------------------------------------------------------------------------------------
// scores = sqrt(softplus(W x)); selection by scores + bias, weights from the raw scores of the picked experts,
// normalised over the picks (+ 1e-20), times route_scale. Ties: lowest expert id. idx / weight come back best first.
void route(const float *x, int d, const float *gate_w, const float *bias, int n_experts, int topk, bool norm_topk, float route_scale, int *idx, float *weight);
// One SwiGLU expert: up clamped to [-limit, limit], gate clamped from above; out = w2 (weight * silu(gate) * up)
void expert(const float *x, int d, int inter, const float *w1, const float *w3, const float *w2, float limit, float weight, float *out);
struct MoeWeights {
  int d = 0, inter = 0, n_experts = 0, topk = 0;
  float limit = 0, route_scale = 1;
  std::vector<float> gate_w, bias;
  std::vector<std::vector<float>> w1, w2, w3;  // per routed expert
  std::vector<float> s1, s2, s3;               // shared expert
};
// y = sum_picks expert(x, weight) + shared(x); also reports the picks.
void moe(const MoeWeights &m, const float *x, float *y, int *idx_out = nullptr, float *w_out = nullptr);

// ---- Engram (NgramHashState, Engram.forward) -------------------------------------------------------------------------------
bool is_prime(uint64_t n);  // deterministic Miller-Rabin (64-bit)
// primes[layer][ngram - 2][head]: each (layer, n-gram size, head) takes the next unseen prime above the previous one, start vocab - 1
std::vector<std::vector<std::vector<int64_t>>> engram_primes(int n_layers, int max_ngram, int heads, int64_t start);
// offsets[layer][(ngram - 2) * heads + head] = cumulative sum of the flattened primes (exclusive)
std::vector<std::vector<int64_t>> engram_offsets(const std::vector<std::vector<std::vector<int64_t>>> &primes);
// Hash ids of the position `pos` for one engram layer. compressed[0..pos] are the compressed token ids (-1 = dead token),
// mult[max_ngram] the layer's odd multipliers, pad = the compressed pad id. Writes (max_ngram - 1) * heads ids.
// Load-time guard for the hash multipliers (reference compute_hash_multipliers: odd, positive, "bounded so that token_id * multiplier cannot overflow
// int64"). Returns "" when every mult[0..n) is odd, > 0 and max_token_id * mult fits int64; else a reason. engram_hash_ids itself uses wrapping
// unsigned products and a floor modulo (numpy / torch int64 semantics, no UB) so a bad multiplier gives the reference's wrapped answer, not a crash.
std::string engram_check_multipliers(const int64_t *mult, int n, int64_t max_token_id);
void engram_hash_ids(const int64_t *compressed, int64_t pos, int max_ngram, int heads, const int64_t *mult, const std::vector<std::vector<int64_t>> &layer_primes,
                     const std::vector<int64_t> &layer_offsets, int64_t pad, int64_t *out);
// Gate and add: streams h[hc][d] += sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)) * value[d] per stream, dot = <h, qw*kw, key> normalised
// per (token, stream) over d. key[hc][d] and value[d] come from wkv (rows -> key | value); q_weight / k_weight [hc][d].
void engram_gate(float *h, int hc, int d, const float *key, const float *value, const float *q_weight, const float *k_weight, double eps, bool open);

}  // namespace xenithium::arch::deepseek41::ref
