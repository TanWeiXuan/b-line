// Xenithium · ds41: the Engram flow of layers 1 and 14, as plain host code (no SYCL, no device) - c360 (ds41-ready).
//
// DeepSeek-V4.1-Flash has two Engram layers (1 and 14). At the START of such a layer (before the attention mixer) the 4 hyper-connection
// streams h[hc][5120] (bf16) get  h += gate * value  where
//   hash ids   24 per token (3 n-gram sizes x 8 heads) from the compressed token history (HashState)
//   rows       24 rows of 256 fp8 e4m3 + 8 e8m0 scales out of a 95 GiB table that stays on disk / in host RAM (RowSource), dequantised to bf16
//   kv         = wkv(emb[6144]) -> 25600 bf16: 4 keys (one per stream) + 1 shared value
//   gate       per (token, stream): rstd-normalised dot(h, q_w * k_w, key) / sqrt(d) -> sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
// The host owns the ids and the rows (the table never goes to a card); the card gets the dequantised embedding (12 KiB / token), runs the bf16
// GEMM (ops::gemm_bf16, wkv resident in the trunk) and the gate kernel (ops::engram_gate), exactly as engram_host.hpp (the 16/16 oracle) does.
// This header writes the ORDER, the sizes and the guards once, so the device forward (forward.cpp) and the host test run the same code: the forward
// fills `Ops` with queue calls, the host test fills it with engram_host.hpp.
//
// Switch: XEN_DS41_ENGRAM=1 turns the flow on. Default OFF: layers 1 and 14 then throw exactly as before ("has Engram: not wired").
//
// Our port on Niluthon's Xenithium (Apache-2.0); the formulas follow the DeepSeek-V4.1 reference model.py / engram.py (MIT).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "engram_host.hpp"
#include "xenithium/arch/deepseek41/ref.hpp"

namespace xenithium::ds41::engram {

// XEN_DS41_ENGRAM: unset / "" / "0" = off (default), anything else = on.
inline bool enabled() {
  const char *e = std::getenv("XEN_DS41_ENGRAM");
  return e && *e && std::string(e) != "0";
}

// c841: Engram prefetch of prompt chunks (Forward::engram_prefetch_start). A TP4 call gathers + dequantises the rows of every Engram layer on a helper thread from
// the call start (the token ids are known then); the hash ids themselves are still taken on the calling thread. Decode / verify (n <= SeqState::kMaxVerify) keeps
// the c749 bit; a prompt chunk (n above it, up to max_rows: the 512-row chunks of the 1M read) prefetches by default and XEN_DS41_ENGRAM_CHUNK_PREFETCH=0 is the
// kill switch (the old synchronous gather + q_.wait() upload). Pure policy so the host gate checks the truth table; only scheduling changes, the rows are the same.
inline bool chunk_prefetch_enabled() {
  const char *e = std::getenv("XEN_DS41_ENGRAM_CHUNK_PREFETCH");
  return !(e && std::strcmp(e, "0") == 0);
}
inline bool prefetch_for_call(bool engram, bool history, bool rows, bool decode_window, bool c749_prefetch, bool chunk_prefetch) {
  if (!engram || !history || !rows) return false;
  return decode_window ? c749_prefetch : chunk_prefetch;
}

struct Geometry {
  int dim = 5120, hc = 4, heads = 8, ngram = 4, head_dim = 256, block = 32;
  double eps = 1e-20, clamp = 1e-6;
  int cols() const { return (ngram - 1) * heads; }  // hash ids per token: 24
  int emb() const { return cols() * head_dim; }     // bf16 elements of the gathered embedding per token: 6144
  int kv() const { return dim * (hc + 1); }         // wkv output per token: 25600 (4 keys + 1 value)
  int row_w() const { return head_dim; }            // fp8 bytes of a table row
  int row_s() const { return head_dim / block; }    // e8m0 bytes of a table row
  void check() const {
    if (dim < 1 || hc < 1 || heads < 1 || ngram < 2 || head_dim < block || head_dim % block) throw std::invalid_argument("engram: bad geometry");
  }
};

// ---- ids ----------------------------------------------------------------------------------------------------------------------------
// The hash-id producer: the compressed-token history of ONE sequence (token ids mapped through engram.json's token_map; -1 = dead token) and the
// per-layer primes / offsets / multipliers. Positions must arrive in order (a chunk or a decode step continues where the history ends).
class HashState {
 public:
  // layers: the engram layer ids (config order); primes_flat: layers x (ngram - 1) x heads; mult_flat: layers x ngram (engram.json)
  HashState(const Geometry &g, std::vector<int> layers, const std::vector<int64_t> &primes_flat, const std::vector<int64_t> &mult_flat, int64_t pad,
            std::vector<int64_t> token_map)
      : g_(g), layers_(std::move(layers)), pad_(pad), map_(std::move(token_map)) {
    g_.check();
    const size_t nl = layers_.size(), per = static_cast<size_t>(g_.ngram - 1) * static_cast<size_t>(g_.heads);
    if (primes_flat.size() != nl * per) throw std::invalid_argument("engram: primes size is not layers x (ngram - 1) x heads");
    if (mult_flat.size() != nl * static_cast<size_t>(g_.ngram)) throw std::invalid_argument("engram: multipliers size is not layers x ngram");
    primes_.resize(nl);
    offsets_.resize(nl);
    mult_.resize(nl);
    for (size_t l = 0; l < nl; ++l) {
      int64_t run = 0;
      for (int i = 0; i < g_.ngram - 1; ++i) {
        primes_[l].emplace_back(primes_flat.begin() + static_cast<long>(l * per) + i * g_.heads, primes_flat.begin() + static_cast<long>(l * per) + (i + 1) * g_.heads);
        for (int h = 0; h < g_.heads; ++h) {
          offsets_[l].push_back(run);
          run += primes_[l].back()[static_cast<size_t>(h)];
        }
      }
      mult_[l].assign(mult_flat.begin() + static_cast<long>(l * g_.ngram), mult_flat.begin() + static_cast<long>((l + 1) * g_.ngram));
    }
  }
  // load-time guard (reference compute_hash_multipliers): "" = every multiplier is odd, positive and cannot overflow int64 with the largest compressed id
  std::string check_multipliers(int64_t max_token_id) const {
    for (const auto &m : mult_) {
      const std::string r = arch::deepseek41::ref::engram_check_multipliers(m.data(), g_.ngram, max_token_id);
      if (!r.empty()) return r;
    }
    return "";
  }
  int layer_index(int layer) const {
    for (size_t i = 0; i < layers_.size(); ++i)
      if (layers_[i] == layer) return static_cast<int>(i);
    return -1;
  }
  int64_t size() const { return static_cast<int64_t>(comp_.size()); }
  void reset() { comp_.clear(); }
  void truncate(int64_t n) {  // c555: drop the history after n tokens (a verify call's rejected rows)
    if (n < 0 || n > size()) throw std::out_of_range("engram: truncate past the history");
    comp_.resize(static_cast<size_t>(n));
  }
  // history: append token ids (through the token map) / already compressed ids
  void push_tokens(const int32_t *t, int n) {
    for (int i = 0; i < n; ++i) {
      if (t[i] < 0 || static_cast<size_t>(t[i]) >= map_.size()) throw std::out_of_range("engram: token id outside the token map");
      comp_.push_back(map_[static_cast<size_t>(t[i])]);
    }
  }
  void push_compressed(const int64_t *c, int n) { comp_.insert(comp_.end(), c, c + n); }
  // c774: a draft TREE verify call: the history holds its rows in row order (physical positions tree_pos0 ..), but row r's n-grams are
  // the tokens of ITS path (row r sits at position tree_pos0 + depth(r)). par[0] = -1, par[r] < r. clear_tree() after the call.
  void set_tree(int64_t pos0, const int *par, int n) {
    if (pos0 < 0 || n < 1 || par[0] != -1) throw std::invalid_argument("engram: set_tree needs a root row");
    for (int r = 1; r < n; ++r)
      if (par[r] < 0 || par[r] >= r) throw std::invalid_argument("engram: set_tree: a parent must be an earlier row");
    tree_pos0_ = pos0;
    tree_par_.assign(par, par + n);
  }
  void clear_tree() { tree_pos0_ = -1, tree_par_.clear(); }
  bool tree_on() const { return tree_pos0_ >= 0; }
  // ids for positions pos0 .. pos0 + n - 1 of `layer`; the history must already hold them (push first)
  void ids(int layer, int64_t pos0, int n, int64_t *out) const {
    const int li = layer_index(layer);
    if (li < 0) throw std::invalid_argument("engram: layer " + std::to_string(layer) + " has no Engram");
    if (pos0 < 0 || pos0 + n > size()) throw std::out_of_range("engram: ids asked for positions the history does not hold yet");
    for (int t = 0; t < n; ++t) {
      const int64_t p = pos0 + t;
      if (tree_pos0_ >= 0 && p > tree_pos0_ && p < tree_pos0_ + static_cast<int64_t>(tree_par_.size()) && tree_branch(static_cast<int>(p - tree_pos0_))) {
        // the row's virtual history: the committed tokens before the call, then its path (root .. itself); the same hash as a decode of that path
        const int r = static_cast<int>(p - tree_pos0_);
        int path[64], d = 0;
        for (int x = r; x >= 0 && d < 64; x = tree_par_[static_cast<size_t>(x)]) path[d++] = x;  // r, parent, .., 0
        const int64_t vpos = tree_pos0_ + d - 1;                                                   // the row's position
        const int L = static_cast<int>(std::min<int64_t>(g_.ngram, vpos + 1));
        int64_t tmp[16];
        if (g_.ngram > 16) throw std::invalid_argument("engram: tree ids support ngram <= 16");
        for (int s = 0; s < L; ++s) {  // tmp[L - 1 - s] = the token at position vpos - s
          const int64_t q = vpos - s;
          const int64_t dep = q - tree_pos0_;
          tmp[L - 1 - s] = dep >= 0 ? comp_[static_cast<size_t>(tree_pos0_ + path[d - 1 - dep])] : comp_[static_cast<size_t>(q)];
        }
        arch::deepseek41::ref::engram_hash_ids(tmp, L - 1, g_.ngram, g_.heads, mult_[static_cast<size_t>(li)].data(), primes_[static_cast<size_t>(li)],
                                         offsets_[static_cast<size_t>(li)], pad_, out + static_cast<size_t>(t) * g_.cols());
        continue;
      }
      arch::deepseek41::ref::engram_hash_ids(comp_.data(), p, g_.ngram, g_.heads, mult_[static_cast<size_t>(li)].data(), primes_[static_cast<size_t>(li)],
                                       offsets_[static_cast<size_t>(li)], pad_, out + static_cast<size_t>(t) * g_.cols());
    }
  }
  const Geometry &geometry() const { return g_; }

 private:
  Geometry g_;
  std::vector<int> layers_;
  int64_t pad_ = 2;
  std::vector<int64_t> map_, comp_;
  std::vector<std::vector<std::vector<int64_t>>> primes_;
  std::vector<std::vector<int64_t>> offsets_, mult_;
  int64_t tree_pos0_ = -1;    // c774: the tree verify call's first position (-1 = none)
  std::vector<int> tree_par_;  // c774: its rows' parents
  // a row whose path is not rows 0..r (its n-grams differ from the row-order history)
  bool tree_branch(int r) const {
    for (int x = r; x > 0; x = tree_par_[static_cast<size_t>(x)])
      if (tree_par_[static_cast<size_t>(x)] != x - 1) return true;
    return false;
  }
};

// ---- rows ---------------------------------------------------------------------------------------------------------------------------
// Where the table rows come from: the real one reads the 95 GiB safetensors in place through model::RowReader (engram_rows.hpp); tests use memory.
struct RowSource {
  virtual ~RowSource() = default;
  // w[i * row_w] / s[i * row_s] = the fp8 / e8m0 bytes of row ids[i] of the layer's table. Throws on an id outside the table.
  virtual void gather(int layer, const int64_t *ids, size_t n, uint8_t *w, uint8_t *s) = 0;
  virtual int64_t rows(int layer) const = 0;
};

inline void dequant_row(const Geometry &g, const uint8_t *w, const uint8_t *s, uint16_t *out) {
  const double *e = arch::deepseek41::host::e4m3_table();
  for (int b = 0; b < g.row_s(); ++b) {
    const double sc = arch::deepseek41::host::e8m0_to_f64(s[b]);
    for (int i = 0; i < g.block; ++i)
      out[b * g.block + i] = arch::deepseek41::host::f32_to_bf16(static_cast<float>(e[w[b * g.block + i]] * sc));
  }
}

// emb[t][c * head_dim ..] for n tokens: gather their 24 rows each and dequantise (bit-exact with engram_host.hpp's engram_embed_row)
inline void gather_emb(const Geometry &g, RowSource &src, int layer, const int64_t *hash_ids, int n, uint16_t *emb) {
  const size_t rows = static_cast<size_t>(n) * g.cols();
  std::vector<uint8_t> w(rows * g.row_w()), s(rows * g.row_s());
  src.gather(layer, hash_ids, rows, w.data(), s.data());
  for (size_t r = 0; r < rows; ++r) dequant_row(g, w.data() + r * g.row_w(), s.data() + r * g.row_s(), emb + r * g.head_dim);
}

// ---- the step -----------------------------------------------------------------------------------------------------------------------
// What a layer needs from the device, as callbacks (the forward binds them to the queue; the test binds them to the host oracle):
//   upload(emb, n)  host bf16 [n][emb] -> the card's "eng_emb" scratch
//   wkv(n)          eng_kv[n][kv] = bf16(eng_emb[n][emb] . wkv^T)   (fp32 accumulate, bf16 out: ops::gemm_bf16<uint16_t, uint16_t>)
//   gate(n)         stream[n][hc][dim] += gate * value, per (token, stream), in place
struct Ops {
  std::function<void(const uint16_t *emb, int n)> upload;
  std::function<void(int n)> wkv;
  std::function<void(int n)> gate;
};

// Rows the scratch buffers were sized for: a call over more rows than that must be split by the caller (the forward's max_rows is the bound).
inline void step(const Geometry &g, HashState &ids, RowSource &src, int layer, int64_t pos0, int n, int max_rows, const Ops &ops, int *calls = nullptr) {
  if (n < 1 || n > max_rows) throw std::invalid_argument("engram: n outside 1 .. max_rows");
  if (!ops.upload || !ops.wkv || !ops.gate) throw std::logic_error("engram: Ops not bound");
  if (ids.layer_index(layer) < 0) throw std::invalid_argument("engram: layer " + std::to_string(layer) + " has no Engram");
  if (pos0 + n > ids.size()) throw std::logic_error("engram: the token history was not pushed before the layer ran");
  std::vector<int64_t> h(static_cast<size_t>(n) * g.cols());
  ids.ids(layer, pos0, n, h.data());
  std::vector<uint16_t> emb(static_cast<size_t>(n) * g.emb());
  gather_emb(g, src, layer, h.data(), n, emb.data());
  ops.upload(emb.data(), n);  // order matters: the card reads eng_emb in wkv, eng_kv in gate, the stream last
  ops.wkv(n);
  ops.gate(n);
  if (calls) *calls += 3;
}

// A flat in-memory table for tests: rows sorted by hash id, as sub-3's golden pre-gathered them (EngramTable in engram_host.hpp).
struct MemRows : RowSource {
  struct T {
    int layer = 0;
    std::vector<uint8_t> w, s;
    std::vector<int64_t> ids;  // ascending
  };
  std::vector<T> t;
  Geometry g;
  explicit MemRows(const Geometry &geo) : g(geo) {}
  void gather(int layer, const int64_t *ids, size_t n, uint8_t *w, uint8_t *s) override {
    for (const T &x : t) {
      if (x.layer != layer) continue;
      for (size_t i = 0; i < n; ++i) {
        size_t lo = 0, hi = x.ids.size();
        while (lo < hi) {
          const size_t mid = (lo + hi) / 2;
          if (x.ids[mid] < ids[i]) lo = mid + 1;
          else hi = mid;
        }
        if (lo == x.ids.size() || x.ids[lo] != ids[i]) throw std::out_of_range("engram: row " + std::to_string(ids[i]) + " not in the table");
        std::memcpy(w + i * g.row_w(), x.w.data() + lo * g.row_w(), static_cast<size_t>(g.row_w()));
        std::memcpy(s + i * g.row_s(), x.s.data() + lo * g.row_s(), static_cast<size_t>(g.row_s()));
      }
      return;
    }
    throw std::out_of_range("engram: no table for layer " + std::to_string(layer));
  }
  int64_t rows(int layer) const override {
    for (const T &x : t)
      if (x.layer == layer) return static_cast<int64_t>(x.ids.size());
    return 0;
  }
};

}  // namespace xenithium::ds41::engram
