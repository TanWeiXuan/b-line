// Xenithium · ds41 pipeline TEST SUPPORT: a small truncated model (6 layers) whose layer math runs on the host, for the end-to-end host emulation of the
// pipeline (pipeline_test.cpp). What is real and what is a stand-in:
//   real      the expert math (moe_body.hpp tile dot products in the kernels' work decomposition, swiglu, router_body.hpp scores + top-k + weights),
//             the shared-expert dense dots, the TP2 slicing (an expert of width inter / tp read from the slice slots of the HotCache tables),
//             the pair sum (partials added in rank order), kv sources with ratio 2 and 1 read across stage borders, the window ring, Engram-free
//   stand-in  the hyper-connection mix (a fixed 4-stream mix instead of the sinkhorn), the attention (single shared K = V head, window + source rows,
//             a sink logit, grouped heads split over the pair; NOT the compressor / indexer of the real layers), norms, embedding, head
// The point is the PLUMBING: stage split, hand-off through host buffers, expert pool + hot cache (hit, miss, evict, in place), KV per stage and replicas.
// The in-place switch (GAP-PLAN row 6b) is read HERE, outside the pool: env DS41_FORBID_IN_PLACE, absent / empty / "0" = OFF = the old path,
// "1" or "yes" (any case) = ON, anything else is an error rather than a silent OFF (sub-1 BASELINE.md §4.1).
// It is handed to every HotCache of this pipeline by apply_forbid_in_place() below; the library default stays OFF (CacheOptions::forbid_in_place).
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "ds41/moe_body.hpp"
#include "ds41/router_body.hpp"
#include "stage.hpp"

namespace xenithium::arch::ds41::mini {

namespace k = xenithium::kernels::ds41;

struct Dims {
  int D = 256, inter = 512, E = 24, topk = 3, V = 96, L = 6, H = 4, dh = 32, window = 6, S = 4, max_pos = 64;
  float limit = 10.f, rscale = 1.5f;
  ExpertFmt fmt = ExpertFmt::int4;
};

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  float uni() { return static_cast<float>(static_cast<double>(next() >> 11) / 9007199254740992.0) * 2.f - 1.f; }  // [-1, 1)
};

inline uint16_t bf16_bits(float f) { return static_cast<uint16_t>(std::bit_cast<uint32_t>(k::bf16_round(f)) >> 16); }
inline float bf16_val(uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }
inline uint16_t half_bits(float f) {  // normal range, round half up on the dropped bit
  uint32_t u = std::bit_cast<uint32_t>(f);
  const int e = static_cast<int>((u >> 23) & 255) - 127 + 15;
  uint32_t h = (static_cast<uint32_t>(e) << 10) | ((u >> 13) & 1023u);
  h += (u >> 12) & 1u;
  return static_cast<uint16_t>((u >> 31) << 15 | h);
}

struct LayerW {
  std::vector<float> an, fn, wq, wk, wo, sink, gate, bias, w1, w3, w2;
  float a_att[4], c_att[4], b_att[4], a_ffn[4], c_ffn[4], b_ffn[4];
};

struct Net {
  Dims d;
  std::vector<int> kv_from = {-1, 1, 1, 3, 1, 3};  // layer 1 owns a ratio-2 cache (stage 0), 3 owns a ratio-1 cache (stage 1); 4 reads 1 across two borders
  std::vector<LayerW> L;
  std::vector<float> emb, head, fnorm;
  float a_fin[4];

  int ratio(int src) const { return src == 1 ? 2 : 1; }

  explicit Net(const Dims &dd, uint64_t seed = 7) : d(dd) {
    Rng r(seed);
    auto fill = [&](std::vector<float> &v, size_t n, float scale, bool bf) {
      v.resize(n);
      for (float &x : v) x = bf ? k::bf16_round(r.uni() * scale) : r.uni() * scale;
    };
    const size_t D = static_cast<size_t>(d.D), I = static_cast<size_t>(d.inter), E = static_cast<size_t>(d.E), HD = static_cast<size_t>(d.H * d.dh);
    L.resize(static_cast<size_t>(d.L));
    for (LayerW &w : L) {
      fill(w.an, D, 1.f, false), fill(w.fn, D, 1.f, false);
      for (float &x : w.an) x = 1.f + 0.2f * x;
      for (float &x : w.fn) x = 1.f + 0.2f * x;
      fill(w.wq, HD * D, 0.15f, true), fill(w.wk, static_cast<size_t>(d.dh) * D, 0.15f, true), fill(w.wo, D * HD, 0.15f, true);
      fill(w.sink, static_cast<size_t>(d.H), 1.f, false);
      fill(w.gate, E * D, 0.5f, false), fill(w.bias, E, 0.1f, false);
      fill(w.w1, I * D, 0.08f, true), fill(w.w3, I * D, 0.08f, true), fill(w.w2, D * I, 0.08f, true);
      for (int i = 0; i < 4; ++i) {
        w.a_att[i] = 0.25f + 0.1f * r.uni(), w.c_att[i] = 0.9f + 0.1f * r.uni(), w.b_att[i] = 0.5f + 0.2f * r.uni();
        w.a_ffn[i] = 0.25f + 0.1f * r.uni(), w.c_ffn[i] = 0.9f + 0.1f * r.uni(), w.b_ffn[i] = 0.5f + 0.2f * r.uni();
      }
    }
    fill(emb, static_cast<size_t>(d.V) * D, 1.f, true), fill(head, static_cast<size_t>(d.V) * D, 0.3f, false), fill(fnorm, D, 1.f, false);
    for (float &x : fnorm) x = 1.f + 0.2f * x;
    for (int i = 0; i < 4; ++i) a_fin[i] = 0.25f + 0.05f * r.uni();
  }

  // One routed expert in the FULL slot layout (ExpertSlot::make(D, inter, fmt)): random tile bytes + scales in a sane range. Deterministic in (layer, e).
  void full_expert(int layer, int e, uint8_t *out) const {
    const ExpertSlot s = ExpertSlot::make(d.D, d.inter, d.fmt);
    std::memset(out, 0, static_cast<size_t>(s.bytes));
    Rng r(1000003ull * static_cast<uint64_t>(layer + 1) + static_cast<uint64_t>(e) * 7919ull + 99);
    auto bytes = [&](int64_t off, int64_t n) {
      for (int64_t i = 0; i < n; ++i) out[off + i] = static_cast<uint8_t>(r.next());
    };
    bytes(s.gu_codes, static_cast<int64_t>(d.D) * d.inter);
    bytes(s.dn_codes, static_cast<int64_t>(d.inter) * d.D / 2);
    if (d.fmt == ExpertFmt::int4) {
      auto sc = [&](int64_t off, int64_t n) {
        for (int64_t i = 0; i < n; ++i) {
          const uint16_t h = half_bits(0.002f + 0.004f * (r.uni() + 1.f));
          std::memcpy(out + off + 2 * i, &h, 2);
        }
      };
      sc(s.gu_scales, static_cast<int64_t>(d.D / 128) * 2 * d.inter);
      sc(s.dn_scales, static_cast<int64_t>(d.inter / 128) * d.D);
    } else {
      auto s8 = [&](int64_t off, int64_t n) {
        for (int64_t i = 0; i < n; ++i) out[off + i] = static_cast<uint8_t>(119 + static_cast<int>(r.next() % 5));
      };
      s8(s.gu_s8, static_cast<int64_t>(d.D / 32) * 2 * d.inter);
      s8(s.dn_s8, static_cast<int64_t>(d.inter / 32) * d.D);
    }
  }
};

inline void rmsnorm(const float *x, const float *w, int n, float *out) {
  float ss = 0.f;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const float r = 1.f / std::sqrt(ss / static_cast<float>(n) + 1e-6f);
  for (int i = 0; i < n; ++i) out[i] = x[i] * r * w[i];
}

struct MiniCounters {
  std::atomic<int64_t> slab_reads{0}, pool_reads{0}, expert_calls{0};
};

// ---- the in-place switch (GAP-PLAN row 6b, wired outside the pool) ---------------------------------------------------------------------
// DS41_FORBID_IN_PLACE, read here and nowhere else in the mini pipeline. The parsing is the one sub-1 froze in BASELINE.md §4.1:
//   absent, empty or exactly "0"      OFF  a miss for which no slot can be freed is served from host RAM in place, counted in FetchStats::in_place
//   "1", "yes" in any case            ON   HotCache::prepare throws InPlaceForbidden (layer, expert, free slots) at that exact point instead
//   anything else                     an error, thrown here — never a silent OFF, because a typo must not turn the first-card rule off by accident
// The counters keep working either way; ON only replaces the in-place read with the typed error, which the runner turns into exit code 4.
inline bool env_forbid_in_place() {
  const char *e = std::getenv("DS41_FORBID_IN_PLACE");
  if (!e || !*e || std::string(e) == "0") return false;
  std::string v(e);
  for (char &c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (v == "1" || v == "yes") return true;
  throw std::invalid_argument("DS41_FORBID_IN_PLACE=" + std::string(e) +
                              ": only 0 (off), 1 and yes (on, any case) are accepted; a bad value is an error, not a silent off");
}

// One option, four call sites: the cache options of a pool built by hand, a HotCache that already exists, a stage, and the whole stage vector of
// a pipeline. `v` defaults to the environment, so every path reads the same switch once per call.
inline void apply_forbid_in_place(CacheOptions &co, bool v = env_forbid_in_place()) { co.forbid_in_place = v; }
inline void apply_forbid_in_place(HotCache &c, bool v = env_forbid_in_place()) { c.set_forbid_in_place(v); }
inline void apply_forbid_in_place(Stage &s, bool v = env_forbid_in_place()) {
  for (int r = 0; r < s.tp(); ++r) s.card(r).cache->set_forbid_in_place(v);
}
inline void apply_forbid_in_place(const std::vector<std::unique_ptr<Stage>> &stages, bool v = env_forbid_in_place()) {
  for (const std::unique_ptr<Stage> &s : stages) apply_forbid_in_place(*s, v);
}

class MiniModel final : public StageModel {
 public:
  // The switch is read from the environment once, at construction; a caller that builds the model by hand can pass it explicitly.
  MiniModel(const Net &n, int, bool forbid_in_place = env_forbid_in_place()) : net_(n), forbid_(forbid_in_place) {}
  bool skip_import = false;  // fault injection: replicas never receive their rows
  MiniCounters ctr;
  bool forbid_in_place() const { return forbid_; }

  void embed(Stage &s, const StageCall &c) override {
    const int D = net_.d.D, S = net_.d.S;
    for (int r = 0; r < s.tp(); ++r) {
      uint16_t *st = s.streams(r);
      for (int t = 0; t < c.rows; ++t) {
        const int tok = c.ids[t];
        if (tok < 0 || tok >= net_.d.V) throw std::runtime_error("mini: token outside the vocabulary");
        for (int i = 0; i < S; ++i)
          for (int d = 0; d < D; ++d) st[(static_cast<size_t>(t) * S + i) * D + d] = bf16_bits(net_.emb[static_cast<size_t>(tok) * D + d]);
      }
    }
  }

  void run_layers(Stage &s, const StageCall &c) override {
    // Before the first prepare() of this stage. Each stage runs in its own thread (Pipeline::run, stage.cpp) and touches only its own cards,
    // so writing the option here is one writer per cache; it is idempotent and changes no counter that prepare() already added.
    apply_forbid_in_place(s, forbid_);
    for (int l : s.spec().layers) layer(s, l, c);
  }

  void head(Stage &s, const StageCall &c, std::vector<float> &logits) override {
    const int D = net_.d.D, S = net_.d.S, V = net_.d.V;
    logits.assign(static_cast<size_t>(V), 0.f);
    for (int r = 0; r < s.tp(); ++r) {  // each card the vocabulary rows of its share; both read their own copy of the streams
      const uint16_t *st = s.streams(r) + static_cast<size_t>(c.rows - 1) * S * D;
      std::vector<float> y(static_cast<size_t>(D), 0.f), x(static_cast<size_t>(D));
      for (int d = 0; d < D; ++d) {
        float a = 0.f;
        for (int i = 0; i < S; ++i) a += net_.a_fin[i] * bf16_val(st[static_cast<size_t>(i) * D + d]);
        y[static_cast<size_t>(d)] = a;
      }
      rmsnorm(y.data(), net_.fnorm.data(), D, x.data());
      const int v0 = r * V / s.tp(), v1 = (r + 1) * V / s.tp();
      for (int v = v0; v < v1; ++v) {
        float a = 0.f;
        for (int d = 0; d < D; ++d) a += net_.head[static_cast<size_t>(v) * D + d] * x[static_cast<size_t>(d)];
        logits[static_cast<size_t>(v)] = a;
      }
    }
  }

  void kv_new_rows(int src, int64_t pos0, int rows, int64_t &row0, int64_t &n) const override {
    const int64_t r = net_.ratio(src), first = (pos0 + r - 1) / r, last = (pos0 + rows - 1) / r;
    row0 = first;
    n = last >= first ? last - first + 1 : 0;
  }
  void export_kv(Stage &s, const StageCall &c, int src, int64_t row0, int64_t n, std::vector<uint8_t> &out) override {
    const size_t rb = static_cast<size_t>(net_.d.dh) * 2;
    out.assign(static_cast<size_t>(n) * rb, 0);
    std::memcpy(out.data(), s.card(0).kv->pool(c.slot, src) + static_cast<size_t>(row0) * rb, out.size());
  }
  void import_kv(Stage &s, const StageCall &c, int src, int64_t row0, int64_t n, const uint8_t *bytes) override {
    if (skip_import) return;
    const size_t rb = static_cast<size_t>(net_.d.dh) * 2;
    for (int r = 0; r < s.tp(); ++r) std::memcpy(s.card(r).kv->pool(c.slot, src) + static_cast<size_t>(row0) * rb, bytes, static_cast<size_t>(n) * rb);
  }

  StageKvSpec kv_spec(const StageSpec &sp) const {
    StageKvSpec k;
    k.ring_layers = sp.layers;
    k.ring_bytes = static_cast<int64_t>(net_.d.window) * net_.d.dh * 2;
    auto add = [&](int src, bool owner) {
      KvPoolSpec p;
      p.layer = src, p.owner = owner;
      p.rows = net_.d.max_pos / net_.ratio(src) + 2;
      p.row_bytes = static_cast<int64_t>(net_.d.dh) * 2;
      k.pools.push_back(p);
    };
    for (int o : sp.kv_owned) add(o, true);
    for (int r : sp.kv_replica) add(r, false);
    return k;
  }

 private:
  void layer(Stage &s, int l, const StageCall &c) {
    const Dims &d = net_.d;
    const LayerW &w = net_.L[static_cast<size_t>(l)];
    const int D = d.D, S = d.S, rows = c.rows, tp = s.tp(), dh = d.dh, H = d.H, W = d.window;
    std::vector<float> h(static_cast<size_t>(rows) * S * D);
    {
      const uint16_t *st = s.streams(0);
      for (size_t i = 0; i < h.size(); ++i) h[i] = bf16_val(st[i]);
    }
    const int src = net_.kv_from[static_cast<size_t>(l)];
    const bool owner = src == l;
    std::vector<float> y(static_cast<size_t>(D)), x(static_cast<size_t>(D)), krow(static_cast<size_t>(dh));
    // ---- attention, row by row (the ring and the pool are written in order) ----
    for (int t = 0; t < rows; ++t) {
      const int64_t p = c.pos0 + t;
      float *ht = h.data() + static_cast<size_t>(t) * S * D;
      for (int dd = 0; dd < D; ++dd) {
        float a = 0.f;
        for (int i = 0; i < S; ++i) a += w.a_att[i] * ht[static_cast<size_t>(i) * D + dd];
        y[static_cast<size_t>(dd)] = a;
      }
      rmsnorm(y.data(), w.an.data(), D, x.data());
      for (int j = 0; j < dh; ++j) {
        float a = 0.f;
        for (int dd = 0; dd < D; ++dd) a += w.wk[static_cast<size_t>(j) * D + dd] * x[static_cast<size_t>(dd)];
        krow[static_cast<size_t>(j)] = k::bf16_round(a);
      }
      for (int r = 0; r < tp; ++r) {  // the single K = V head is computed and kept on both cards
        uint16_t *ring = reinterpret_cast<uint16_t *>(s.card(r).kv->ring(c.slot, l));
        for (int j = 0; j < dh; ++j) ring[static_cast<size_t>(p % W) * dh + j] = bf16_bits(krow[static_cast<size_t>(j)]);
        if (owner && p % net_.ratio(l) == 0) {
          uint16_t *pool = reinterpret_cast<uint16_t *>(s.card(r).kv->pool(c.slot, l));
          for (int j = 0; j < dh; ++j) pool[static_cast<size_t>(p / net_.ratio(l)) * dh + j] = bf16_bits(krow[static_cast<size_t>(j)]);
        }
      }
      std::vector<float> attn(static_cast<size_t>(D), 0.f);
      for (int r = 0; r < tp; ++r) {  // rank r: heads [r * H / tp, (r + 1) * H / tp), reads ITS card's KV
        const uint16_t *ring = reinterpret_cast<const uint16_t *>(s.card(r).kv->ring(c.slot, l));
        const uint16_t *pool = src >= 0 ? reinterpret_cast<const uint16_t *>(s.card(r).kv->pool(c.slot, src)) : nullptr;
        std::vector<const uint16_t *> keys;
        for (int64_t q = std::max<int64_t>(0, p - W + 1); q <= p; ++q) keys.push_back(ring + static_cast<size_t>(q % W) * dh);
        if (pool)
          for (int64_t i = 0; i <= p / net_.ratio(src); ++i) keys.push_back(pool + static_cast<size_t>(i) * dh);
        std::vector<float> part(static_cast<size_t>(D), 0.f), q(static_cast<size_t>(dh)), o(static_cast<size_t>(dh)), sc(keys.size());
        for (int hh = r * H / tp; hh < (r + 1) * H / tp; ++hh) {
          for (int j = 0; j < dh; ++j) {
            float a = 0.f;
            for (int dd = 0; dd < D; ++dd) a += w.wq[(static_cast<size_t>(hh) * dh + j) * D + dd] * x[static_cast<size_t>(dd)];
            q[static_cast<size_t>(j)] = k::bf16_round(a);
          }
          float m = w.sink[static_cast<size_t>(hh)];
          for (size_t ki = 0; ki < keys.size(); ++ki) {
            float a = 0.f;
            for (int j = 0; j < dh; ++j) a += q[static_cast<size_t>(j)] * bf16_val(keys[ki][j]);
            sc[ki] = a / std::sqrt(static_cast<float>(dh));
            m = std::max(m, sc[ki]);
          }
          float den = std::exp(w.sink[static_cast<size_t>(hh)] - m);
          for (size_t ki = 0; ki < keys.size(); ++ki) {
            sc[ki] = std::exp(sc[ki] - m);
            den += sc[ki];
          }
          std::fill(o.begin(), o.end(), 0.f);
          for (size_t ki = 0; ki < keys.size(); ++ki)
            for (int j = 0; j < dh; ++j) o[static_cast<size_t>(j)] += sc[ki] * bf16_val(keys[ki][j]);
          for (int j = 0; j < dh; ++j) o[static_cast<size_t>(j)] = k::bf16_round(o[static_cast<size_t>(j)] / den);
          for (int dd = 0; dd < D; ++dd) {
            float a = 0.f;
            for (int j = 0; j < dh; ++j) a += w.wo[static_cast<size_t>(dd) * H * dh + static_cast<size_t>(hh) * dh + j] * o[static_cast<size_t>(j)];
            part[static_cast<size_t>(dd)] += a;
          }
        }
        for (int dd = 0; dd < D; ++dd) attn[static_cast<size_t>(dd)] += part[static_cast<size_t>(dd)];  // the pair sum, rank order
      }
      for (int i = 0; i < S; ++i)
        for (int dd = 0; dd < D; ++dd) ht[static_cast<size_t>(i) * D + dd] = k::bf16_round(w.c_att[i] * ht[static_cast<size_t>(i) * D + dd] + w.b_att[i] * attn[static_cast<size_t>(dd)]);
    }
    // ---- MoE for all rows: route, make the union of picks readable on each card, compute ----
    const int E = d.E, K = d.topk, I = d.inter, nc = I / tp, kg = D / 128;
    std::vector<float> xs(static_cast<size_t>(rows) * D), wts(static_cast<size_t>(rows) * K);
    std::vector<int> idx(static_cast<size_t>(rows) * K);
    k::RouterParams rp;
    rp.n_experts = E, rp.topk = K, rp.route_scale = d.rscale;
    for (int t = 0; t < rows; ++t) {
      float *ht = h.data() + static_cast<size_t>(t) * S * D;
      for (int dd = 0; dd < D; ++dd) {
        float a = 0.f;
        for (int i = 0; i < S; ++i) a += w.a_ffn[i] * ht[static_cast<size_t>(i) * D + dd];
        y[static_cast<size_t>(dd)] = a;
      }
      rmsnorm(y.data(), w.fn.data(), D, xs.data() + static_cast<size_t>(t) * D);
      std::vector<float> score(static_cast<size_t>(E));
      for (int e = 0; e < E; ++e) {
        float lg = 0.f;
        for (int lid = 0; lid < 128; ++lid) lg += k::router_dot(w.gate.data() + static_cast<size_t>(e) * D, xs.data() + static_cast<size_t>(t) * D, D, lid, 128);
        score[static_cast<size_t>(e)] = k::router_score(lg, 1.f);
      }
      k::router_select_row(score.data(), w.bias.data(), rp, idx.data() + static_cast<size_t>(t) * K, wts.data() + static_cast<size_t>(t) * K);
    }
    std::vector<std::vector<float>> mo(static_cast<size_t>(tp), std::vector<float>(static_cast<size_t>(rows) * D, 0.f));
    for (int r = 0; r < tp; ++r) {
      HotCache &cache = *s.card(r).cache;
      cache.prepare(l, idx.data(), rows * K);  // the fetch of this layer's misses (host -> this card, over its own link)
      const ExpertPtrs &T = cache.table(l);
      const int c0 = r * nc;
      std::vector<float> act(static_cast<size_t>(K) * nc), sact(static_cast<size_t>(nc));
      for (int t = 0; t < rows; ++t) {
        const float *xt = xs.data() + static_cast<size_t>(t) * D;
        const int *ix = idx.data() + static_cast<size_t>(t) * K;
        const float *wt = wts.data() + static_cast<size_t>(t) * K;
        for (int j = 0; j < K; ++j) {
          const int e = ix[j];
          const uint8_t *gu = T.gu_codes[e];
          if (cache.resident(l, e)) {
            if (!cache.slab_contains(gu)) throw std::runtime_error("mini: resident expert read outside the slab");
            ++ctr.slab_reads;
          } else {
            if (gu != cache.slot_ptr(l, e)) throw std::runtime_error("mini: in-place expert not at its pool address");
            ++ctr.pool_reads;
          }
          ++ctr.expert_calls;
          for (int cc = 0; cc < nc; ++cc) {
            float g = 0.f, u = 0.f;
            for (int ks = 0; ks < 8; ++ks) {
              if (d.fmt == ExpertFmt::int4) {
                g += k::w4_col_groups(gu, T.gu_scales[e], 2 * nc, cc, ks, 8, kg, xt, 0);
                u += k::w4_col_groups(gu, T.gu_scales[e], 2 * nc, nc + cc, ks, 8, kg, xt, 0);
              } else {
                g += k::xf4_col_groups(gu, T.gu_s8[e], 2 * nc, cc, ks, 8, kg, xt, 0);
                u += k::xf4_col_groups(gu, T.gu_s8[e], 2 * nc, nc + cc, ks, 8, kg, xt, 0);
              }
            }
            act[static_cast<size_t>(j) * nc + cc] = k::swiglu_clamped(g, u, d.limit, wt[j]);
          }
        }
        float *yp = mo[static_cast<size_t>(r)].data() + static_cast<size_t>(t) * D;
        for (int dd = 0; dd < D; ++dd) {
          float a = 0.f;
          for (int j = 0; j < K; ++j) {
            const int e = ix[j];
            if (d.fmt == ExpertFmt::int4) a += k::w4_col_groups(T.dn_codes[e], T.dn_scales[e], D, dd, 0, 1, nc / 128, act.data() + static_cast<size_t>(j) * nc, 0);
            else a += k::xf4_col_groups(T.dn_codes[e], T.dn_s8[e], D, dd, 0, 1, nc / 128, act.data() + static_cast<size_t>(j) * nc, 0);
          }
          yp[dd] = a;
        }
        for (int cc = 0; cc < nc; ++cc) {  // shared expert slice
          float g = 0.f, u = 0.f;
          for (int lid = 0; lid < 128; ++lid) {
            g += k::dense_dot(w.w1.data() + static_cast<size_t>(c0 + cc) * D, xt, 0, D, lid, 128);
            u += k::dense_dot(w.w3.data() + static_cast<size_t>(c0 + cc) * D, xt, 0, D, lid, 128);
          }
          sact[static_cast<size_t>(cc)] = k::swiglu_clamped(g, u, d.limit, 1.f);
        }
        for (int dd = 0; dd < D; ++dd) {
          float a = 0.f;
          for (int lid = 0; lid < 128; ++lid) a += k::dense_dot(w.w2.data() + static_cast<size_t>(dd) * I, sact.data(), c0, nc, lid, 128);
          yp[dd] += a;
        }
      }
    }
    for (int t = 0; t < rows; ++t) {
      float *ht = h.data() + static_cast<size_t>(t) * S * D;
      for (int i = 0; i < S; ++i)
        for (int dd = 0; dd < D; ++dd) {
          float m = 0.f;
          for (int r = 0; r < tp; ++r) m += mo[static_cast<size_t>(r)][static_cast<size_t>(t) * D + dd];  // the pair sum, rank order
          ht[static_cast<size_t>(i) * D + dd] = k::bf16_round(w.c_ffn[i] * ht[static_cast<size_t>(i) * D + dd] + w.b_ffn[i] * m);
        }
    }
    for (int r = 0; r < tp; ++r) {
      uint16_t *st = s.streams(r);
      for (size_t i = 0; i < h.size(); ++i) st[i] = bf16_bits(h[i]);
    }
  }

  const Net &net_;
  bool forbid_ = false;  // DS41_FORBID_IN_PLACE at construction (or the explicit argument); handed to every card's HotCache in run_layers
};

}  // namespace xenithium::arch::ds41::mini
