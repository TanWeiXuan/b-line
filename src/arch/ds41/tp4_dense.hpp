// c693 TP4 dense trunk: geometry, slice plan, transport rule and host-staged gather helpers. Host half, no SYCL:
// tested by tests/ds41_tp4_test.cpp; the device exchange is tp4_sycl.hpp.
//
// Rule: every dense Linear is a whole-k dot in a fixed lane order, so slicing output rows is bit-identical
// (src/arch/ds41/gemv_twin.hpp, DESIGN-TP4.md 2.3). k is NEVER split and no partial sum is added across cards.
// Every card holds 1/ranks of the output rows of every dense Linear, plus the small replicated vectors
// (norms, hc_base, idx weights_proj, idx_wk, engram wkv) needed by every card. Payload exchanges are gathers:
// each card contributes its packed row slice; the host copies every row's slices into the full row on every card.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "xenithium/util/transport.hpp"

namespace xenithium::tp4 {

struct Geom {
  int ranks = 4;
  int hidden = 5120, moe_inter = 2304, topk = 8;
  int q_lora = 1280, heads = 64, head_dim = 512, o_groups = 8, o_lora = 1024;
  int index_heads = 32, index_dim = 128, index_topk = 512;
  int vocab = 129280, n_routed = 384, hc_mult = 4, hc_mix = 24, layers = 40;

  int64_t hc_K() const { return static_cast<int64_t>(hc_mult) * hidden; }
  int q_lora_slice() const { return q_lora / ranks; }
  int heads_slice() const { return heads / ranks; }
  int q_dim() const { return heads * head_dim; }
  int q_dim_slice() const { return heads_slice() * head_dim; }
  int wkv_slice() const { return head_dim / ranks; }
  int comp_slice() const { return head_dim / ranks; }
  int o_group_slice() const { return o_groups / ranks; }
  int wo_a_slice() const { return o_group_slice() * o_lora; }
  int wo_a_full() const { return o_groups * o_lora; }
  int wo_b_slice() const { return hidden / ranks; }
  int idx_heads_slice() const { return index_heads / ranks; }
  int idx_wq_b_slice() const { return idx_heads_slice() * index_dim; }
  int idx_wq_b_full() const { return index_heads * index_dim; }
  int router_slice() const { return n_routed / ranks; }
  int sh_inter_slice() const { return moe_inter / ranks; }
  int sh_hidden_slice() const { return hidden / ranks; }
  int hc_mix_slice() const { return hc_mix / ranks; }
  int vocab_slice() const { return vocab / ranks; }

  void check() const {
    auto need = [&](bool ok, const char *what) {
      if (!ok) throw std::invalid_argument(std::string("tp4::Geom: ") + what);
    };
    need(ranks >= 1, "ranks must be >= 1");
    need(hidden > 0 && moe_inter > 0 && topk > 0, "empty hidden / inter / topk");
    need(hidden % ranks == 0, "hidden must be a multiple of ranks (output-row slices)");
    need(moe_inter % ranks == 0, "moe_inter must be a multiple of ranks (expert/shared column slices)");
    need((sh_hidden_slice()) % 32 == 0, "hidden/ranks must be a multiple of 32 (fp8 block row slice)");
    need((sh_inter_slice()) % 32 == 0, "moe_inter/ranks must be a multiple of 32 (fp8 block row slice)");
    need((moe_inter / ranks) % 16 == 0 && (hidden / ranks) % 16 == 0, "EP4 slice widths must be multiples of 16");
    need(q_lora % ranks == 0 && q_lora_slice() % 32 == 0, "q_lora/ranks must be a multiple of 32 (fp8 block row slice)");
    need(heads % (ranks * 16) == 0, "heads must be a multiple of ranks*16 (attention core kHG=16)");
    need(head_dim % ranks == 0 && wkv_slice() % 32 == 0, "head_dim/ranks must be a multiple of 32");
    need(o_groups % ranks == 0, "o_groups must be a multiple of ranks (whole wo_a groups per card)");
    need(o_lora % 32 == 0, "o_lora must be a multiple of 32");
    need(index_heads % ranks == 0, "index_heads must be a multiple of ranks");
    need(index_dim > 0 && idx_wq_b_slice() % 32 == 0, "indexer wq_b slice must be a multiple of 32 (fp8 block row slice)");
    need(index_topk > 0, "index_topk must be positive");
    need(vocab % ranks == 0, "vocab must be a multiple of ranks (head/embed row slices)");
    need(n_routed % ranks == 0, "n_routed must be a multiple of ranks (router row slices)");
    need(hc_mix % ranks == 0, "hc_mix must be a multiple of ranks");
    need(hc_mult > 0 && layers > 0, "empty hc_mult / layers");
  }

  // Every message we exchange, in bytes (packed local slice and assembled full row for `rows` rows).
  struct MaxBytes {
    int64_t slice = 0, full = 0;
  };
  MaxBytes max_bytes(int rows) const {
    const int64_t R = rows;
    MaxBytes m;
    auto add = [&](int64_t slice, int64_t full) { m.slice = std::max(m.slice, slice); m.full = std::max(m.full, full); };
    // embed rows: each card writes its owned rows into sparse row slots of the slice area; full = [R][hidden] bf16
    add(R * static_cast<int64_t>(hidden) * 2, R * static_cast<int64_t>(hidden) * 2);
    // ids broadcast: [R][index_topk] ids + [R] nvalid
    add(R * (static_cast<int64_t>(index_topk) + 1) * 4, R * (static_cast<int64_t>(index_topk) + 1) * 4);
    // qr, kv, compressor projections
    add(R * q_lora_slice() * 2, R * static_cast<int64_t>(q_lora) * 2);
    add(R * wkv_slice() * 2, R * static_cast<int64_t>(head_dim) * 2);
    add(R * comp_slice() * 4, R * static_cast<int64_t>(head_dim) * 4);
    // indexer q
    add(R * static_cast<int64_t>(idx_wq_b_slice()) * 2, R * static_cast<int64_t>(idx_wq_b_full()) * 2);
    // wo_a / wo_b
    add(R * static_cast<int64_t>(wo_a_slice()) * 2, R * static_cast<int64_t>(wo_a_full()) * 2);
    add(R * static_cast<int64_t>(wo_b_slice()) * 4, R * static_cast<int64_t>(hidden) * 4);
    // c743: the Engram wkv output gather ([R][(hc + 1) * hidden] bf16, sliced over the ranks): 51,200 B a row, 105 MB at 2048 rows, always below the routed-act line below (55,296 B a row);
    // listed so that a shape change raises the block size (ExchangeLayout::check throws, never overruns) instead of relying on that inequality
    add(R * static_cast<int64_t>(hc_mult + 1) * hidden / ranks * 2, R * static_cast<int64_t>(hc_mult + 1) * hidden * 2);
    // hc mixes / router scores
    add(R * hc_mix_slice() * 4, R * static_cast<int64_t>(hc_mix) * 4);
    add(R * router_slice() * 4, R * static_cast<int64_t>(n_routed) * 4);
    // routed act, shared act, expert/shared output
    add(R * topk * static_cast<int64_t>(sh_inter_slice()) * 4, R * topk * static_cast<int64_t>(moe_inter) * 4);
    add(R * static_cast<int64_t>(sh_inter_slice()) * 4, R * static_cast<int64_t>(moe_inter) * 4);
    add(R * static_cast<int64_t>(wo_b_slice()) * 4, R * static_cast<int64_t>(hidden) * 4);
    return m;
  }
};

// Rank r's rows of an [n][k] row-major matrix. Throws if n is not divisible by ranks.
inline int64_t row_offset(int64_t n, int rank, int ranks) {
  if (ranks < 1 || rank < 0 || rank >= ranks) throw std::invalid_argument("tp4: bad rank");
  if (n % ranks) throw std::invalid_argument("tp4: rows " + std::to_string(n) + " not divisible by ranks " + std::to_string(ranks));
  return (n / ranks) * rank;
}
inline int64_t row_count(int64_t n, int ranks) {
  if (ranks < 1 || n % ranks) throw std::invalid_argument("tp4: rows not divisible by ranks");
  return n / ranks;
}

// Row slice of an fp8 Linear: w [n][k] codes, s [ceil(n/block)][ceil(k/block)] e8m0 scales.
struct Fp8RowSlice {
  int64_t row0 = 0, rows = 0, k = 0, block = 0;
  int64_t scale_row0 = 0, scale_rows = 0, scale_cols = 0;
  size_t w_off = 0, s_off = 0;
};
inline Fp8RowSlice fp8_row_slice(int64_t n, int64_t k, int block, int rank, int ranks) {
  if (n <= 0 || k <= 0 || block <= 0) throw std::invalid_argument("tp4::fp8_row_slice: empty shape");
  if (n % ranks) throw std::invalid_argument("tp4::fp8_row_slice: n not divisible by ranks");
  Fp8RowSlice o;
  o.row0 = row_offset(n, rank, ranks);
  o.rows = row_count(n, ranks);
  o.k = k;
  o.block = block;
  if (o.row0 % block) throw std::invalid_argument("tp4::fp8_row_slice: slice row offset " + std::to_string(o.row0) + " is not a multiple of the scale block " + std::to_string(block));
  o.scale_cols = (k + block - 1) / block;
  o.scale_row0 = o.row0 / block;
  o.scale_rows = (o.rows + block - 1) / block;
  if (o.row0 + o.rows < n && (o.row0 + o.rows) % block)
    throw std::invalid_argument("tp4::fp8_row_slice: slice end is not on a scale block boundary");
  o.w_off = static_cast<size_t>(o.row0) * static_cast<size_t>(k);
  o.s_off = static_cast<size_t>(o.scale_row0) * static_cast<size_t>(o.scale_cols);
  return o;
}

// The peer flags are 4-way (px::Ptr4): 2..4 cards. A bigger set would silently drop flags and hang, so it is refused.
// c726: XEN_DS41_TP4_QWEN=1 = the Qwen-layout mode (default off): full hc / router weights on every card (no gather), the attention output
// projection wo_b split on K (a fp32 partial per card + ONE all-reduce), the first projections' gathers merged into one collective, the MoE activation
// gathers merged. The wo_b K-split (bit 32) is NOT bit-identical to PP4 / one card (K sum order; measured KL 0.02-0.04); quality is measured against the one-card reference in the c726 windows (to be proved there, not assumed).
// bit mask of the Qwen-layout pieces (XEN_DS41_TP4_QWEN=1 = only the verified pieces, kQwenVerified; other values select pieces for bisect windows): 1 full hc fn (no mix gathers), 2 full router (no gather), 4 merged qr / kv / compressor gather,
// 8 ids + nvalid in one broadcast, 16 merged act + shared-act gather, 32 wo_b K-split + one all-reduce (needs the K-sliced weights). Other values are for bisect windows.
// pieces measured BIT-IDENTICAL to the PP4 reference on the card, each alone, 3 prompts first-token full logits + 61 teacher-forced positions (c726 windows): 2 (full router), 4 (merged qr / kv / compressor gather), 16 (merged act + shared-act gather). c777: 1 and 8 are exact after the -1 sentinel fix. NOT exact: 32 (wo_b K-split: KL 0.02-0.04, K sum order).
// c777 (window 20261216T084848Z, P31 vs P0): ALL FIVE pieces together are bit-identical on card: ident plain / k3 / k4 / k5 / k3L8 / k5L8 ALL IDENTICAL vs the exact layout, KL-200 top-1 100 %, KL 0.0 (the -1 sentinel fix a58949a cured bit 8). Bit 32 (wo_b K-split) is NOT part of the verified set: slower and not exact.
inline constexpr int kQwenVerified = 1 | 2 | 4 | 8 | 16;
inline int qwen_bits() {
  static const int bits = [] {
    const char *e = std::getenv("XEN_DS41_TP4_QWEN");
    if (!e || !e[0]) return 0;
    if (e[0] == 'm') return std::atoi(e + 1) & 63;  // "m<mask>": explicit piece mask (bisect windows), e.g. m1 = full hc only
    return std::atoi(e) == 1 ? kQwenVerified : 0;   // "1": the verified pieces only
  }();
  return bits;
}
inline bool qwen_layout() { return qwen_bits() != 0; }
// c777: the merged routed-act + shared-act gather (bit 16) carries maxr * topk + maxr rows in ONE collective; its rows are bounded by the proven peer limit (c751: 140)
// and its words (rows x slice padded to a 32-word chunk, per sender) must fit one mailbox region. Shared by the server (startup refusal, region size) and the host test.
inline constexpr int kPeerRowsProven = 140;
// c777: a layer computes (and gathers) the compressor projections only when it has a compressor (ratio != 0) AND owns its kv (kv_owner); the merged qr/kv/comp producer and the compressor consumer use this ONE predicate
inline constexpr bool comp_proj_here(int ratio, bool kv_owner) { return ratio != 0 && kv_owner; }
inline constexpr int kHcMixAll = 24;  // c777: hc mixes of one row (4 streams x 2 + 4x4 comb); the full-fn path (bit 1) computes all of them, the old path mcount = 24 / ranks and gathers to 24
// c777: logit-dump step numbering. Step 0 (the prefill's logits) truncates the file, every later step must be exactly last + 1 (appended); anything else is refused so a dump is never reopened / overwritten.
struct DumpSeq {
  int last = -1;
  bool accept(int k) {
    if (k == 0) {  // the prefill's logits: only as the very first step of a tag; step 0 after any later step is refused (no reopen / overwrite)
      if (last >= 0) return false;
      last = 0;
      return true;
    }
    if (last >= 0 && k == last + 1) { last = k; return true; }
    return false;
  }
};
inline int64_t merged_act_rows(int maxr, int topk) { return static_cast<int64_t>(maxr) * (topk + 1); }
inline int64_t merged_act_region_bytes(int maxr, int topk, int64_t slice_elems_f32) {
  const int64_t padded = (slice_elems_f32 + 31) / 32 * 32;
  return merged_act_rows(maxr, topk) * padded * 4;
}
// c777 audit 1fc1b7d: ONE startup computation of the peer mailbox budget for the largest collective of the selected layout. peer_rows bounds every row-count check of
// the exchange (gather_rows / gather_multi segments), region_bytes bounds one collective's words per sender. The largest collective is, per layout bit:
// plain: max(geom full gather, maxr * topk routed rows); bit 16 (merged act gather): maxr * (topk + 1) rows in ONE collective; bit 32 (all-reduce): maxr rows of hidden fp32.
// Refuses (throws) when any of those row counts exceeds the proven peer limit (c751: 140), so a bigger window can never silently overrun a mailbox.
struct PeerBudget {
  int peer_rows;
  size_t region_bytes;
};
inline PeerBudget peer_budget(int maxr, int topk, int hidden, int64_t moe_inter, int ranks, size_t geom_full_bytes, int qwb) {
  int64_t rows = std::max<int64_t>(8, static_cast<int64_t>(maxr) * topk);
  if (static_cast<int64_t>(maxr) * topk > kPeerRowsProven) throw std::runtime_error("peer exchange: a " + std::to_string(maxr) + "-row window gathers " + std::to_string(static_cast<int64_t>(maxr) * topk) + " routed rows, above the proven peer limit of 140 (c751)");
  size_t region = geom_full_bytes;
  if (qwb & 16) {
    if (merged_act_rows(maxr, topk) > kPeerRowsProven) throw std::runtime_error("peer exchange: the merged act gather of a " + std::to_string(maxr) + "-row window has " + std::to_string(merged_act_rows(maxr, topk)) + " rows, above the proven peer limit of 140 (c751): lower --mtp-k / --lookup-span / XEN_DS41_TP4_PEER_MAXR or turn bit 16 off");
    rows = std::max<int64_t>(rows, merged_act_rows(maxr, topk));
    region = std::max<size_t>(region, static_cast<size_t>(merged_act_region_bytes(maxr, topk, moe_inter / ranks)));
  }
  if (qwb & 32) region = std::max<size_t>(region, static_cast<size_t>(maxr) * static_cast<size_t>((hidden + 31) / 32 * 32) * 4);
  return {static_cast<int>(rows), region};
}
// c726 host helpers shared with the loader and the host model test (the device kernels in peer_flags.hpp implement the same rules)
// int32 payloads travel as value + 1 so -1 (0xFFFFFFFF = the empty pattern of a mailbox word) is never sent as is; the one value that would collide is -2 (-2 + 1 = empty): never an id or a count.
inline uint32_t mail_encode_i32(int32_t v) { return static_cast<uint32_t>(v) + 1u; }
inline int32_t mail_decode_i32(uint32_t w) { return static_cast<int32_t>(w - 1u); }
// the order of the 4-card all-reduce: (p0 + p1) + (p2 + p3), operands by card index
inline float reduce4(float p0, float p1, float p2, float p3) { return (p0 + p1) + (p2 + p3); }
// K (column) slice of a row-major [n][k] matrix: this rank's k / ranks contiguous columns -> [n][k / ranks]
template <class T>
inline void col_slice(const T *src, int64_t n, int64_t k, int rank, int ranks, T *dst) {
  if (ranks < 1 || rank < 0 || rank >= ranks || k % ranks) throw std::invalid_argument("tp4::col_slice: k is not divisible by the ranks");
  const int64_t ks = k / ranks;
  for (int64_t r = 0; r < n; ++r) std::copy(src + r * k + static_cast<int64_t>(rank) * ks, src + r * k + static_cast<int64_t>(rank + 1) * ks, dst + r * ks);
}
inline constexpr bool peer_ranks_ok(int ranks) { return ranks >= 2 && ranks <= 4; }

// ---- transport rule ---------------------------------------------------------------------------------------------------------------
enum class Transport : uint8_t { Host, Peer };

// XEN_P2P_MODE: unset / "" / "host" -> host-staged; "peer" -> peer hook (valid only when all cards share one root complex);
// "topo" is accepted as host-staged here (the B-Line topology-gated peer is not wired into the dense exchange);
// any other value throws rather than silently downgrading.
inline Transport transport_from_env(const char *mode) {
  if (!mode || !*mode || std::strcmp(mode, "host") == 0 || std::strcmp(mode, "topo") == 0) return Transport::Host;
  if (std::strcmp(mode, "peer") == 0) return Transport::Peer;
  throw std::invalid_argument(std::string("XEN_P2P_MODE=") + mode + ": TP4 takes host (default) or peer");
}
inline const char *transport_name(Transport t) { return t == Transport::Peer ? "peer" : "host"; }

inline bool all_same_root_complex(const xenithium::util::PciTopology &topo, int ranks) {
  if (ranks < 2 || topo.n != static_cast<size_t>(ranks)) return false;
  for (int a = 0; a < ranks; ++a)
    for (int b = a + 1; b < ranks; ++b)
      if (!topo.same_root_complex(static_cast<size_t>(a), static_cast<size_t>(b))) return false;
  return true;
}

// Peer exchange is valid only when every pair of cards shares one PCIe root complex. Like the EP4 safety rule, the peer
// hook is also refused until a peer exchange exists in this build (TP4_HAVE_PEER_EXCHANGE): it is never taken silently.
inline void check_peer_allowed(Transport t, bool same_rc, const char *who = "tp4", bool have_peer_exchange = false) {
  if (t != Transport::Peer) return;
  if (!same_rc) throw std::runtime_error(std::string(who) + ": XEN_P2P_MODE=peer needs all cards on ONE PCIe root complex; use XEN_P2P_MODE=host");
  // c721: the caller says whether its build has the peer exchange (tp4_sycl.hpp Exchange::enable_peer); the host test passes nothing and so keeps seeing the refusal
  if (!have_peer_exchange)
    throw std::runtime_error(std::string(who) + ": XEN_P2P_MODE=peer: the cards share a root complex, but the peer exchange is not implemented in this build (use XEN_P2P_MODE=host)");
}

// ---- host-staged gathers (pure host; the device exchange calls the same row mapping) ---------------------------------------------
// slices[r] points at card r's packed [rows][slice_elems] values; dst points at [rows][full_elems] on one card.
// Value r's slice fills columns [r*slice_elems, (r+1)*slice_elems) of every row. Byte copies only: numerics-neutral.
inline void host_gather_rows(const uint8_t *const *slices, uint8_t *dst, int ranks, int64_t rows, int64_t slice_elems, int64_t full_elems,
                             int64_t elem_bytes) {
  if (ranks < 1 || rows < 0 || slice_elems < 0 || full_elems != slice_elems * ranks || elem_bytes < 1)
    throw std::invalid_argument("tp4::host_gather_rows: bad layout");
  const size_t sb = static_cast<size_t>(slice_elems) * static_cast<size_t>(elem_bytes);
  for (int64_t t = 0; t < rows; ++t)
    for (int r = 0; r < ranks; ++r)
      std::memcpy(dst + (static_cast<size_t>(t) * static_cast<size_t>(full_elems) + static_cast<size_t>(r) * static_cast<size_t>(slice_elems)) * static_cast<size_t>(elem_bytes),
                  slices[r] + static_cast<size_t>(t) * sb, sb);
}

// Same, writing the full rows into every card whose bit is set in dst_mask.
inline void host_gather_rows_to(const uint8_t *const *slices, uint8_t *const *dsts, uint32_t dst_mask, int ranks, int64_t rows, int64_t slice_elems,
                                int64_t full_elems, int64_t elem_bytes) {
  for (int d = 0; d < ranks; ++d)
    if (dst_mask & (1u << d)) host_gather_rows(slices, dsts[d], ranks, rows, slice_elems, full_elems, elem_bytes);
}

// Pinned-host exchange block layout: [slice area][full area], both 256-byte aligned. One block per card, reused by every
// exchange: a card's in-order queue makes the next d2h wait until the previous h2d finished reading its block.
struct ExchangeLayout {
  size_t slice_off = 0, full_off = 0, total = 0;
  static size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }
  static ExchangeLayout plan(size_t max_slice_bytes, size_t max_full_bytes) {
    ExchangeLayout l;
    l.slice_off = 0;
    l.full_off = align256(max_slice_bytes);
    l.total = l.full_off + align256(max_full_bytes);
    return l;
  }
  // Check a concrete message fits (throws: a bad shape must not overrun the pinned block).
  void check(size_t slice_bytes, size_t full_bytes) const {
    if (full_off + full_bytes > total || slice_bytes > full_off)
      throw std::invalid_argument("tp4::ExchangeLayout: message exceeds the pinned block plan");
  }
};

// Token-row owner for vocab-split embed/head: row i belongs to card id / (vocab / ranks).
inline int vocab_owner(int32_t id, const Geom &g) {
  if (id < 0 || id >= g.vocab) throw std::out_of_range("tp4: token id outside vocab");
  return id / g.vocab_slice();
}

// Embed gather: tables[r] holds card r's [rows][hidden] staging area in which only rows owned by r are filled
// (at their own row index t); dst[t] gets the row from its owner. bf16 row copies only.
inline void host_gather_embed_rows(const uint8_t *const *tables, uint8_t *dst, const int32_t *ids, int64_t rows, const Geom &g, int64_t elem_bytes = 2) {
  const size_t rb = static_cast<size_t>(g.hidden) * static_cast<size_t>(elem_bytes);
  for (int64_t t = 0; t < rows; ++t) {
    const int owner = vocab_owner(ids[t], g);
    std::memcpy(dst + static_cast<size_t>(t) * rb, tables[owner] + static_cast<size_t>(t) * rb, rb);
  }
}

}  // namespace xenithium::tp4
