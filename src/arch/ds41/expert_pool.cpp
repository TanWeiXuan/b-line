// Xenithium · ds41 runtime: expert pool + per-card hot cache. See expert_pool.hpp. Host code; nothing here opens a device.
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 formats MIT.
#include "expert_pool.hpp"
#include "xf4_v8.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>

namespace xenithium::arch::ds41 {

namespace {
[[noreturn]] void fail(const std::string &w) { throw std::runtime_error("ds41 expert pool: " + w); }
}  // namespace

// ---- slicing -------------------------------------------------------------------------------------------------------------------------
ExpertSlot slice_slot(int hidden, int inter, int tp, ExpertFmt fmt) {
  if (tp < 1 || inter % tp != 0) fail("tp " + std::to_string(tp) + " does not divide inter " + std::to_string(inter));
  return ExpertSlot::make(hidden, inter / tp, fmt);
}

void slice_expert_slot(const uint8_t *full, int hidden, int inter, int tp, int rank, ExpertFmt fmt, uint8_t *out, int v8) {
  if (tp < 1 || rank < 0 || rank >= tp || inter % tp != 0) fail("bad tp / rank / inter");
  const int nc = inter / tp, c0 = rank * nc;
  if (nc % 128 != 0 || hidden % 128 != 0) fail("a slice of inter " + std::to_string(inter) + " / tp " + std::to_string(tp) + " is not a multiple of 128");
  const ExpertSlot F = ExpertSlot::make(hidden, inter, fmt), S = ExpertSlot::make(hidden, nc, fmt);
  std::memset(out, 0, static_cast<size_t>(S.bytes));
  constexpr int64_t kTile = 1024;
  // gate | up codes [hidden/128][2*inter/16][1024]: per k group the gate tiles [c0/16, (c0+nc)/16) then the up tiles of the same range
  {
    const int64_t kg_n = hidden / 128, ntf = 2 * inter / 16, nts = 2 * nc / 16, run = nc / 16;
    for (int64_t kg = 0; kg < kg_n; ++kg) {
      const uint8_t *src = full + F.gu_codes + kg * ntf * kTile;
      uint8_t *dst = out + S.gu_codes + kg * nts * kTile;
      std::memcpy(dst, src + (c0 / 16) * kTile, static_cast<size_t>(run * kTile));
      std::memcpy(dst + run * kTile, src + (inter / 16 + c0 / 16) * kTile, static_cast<size_t>(run * kTile));
    }
  }
  // gate | up scales: int4 fp16 [hidden/128][2*inter]; xf4 e8m0 [hidden/32][2*inter]
  {
    const bool x = fmt == ExpertFmt::xf4;
    const bool r8 = x && xenithium::ds41::xf4_v8::resolve(v8);  // XEN_DS41_XF4_V8: scales re-laid [k/128][n][4]: a column is 4 bytes, a group one row
    const int64_t el = r8 ? 4 : (x ? 1 : 2), rows = (x && !r8) ? hidden / 32 : hidden / 128;
    const uint8_t *src = full + (x ? F.gu_s8 : F.gu_scales);
    uint8_t *dst = out + (x ? S.gu_s8 : S.gu_scales);
    for (int64_t r = 0; r < rows; ++r) {
      std::memcpy(dst + r * 2 * nc * el, src + (r * 2 * inter + c0) * el, static_cast<size_t>(nc * el));
      std::memcpy(dst + (r * 2 * nc + nc) * el, src + (r * 2 * inter + inter + c0) * el, static_cast<size_t>(nc * el));
    }
  }
  // down codes [inter/128][hidden/16][1024]: k groups [c0/128, (c0+nc)/128), contiguous
  {
    const int64_t row = static_cast<int64_t>(hidden / 16) * kTile;
    std::memcpy(out + S.dn_codes, full + F.dn_codes + (c0 / 128) * row, static_cast<size_t>((nc / 128) * row));
  }
  // down scales: int4 fp16 [inter/128][hidden]; xf4 e8m0 [inter/32][hidden]: k rows of the same range
  {
    const bool x = fmt == ExpertFmt::xf4;
    const bool r8 = x && xenithium::ds41::xf4_v8::resolve(v8);
    const int64_t el = r8 ? 4 : (x ? 1 : 2), per = (x && !r8) ? 32 : 128;
    std::memcpy(out + (x ? S.dn_s8 : S.dn_scales), full + (x ? F.dn_s8 : F.dn_scales) + (c0 / per) * hidden * el, static_cast<size_t>((nc / per) * hidden * el));
  }
}

// ---- c554: exact TP slices (gate/up by columns, down by OUTPUT columns) -----------------------------------------------------------------
namespace {
constexpr int64_t xup256(int64_t v) { return (v + 255) / 256 * 256; }
void xtp_check(int hidden, int inter, int tp) {
  if (tp < 1 || inter % tp != 0 || hidden % tp != 0) fail("xtp " + std::to_string(tp) + " does not divide inter " + std::to_string(inter) + " and hidden " + std::to_string(hidden));
  if ((inter / tp) % 16 != 0 || (hidden / tp) % 16 != 0 || hidden % 128 != 0 || inter % 128 != 0)
    fail("xtp " + std::to_string(tp) + ": the slices inter/tp and hidden/tp must be multiples of 16 (one tile)");
}
}  // namespace

ExpertSlot xtp_slot(int hidden, int inter, int tp, ExpertFmt fmt) {
  xtp_check(hidden, inter, tp);
  const int64_t nc = inter / tp, hc = hidden / tp;
  ExpertSlot s;
  const int64_t gu_c = static_cast<int64_t>(hidden) * nc;                    // k = hidden, n = 2 * nc: k * n / 2
  const int64_t dn_c = static_cast<int64_t>(inter) * hc / 2;                 // k = inter, n = hc
  if (fmt == ExpertFmt::xf4) {
    const int64_t gu_e = static_cast<int64_t>(hidden / 32) * 2 * nc, dn_e = static_cast<int64_t>(inter / 32) * hc;  // V8 re-layout: same bytes
    s.gu_codes = 0;
    s.gu_s8 = xup256(gu_c);
    s.dn_codes = s.gu_s8 + xup256(gu_e);
    s.dn_s8 = s.dn_codes + xup256(dn_c);
    s.bytes = s.dn_s8 + xup256(dn_e);
    return s;
  }
  const int64_t gu_s = static_cast<int64_t>(hidden / 128) * 2 * nc * 2, dn_s = static_cast<int64_t>(inter / 128) * hc * 2;
  s.gu_codes = 0;
  s.gu_scales = xup256(gu_c);
  s.dn_codes = s.gu_scales + xup256(gu_s);
  s.dn_scales = s.dn_codes + xup256(dn_c);
  s.bytes = s.dn_scales + xup256(dn_s);
  return s;
}

void xtp_slice_expert_slot(const uint8_t *full, int hidden, int inter, int tp, int rank, ExpertFmt fmt, uint8_t *out, int v8) {
  xtp_check(hidden, inter, tp);
  if (rank < 0 || rank >= tp) fail("xtp rank outside 0 .. tp - 1");
  const int64_t nc = inter / tp, c0 = static_cast<int64_t>(rank) * nc, hc = hidden / tp, h0 = static_cast<int64_t>(rank) * hc;
  const ExpertSlot F = ExpertSlot::make(hidden, inter, fmt), S = xtp_slot(hidden, inter, tp, fmt);
  std::memset(out, 0, static_cast<size_t>(S.bytes));
  constexpr int64_t kTile = 1024;
  const bool x = fmt == ExpertFmt::xf4;
  const bool r8 = x && xenithium::ds41::xf4_v8::resolve(v8);  // scales re-laid [k/128][n][4]: a column is 4 bytes, a 128-k group one row
  const int64_t el = r8 ? 4 : (x ? 1 : 2);
  // gate | up codes [hidden/128][2*inter/16][1024] -> [hidden/128][2*nc/16][1024]: per k group the gate tiles of [c0, c0 + nc), then the up tiles
  {
    const int64_t kg_n = hidden / 128, ntf = 2 * static_cast<int64_t>(inter) / 16, nts = 2 * nc / 16, run = nc / 16;
    for (int64_t kg = 0; kg < kg_n; ++kg) {
      const uint8_t *src = full + F.gu_codes + kg * ntf * kTile;
      uint8_t *dst = out + S.gu_codes + kg * nts * kTile;
      std::memcpy(dst, src + (c0 / 16) * kTile, static_cast<size_t>(run * kTile));
      std::memcpy(dst + run * kTile, src + (inter / 16 + c0 / 16) * kTile, static_cast<size_t>(run * kTile));
    }
  }
  // gate | up scales: rows of 2 * inter columns -> rows of 2 * nc (gate part, then up part)
  {
    const int64_t rows = (x && !r8) ? hidden / 32 : hidden / 128;
    const uint8_t *src = full + (x ? F.gu_s8 : F.gu_scales);
    uint8_t *dst = out + (x ? S.gu_s8 : S.gu_scales);
    for (int64_t r = 0; r < rows; ++r) {
      std::memcpy(dst + r * 2 * nc * el, src + (r * 2 * inter + c0) * el, static_cast<size_t>(nc * el));
      std::memcpy(dst + (r * 2 * nc + nc) * el, src + (r * 2 * inter + inter + c0) * el, static_cast<size_t>(nc * el));
    }
  }
  // down codes [inter/128][hidden/16][1024] -> [inter/128][hc/16][1024]: per k group the tiles of the output columns [h0, h0 + hc)
  {
    const int64_t kg_n = inter / 128, ntf = hidden / 16, nts = hc / 16;
    for (int64_t kg = 0; kg < kg_n; ++kg)
      std::memcpy(out + S.dn_codes + kg * nts * kTile, full + F.dn_codes + (kg * ntf + h0 / 16) * kTile, static_cast<size_t>(nts * kTile));
  }
  // down scales: rows of hidden columns -> rows of hc columns [h0, h0 + hc)
  {
    const int64_t rows = (x && !r8) ? inter / 32 : inter / 128;
    const uint8_t *src = full + (x ? F.dn_s8 : F.dn_scales);
    uint8_t *dst = out + (x ? S.dn_s8 : S.dn_scales);
    for (int64_t r = 0; r < rows; ++r) std::memcpy(dst + r * hc * el, src + (r * hidden + h0) * el, static_cast<size_t>(hc * el));
  }
}

void SlicingSource::fill_slice(int layer, int expert, int rank, uint8_t *out) {
  thread_local std::vector<uint8_t> full;
  full.assign(static_cast<size_t>(ExpertSlot::make(h_, i_, fmt_).bytes), 0);
  full_(layer, expert, full.data());
  slice_expert_slot(full.data(), h_, i_, tp_, rank, fmt_, out);
}

void SlicingSource::fill_all(int layer, int expert, int tp, uint8_t *const *outs) {
  if (tp != tp_) fail("SlicingSource: tp mismatch");
  thread_local std::vector<uint8_t> full;
  full.assign(static_cast<size_t>(ExpertSlot::make(h_, i_, fmt_).bytes), 0);
  full_(layer, expert, full.data());
  for (int r = 0; r < tp; ++r) slice_expert_slot(full.data(), h_, i_, tp_, r, fmt_, outs[r]);
}

namespace {
class StoreSource final : public ExpertSource {
 public:
  StoreSource(const Store &s, int tp, ExpertFmt fmt, bool sha, int xtp = 0, int xrank = 0) : s_(s), tp_(tp), fmt_(fmt), sha_(sha), xtp_(xtp), xrank_(xrank) {}
  void fill_slice(int layer, int expert, int rank, uint8_t *out) override {
    std::vector<uint8_t> full;
    build(layer, expert, full);
    const auto &c = s_.config();
    if (xtp_ > 0) {  // c554: one exact-TP rank, stored as the pool's only rank
      if (rank != 0) fail("xtp store source: the pool holds one rank (0)");
      xtp_slice_expert_slot(full.data(), c.hidden, c.moe_inter, xtp_, xrank_, fmt_, out);
      return;
    }
    slice_expert_slot(full.data(), c.hidden, c.moe_inter, tp_, rank, fmt_, out);
  }
  void fill_all(int layer, int expert, int tp, uint8_t *const *outs) override {
    if (tp != tp_) fail("store source: tp mismatch");
    std::vector<uint8_t> full;
    build(layer, expert, full);
    const auto &c = s_.config();
    if (xtp_ > 0) {
      if (tp != 1) fail("xtp store source: the pool holds one rank (tp 1)");
      xtp_slice_expert_slot(full.data(), c.hidden, c.moe_inter, xtp_, xrank_, fmt_, outs[0]);
      return;
    }
    for (int r = 0; r < tp; ++r) slice_expert_slot(full.data(), c.hidden, c.moe_inter, tp_, r, fmt_, outs[r]);
  }

 private:
  void build(int layer, int expert, std::vector<uint8_t> &full) {
    const auto &c = s_.config();
    const ExpertSlot slot = ExpertSlot::make(c.hidden, c.moe_inter, fmt_);
    full.assign(static_cast<size_t>(slot.bytes), 0);
    HostAllocator host;
    LoadOptions lo;
    lo.verify_sha = sha_;
    Loader L(s_, host, lo);
    if (fmt_ == ExpertFmt::xf4) {
      const ExpertBlobXF4 eb = L.load_expert_xf4(layer, expert);
      repack_expert_xf4(eb.gate, eb.up, eb.down, c.hidden, c.moe_inter, slot, full.data());
    } else {
      const ExpertBlob eb = L.load_expert(layer, expert);
      repack_expert(eb.gate, eb.up, eb.down, c.hidden, c.moe_inter, slot, full.data());
    }
  }
  const Store &s_;
  int tp_;
  ExpertFmt fmt_;
  bool sha_;
  int xtp_ = 0, xrank_ = 0;  // c554
};
}  // namespace

std::unique_ptr<ExpertSource> make_store_source(const Store &store, int tp, ExpertFmt fmt, bool verify_sha) {
  return std::make_unique<StoreSource>(store, tp, fmt, verify_sha);
}
std::unique_ptr<ExpertSource> make_store_source_xtp(const Store &store, int xtp, int xrank, ExpertFmt fmt, bool verify_sha) {
  if (xtp < 1 || xrank < 0 || xrank >= xtp) fail("make_store_source_xtp: bad xtp / rank");
  return std::make_unique<StoreSource>(store, 1, fmt, verify_sha, xtp, xrank);
}

// ---- pool ----------------------------------------------------------------------------------------------------------------------------
ExpertPool::ExpertPool(DeviceAllocator &host, const PoolOptions &o) : host_(host), o_(o) {
  if (o.hidden <= 0 || o.inter <= 0 || o.tp < 1) fail("bad options");
  slice_ = o.slot.bytes > 0 ? o.slot : slice_slot(o.hidden, o.inter, o.tp, o.fmt);  // c554: an explicit slot layout (xtp_slot)
}

const ExpertPool::LayerPool &ExpertPool::lp(int layer) const {
  auto it = layers_.find(layer);
  if (it == layers_.end()) fail("layer " + std::to_string(layer) + " is not in the pool");
  return it->second;
}

void ExpertPool::add_layer(int layer, int n_experts, ExpertSource &src, const std::function<bool(int)> &keep) {
  if (layers_.count(layer)) fail("layer " + std::to_string(layer) + " added twice");
  LayerPool L;
  L.n = n_experts;
  L.index.assign(static_cast<size_t>(n_experts), -1);
  std::vector<int> cold;
  for (int e = 0; e < n_experts; ++e)
    if (!keep || keep(e)) {
      L.index[static_cast<size_t>(e)] = static_cast<int>(cold.size());
      cold.push_back(e);
    }
  L.count = static_cast<int64_t>(cold.size());
  L.per_blob = static_cast<int>(std::max<int64_t>(1, o_.blob_bytes / slice_.bytes));
  L.blobs.resize(static_cast<size_t>(o_.tp));
  for (int r = 0; r < o_.tp; ++r) {
    for (int64_t done = 0; done < L.count; done += L.per_blob) {
      const size_t bytes = static_cast<size_t>(std::min<int64_t>(L.per_blob, L.count - done)) * static_cast<size_t>(slice_.bytes);
      L.blobs[static_cast<size_t>(r)].emplace_back(&host_, host_.alloc(bytes, 256), bytes);
    }
  }
  auto ptr = [&](int r, int64_t i) {
    return static_cast<uint8_t *>(L.blobs[static_cast<size_t>(r)][static_cast<size_t>(i / L.per_blob)].data()) + (i % L.per_blob) * slice_.bytes;
  };
  std::atomic<int64_t> next{0};
  std::mutex mu;
  std::exception_ptr err;
  const bool direct = host_.host_visible();
  auto worker = [&] {
    try {
      std::vector<std::vector<uint8_t>> stage(static_cast<size_t>(o_.tp));
      std::vector<uint8_t *> outs(static_cast<size_t>(o_.tp));
      for (;;) {
        const int64_t i = next.fetch_add(1);
        if (i >= L.count) break;
        for (int r = 0; r < o_.tp; ++r) {
          if (direct) outs[static_cast<size_t>(r)] = ptr(r, i);
          else {
            stage[static_cast<size_t>(r)].assign(static_cast<size_t>(slice_.bytes), 0);
            outs[static_cast<size_t>(r)] = stage[static_cast<size_t>(r)].data();
          }
        }
        src.fill_all(layer, cold[static_cast<size_t>(i)], o_.tp, outs.data());
        if (!direct) {
          std::lock_guard<std::mutex> g(mu);
          for (int r = 0; r < o_.tp; ++r) host_.copy_in(ptr(r, i), outs[static_cast<size_t>(r)], static_cast<size_t>(slice_.bytes));
        }
      }
    } catch (...) {
      std::lock_guard<std::mutex> g(mu);
      if (!err) err = std::current_exception();
      next.store(L.count);
    }
  };
  const int nthreads = std::max(1, std::min<int>({o_.threads, 16, static_cast<int>(std::max<int64_t>(1, L.count))}));
  std::vector<std::thread> th;
  for (int t = 1; t < nthreads; ++t) th.emplace_back(worker);
  worker();
  for (std::thread &t : th) t.join();
  if (err) std::rethrow_exception(err);
  layers_.emplace(layer, std::move(L));
}

// ---- c537: the lazy pool (m3 stream loader) ------------------------------------------------------------------------------------------
void ExpertPool::add_layer_lazy(int layer, int n_experts) {
  if (layers_.count(layer)) fail("layer " + std::to_string(layer) + " added twice");
  if (n_experts < 1) fail("a lazy layer needs at least one expert");
  LayerPool L;
  L.n = n_experts;
  L.lazy = true;
  L.index.assign(static_cast<size_t>(n_experts), -1);
  L.at.assign(static_cast<size_t>(o_.tp), std::vector<uint8_t *>(static_cast<size_t>(n_experts), nullptr));
  L.ls.assign(static_cast<size_t>(n_experts), -1);
  layers_.emplace(layer, std::move(L));
}

bool ExpertPool::lazy(int layer) const { return lp(layer).lazy; }

uint8_t *ExpertPool::carve() {
  const int64_t per = std::max<int64_t>(1, o_.blob_bytes / slice_.bytes);
  if (lazy_blobs_.empty() || lazy_used_ >= per) {
    const size_t bytes = static_cast<size_t>(per) * static_cast<size_t>(slice_.bytes);
    lazy_blobs_.emplace_back(&host_, host_.alloc(bytes, 256), bytes);
    lazy_used_ = 0;
  }
  return static_cast<uint8_t *>(lazy_blobs_.back().data()) + (lazy_used_++) * slice_.bytes;
}

int ExpertPool::ensure(int layer, const int *picks, int n, ExpertSource &src) {
  auto it = layers_.find(layer);
  if (it == layers_.end()) fail("layer " + std::to_string(layer) + " is not in the pool");
  LayerPool &L = it->second;
  if (!L.lazy) fail("ensure() on layer " + std::to_string(layer) + ", which is not lazy");
  std::vector<int> miss;
  std::vector<char> seen(static_cast<size_t>(L.n), 0);
  ++lstamp_;
  for (int j = 0; j < n; ++j) {
    const int e = picks[j];
    if (e < 0) continue;
    if (e >= L.n) fail("pick " + std::to_string(e) + " outside the " + std::to_string(L.n) + " experts of layer " + std::to_string(layer));
    if (seen[static_cast<size_t>(e)]) continue;
    seen[static_cast<size_t>(e)] = 1;
    if (L.at[0][static_cast<size_t>(e)]) {
      lslots_[static_cast<size_t>(L.ls[static_cast<size_t>(e)])].stamp = lstamp_;  // a hit: this call uses it, it may not be evicted now
      continue;
    }
    miss.push_back(e);
  }
  if (miss.empty()) return 0;
  const int64_t per = static_cast<int64_t>(o_.tp) * slice_.bytes;  // bytes of one expert (all ranks)
  // how many slot sets this call can get without evicting: unowned ones, then fresh carves under the cap
  const int64_t fresh = o_.cap_bytes > 0 ? std::max<int64_t>(0, (o_.cap_bytes - lazy_bytes_) / per) : static_cast<int64_t>(miss.size());
  const int64_t short_by = static_cast<int64_t>(miss.size()) - static_cast<int64_t>(lfree_.size()) - fresh;
  std::vector<int64_t> victims;
  if (short_by > 0) {
    if (!o_.evict) throw PoolFull(layer, static_cast<int64_t>(miss.size()) * per, lazy_bytes_, o_.cap_bytes);
    std::vector<int64_t> cand;  // owned slot sets this call did not touch, oldest first
    for (size_t k = 0; k < lslots_.size(); ++k)
      if (lslots_[k].layer >= 0 && lslots_[k].stamp < lstamp_) cand.push_back(static_cast<int64_t>(k));
    if (static_cast<int64_t>(cand.size()) < short_by) throw PoolFull(layer, static_cast<int64_t>(miss.size()) * per, lazy_bytes_, o_.cap_bytes);
    std::partial_sort(cand.begin(), cand.begin() + short_by, cand.end(), [&](int64_t a, int64_t b) {
      return lslots_[static_cast<size_t>(a)].stamp != lslots_[static_cast<size_t>(b)].stamp ? lslots_[static_cast<size_t>(a)].stamp < lslots_[static_cast<size_t>(b)].stamp : a < b;
    });
    victims.assign(cand.begin(), cand.begin() + short_by);
  }
  // every slot set first (one thread): unowned, then evicted (unpublished now), then carved; fill in parallel after
  std::vector<int64_t> sets;
  while (!lfree_.empty() && sets.size() < miss.size()) {
    sets.push_back(lfree_.back());
    lfree_.pop_back();
  }
  for (int64_t k : victims) {
    LazySlot &v = lslots_[static_cast<size_t>(k)];
    LayerPool &VL = layers_.at(v.layer);
    for (int r = 0; r < o_.tp; ++r) VL.at[static_cast<size_t>(r)][static_cast<size_t>(v.expert)] = nullptr;
    VL.ls[static_cast<size_t>(v.expert)] = -1;
    VL.index[static_cast<size_t>(v.expert)] = -1;
    --VL.count;
    v.layer = v.expert = -1;
    ++lazy_evicted_;
    sets.push_back(k);
  }
  while (sets.size() < miss.size()) {
    LazySlot ls;
    for (int r = 0; r < o_.tp; ++r) ls.p.push_back(carve());
    lazy_bytes_ += per;
    lslots_.push_back(std::move(ls));
    sets.push_back(static_cast<int64_t>(lslots_.size()) - 1);
  }
  std::vector<std::vector<uint8_t *>> outs(miss.size());
  for (size_t i = 0; i < miss.size(); ++i) outs[i] = lslots_[static_cast<size_t>(sets[i])].p;
  std::atomic<size_t> next{0};
  std::mutex mu;
  std::exception_ptr err;
  const bool direct = host_.host_visible();
  auto worker = [&] {
    try {
      std::vector<std::vector<uint8_t>> stage(static_cast<size_t>(o_.tp));
      std::vector<uint8_t *> dst(static_cast<size_t>(o_.tp));
      for (;;) {
        const size_t i = next.fetch_add(1);
        if (i >= miss.size()) break;
        for (int r = 0; r < o_.tp; ++r) {
          if (direct) dst[static_cast<size_t>(r)] = outs[i][static_cast<size_t>(r)];
          else {
            stage[static_cast<size_t>(r)].assign(static_cast<size_t>(slice_.bytes), 0);
            dst[static_cast<size_t>(r)] = stage[static_cast<size_t>(r)].data();
          }
        }
        src.fill_all(layer, miss[i], o_.tp, dst.data());
        if (!direct) {
          std::lock_guard<std::mutex> g(mu);
          for (int r = 0; r < o_.tp; ++r) host_.copy_in(outs[i][static_cast<size_t>(r)], dst[static_cast<size_t>(r)], static_cast<size_t>(slice_.bytes));
        }
      }
    } catch (...) {
      std::lock_guard<std::mutex> g(mu);
      if (!err) err = std::current_exception();
      next.store(miss.size());
    }
  };
  const int nthreads = std::max(1, std::min<int>({o_.threads, 16, static_cast<int>(miss.size())}));
  std::vector<std::thread> th;
  for (int t = 1; t < nthreads; ++t) th.emplace_back(worker);
  worker();
  for (std::thread &t : th) t.join();
  if (err) {  // nothing of this call is published; its slot sets go back unowned
    for (int64_t k : sets) lfree_.push_back(k);
    std::rethrow_exception(err);
  }
  for (size_t i = 0; i < miss.size(); ++i) {
    const int e = miss[i];
    for (int r = 0; r < o_.tp; ++r) L.at[static_cast<size_t>(r)][static_cast<size_t>(e)] = outs[i][static_cast<size_t>(r)];
    L.index[static_cast<size_t>(e)] = static_cast<int>(L.count++);
    L.ls[static_cast<size_t>(e)] = sets[i];
    LazySlot &ls = lslots_[static_cast<size_t>(sets[i])];
    ls.layer = layer, ls.expert = e, ls.stamp = lstamp_;
  }
  return static_cast<int>(miss.size());
}

bool ExpertPool::has(int layer, int expert) const {
  auto it = layers_.find(layer);
  if (it == layers_.end() || expert < 0 || expert >= it->second.n) return false;
  if (it->second.lazy) return it->second.at[0][static_cast<size_t>(expert)] != nullptr;
  return it->second.index[static_cast<size_t>(expert)] >= 0;
}
int ExpertPool::n_experts(int layer) const { return lp(layer).n; }
int64_t ExpertPool::pooled(int layer) const { return lp(layer).count; }
int64_t ExpertPool::pooled_total() const {
  int64_t t = 0;
  for (const auto &kv : layers_) t += kv.second.count;
  return t;
}
int64_t ExpertPool::bytes() const { return pooled_total() * slice_.bytes * o_.tp; }
const uint8_t *ExpertPool::slot(int layer, int expert, int rank) const {
  if (!has(layer, expert) || rank < 0 || rank >= o_.tp) return nullptr;
  const LayerPool &L = lp(layer);
  if (L.lazy) return L.at[static_cast<size_t>(rank)][static_cast<size_t>(expert)];
  const int64_t i = L.index[static_cast<size_t>(expert)];
  return static_cast<const uint8_t *>(L.blobs[static_cast<size_t>(rank)][static_cast<size_t>(i / L.per_blob)].data()) + (i % L.per_blob) * slice_.bytes;
}
uint8_t *ExpertPool::mutable_slot(int layer, int expert, int rank) { return const_cast<uint8_t *>(slot(layer, expert, rank)); }

// ---- hot cache -----------------------------------------------------------------------------------------------------------------------
HotCache::HotCache(DeviceAllocator &card, const ExpertPool &pool, const std::vector<int> &layers, const CacheOptions &o)
    : card_(card), pool_(pool), o_(o), slot_(pool.slice()), layers_(layers) {
  if (o.slots < 1) fail("cache needs at least one slot");
  if (o.rank < 0 || o.rank >= pool.options().tp) fail("cache rank outside the pool's tp");
  const size_t bytes = static_cast<size_t>(o.slots) * static_cast<size_t>(slot_.bytes);
  per_piece_ = std::max<int64_t>(1, o.slab_piece_bytes / slot_.bytes);
  for (int64_t done = 0; done < o.slots; done += per_piece_) {  // c537: pieces, not one allocation
    const size_t pb = static_cast<size_t>(std::min<int64_t>(per_piece_, o.slots - done)) * static_cast<size_t>(slot_.bytes);
    slab_.emplace_back(&card_, card_.alloc(pb, 256), pb);
  }
  (void)bytes;
  owner_.assign(static_cast<size_t>(o.slots), ExpertKey{-1, -1});
  last_use_.assign(static_cast<size_t>(o.slots), 0);
  is_pinned_slot_.assign(static_cast<size_t>(o.slots), 0);
  pending_slot_.assign(static_cast<size_t>(o.slots), 0);
}

HotCache::LayerTbl &HotCache::tbl(int layer) {
  auto it = tbls_.find(layer);
  if (it != tbls_.end()) return it->second;
  if (std::find(layers_.begin(), layers_.end(), layer) == layers_.end()) fail("layer " + std::to_string(layer) + " is not a layer of this cache");
  LayerTbl T;
  T.n = pool_.n_experts(layer);
  const size_t n = static_cast<size_t>(T.n);
  T.host.assign(4 * n, nullptr);
  const bool x = pool_.options().fmt == ExpertFmt::xf4;
  for (int e = 0; e < T.n; ++e) {
    const uint8_t *p = pool_.has(layer, e) ? pool_.slot(layer, e, o_.rank) : nullptr;
    if (!p) continue;  // a pinned expert: set when it is loaded
    uint8_t *b = const_cast<uint8_t *>(p);
    const size_t i = static_cast<size_t>(e);
    if (!x) {
      T.host[0 * n + i] = b + slot_.gu_codes, T.host[1 * n + i] = b + slot_.gu_scales, T.host[2 * n + i] = b + slot_.dn_codes, T.host[3 * n + i] = b + slot_.dn_scales;
    } else {
      T.host[0 * n + i] = b + slot_.gu_codes, T.host[1 * n + i] = b + slot_.dn_codes, T.host[2 * n + i] = b + slot_.gu_s8, T.host[3 * n + i] = b + slot_.dn_s8;
    }
  }
  const size_t tb = 4 * n * sizeof(void *);
  T.dev = Buffer(&card_, card_.alloc(tb, 256), tb);
  auto arr = [&](int a) { return reinterpret_cast<uint8_t *const *>(static_cast<uint8_t *>(T.dev.data()) + static_cast<size_t>(a) * n * sizeof(void *)); };
  if (!x) {
    T.ptrs.gu_codes = arr(0);
    T.ptrs.gu_scales = reinterpret_cast<const uint16_t *const *>(arr(1));
    T.ptrs.dn_codes = arr(2);
    T.ptrs.dn_scales = reinterpret_cast<const uint16_t *const *>(arr(3));
  } else {
    T.ptrs.gu_codes = arr(0);
    T.ptrs.dn_codes = arr(1);
    T.ptrs.gu_s8 = arr(2);
    T.ptrs.dn_s8 = arr(3);
  }
  return tbls_.emplace(layer, std::move(T)).first->second;
}
const HotCache::LayerTbl &HotCache::tbl(int layer) const {
  auto it = tbls_.find(layer);
  if (it == tbls_.end()) fail("table of layer " + std::to_string(layer) + " not built (prepare or pin first)");
  return it->second;
}

void HotCache::set_entry(int layer, int expert, const uint8_t *base) {
  LayerTbl &T = tbl(layer);
  const size_t n = static_cast<size_t>(T.n), i = static_cast<size_t>(expert);
  uint8_t *b = const_cast<uint8_t *>(base);
  const bool x = pool_.options().fmt == ExpertFmt::xf4;
  if (!b) {
    for (int a = 0; a < 4; ++a) T.host[static_cast<size_t>(a) * n + i] = nullptr;
  } else if (!x) {
    T.host[0 * n + i] = b + slot_.gu_codes, T.host[1 * n + i] = b + slot_.gu_scales, T.host[2 * n + i] = b + slot_.dn_codes, T.host[3 * n + i] = b + slot_.dn_scales;
  } else {
    T.host[0 * n + i] = b + slot_.gu_codes, T.host[1 * n + i] = b + slot_.dn_codes, T.host[2 * n + i] = b + slot_.gu_s8, T.host[3 * n + i] = b + slot_.dn_s8;
  }
  T.dirty = true;
}

void HotCache::sync(int layer) {
  LayerTbl &T = tbl(layer);
  if (!T.dirty) return;
  if (o_.upload_tables) card_.copy_in(T.dev.data(), T.host.data(), T.host.size() * sizeof(void *));
  T.dirty = false;
}

void HotCache::pin(ExpertSource &src, const std::vector<ExpertKey> &keys) {
  std::vector<uint8_t> stage(static_cast<size_t>(slot_.bytes));
  {  // all or nothing: check every key and the free slots before anything is loaded
    std::set<ExpertKey> need;
    for (const ExpertKey &k : keys) {
      if (pinned_.count(k)) continue;
      if (res_.count(k)) fail("pin: already resident");
      if (k.expert < 0 || k.expert >= tbl(k.layer).n) fail("pin: expert outside the layer");
      need.insert(k);
    }
    int64_t free_slots = 0;
    for (int64_t i = 0; i < o_.slots; ++i) free_slots += owner_[static_cast<size_t>(i)].layer < 0 && !pending_slot_[static_cast<size_t>(i)];
    if (static_cast<int64_t>(need.size()) > free_slots) fail("pin: " + std::to_string(need.size()) + " experts need slots, " + std::to_string(free_slots) + " free (slots " + std::to_string(o_.slots) + ")");
  }
  for (const ExpertKey &k : keys) {
    if (pinned_.count(k)) continue;
    int64_t s = -1;
    for (int64_t i = 0; i < o_.slots; ++i)
      if (owner_[static_cast<size_t>(i)].layer < 0 && !pending_slot_[static_cast<size_t>(i)]) { s = i; break; }
    if (s < 0) fail("pin: no free slot (slots " + std::to_string(o_.slots) + ")");
    LayerTbl &T = tbl(k.layer);
    if (k.expert < 0 || k.expert >= T.n) fail("pin: expert outside the layer");
    if (res_.count(k)) fail("pin: already resident");
    std::fill(stage.begin(), stage.end(), 0);
    src.fill_slice(k.layer, k.expert, o_.rank, stage.data());
    uint8_t *dst = slot_addr(s);
    card_.copy_in(dst, stage.data(), static_cast<size_t>(slot_.bytes));
    res_[k] = s, pinned_[k] = s, owner_[static_cast<size_t>(s)] = k, is_pinned_slot_[static_cast<size_t>(s)] = 1;
    set_entry(k.layer, k.expert, dst);
    ++total_.pinned_loads;
  }
}

int64_t HotCache::take_slot(int, int64_t stamp, bool &evicted) {
  evicted = false;
  int64_t best = -1;
  for (int64_t i = 0; i < o_.slots; ++i) {
    if (pending_slot_[static_cast<size_t>(i)]) continue;  // c542: an asynchronous promotion is copying into it
    if (owner_[static_cast<size_t>(i)].layer < 0) return i;  // free
    if (is_pinned_slot_[static_cast<size_t>(i)] || last_use_[static_cast<size_t>(i)] >= stamp) continue;  // pinned, or picked by this very call
    if (best < 0 || last_use_[static_cast<size_t>(i)] < last_use_[static_cast<size_t>(best)]) best = i;
  }
  evicted = best >= 0;
  return best;
}

int64_t HotCache::free_slots() const {
  int64_t n = 0;
  for (int64_t i = 0; i < o_.slots; ++i)
    if (owner_[static_cast<size_t>(i)].layer < 0 && !pending_slot_[static_cast<size_t>(i)]) ++n;
  return n;
}

FetchStats HotCache::prepare(int layer, const int *picks, int n) {
  FetchStats st;
  st.calls = 1;
  LayerTbl &T = tbl(layer);
  ++stamp_;
  std::vector<char> seen(static_cast<size_t>(T.n), 0);
  for (int j = 0; j < n; ++j) {
    const int e = picks[j];
    if (e < 0) continue;
    if (e >= T.n) fail("pick " + std::to_string(e) + " outside the layer's experts");
    if (seen[static_cast<size_t>(e)]) continue;
    seen[static_cast<size_t>(e)] = 1;
    const ExpertKey k{layer, e};
    auto it = res_.find(k);
    if (it != res_.end()) {
      ++st.hits;
      last_use_[static_cast<size_t>(it->second)] = stamp_;
      continue;
    }
    ++st.misses;
    if (!pool_.has(layer, e)) fail("expert (" + std::to_string(layer) + ", " + std::to_string(e) + ") is neither resident nor pooled (a pinned expert was not loaded)");
    bool evicted = false;
    const int64_t s = take_slot(layer, stamp_, evicted);
    if (s < 0) {  // nothing can be freed this step
      if (o_.forbid_in_place) throw InPlaceForbidden(layer, e, free_slots(), o_.slots);  // no host-RAM read: the runner maps this to exit code 4
      ++st.in_place;  // the kernels read the pooled copy in place
      set_entry(layer, e, pool_.slot(layer, e, o_.rank));  // c537: a lazily pooled expert has no entry yet (an eager one already points there: same value)
      continue;
    }
    if (evicted) {
      const ExpertKey old = owner_[static_cast<size_t>(s)];
      res_.erase(old);
      {
        const uint8_t *p = pool_.has(old.layer, old.expert) ? pool_.slot(old.layer, old.expert, o_.rank) : nullptr;
        set_entry(old.layer, old.expert, p);
      }
      ++st.evictions;
    }
    uint8_t *dst = slot_addr(s);
    card_.copy_in(dst, pool_.slot(layer, e, o_.rank), static_cast<size_t>(slot_.bytes));
    st.fetched_bytes += slot_.bytes;
    res_[k] = s, owner_[static_cast<size_t>(s)] = k, last_use_[static_cast<size_t>(s)] = stamp_;
    set_entry(layer, e, dst);
  }
  sync(layer);
  total_.add(st);
  return st;
}

const ExpertPtrs &HotCache::table(int layer) const { return tbl(layer).ptrs; }

// ---- c542: asynchronous promotion (see expert_pool.hpp) --------------------------------------------------------------------------------
uint8_t *HotCache::begin_promote(int layer, int expert) {
  const ExpertKey k{layer, expert};
  if (res_.count(k) || pending_.count(k)) return nullptr;
  LayerTbl &T = tbl(layer);
  if (expert < 0 || expert >= T.n || !pool_.has(layer, expert)) return nullptr;
  bool evicted = false;
  const int64_t s = take_slot(layer, stamp_, evicted);  // never a slot the current call (stamp_) picked, never a pinned or pending one
  if (s < 0) return nullptr;
  if (evicted) {
    const ExpertKey old = owner_[static_cast<size_t>(s)];
    res_.erase(old);
    set_entry(old.layer, old.expert, pool_.has(old.layer, old.expert) ? pool_.slot(old.layer, old.expert, o_.rank) : nullptr);
    ++total_.evictions;
  }
  owner_[static_cast<size_t>(s)] = ExpertKey{-1, -1};
  pending_slot_[static_cast<size_t>(s)] = 1;
  pending_[k] = s;
  return slot_addr(s);
}

void HotCache::finish_promote(int layer, int expert) {
  const ExpertKey k{layer, expert};
  auto it = pending_.find(k);
  if (it == pending_.end()) fail("finish_promote: (" + std::to_string(layer) + ", " + std::to_string(expert) + ") is not pending");
  const int64_t s = it->second;
  pending_.erase(it);
  pending_slot_[static_cast<size_t>(s)] = 0;
  if (res_.count(k)) return;  // it became resident another way meanwhile: the slot stays free
  res_[k] = s, owner_[static_cast<size_t>(s)] = k, last_use_[static_cast<size_t>(s)] = stamp_;
  set_entry(layer, expert, slot_addr(s));
  total_.fetched_bytes += slot_.bytes;
  ++promoted_;
}

const uint8_t *HotCache::slot_ptr(int layer, int expert) const {
  auto it = res_.find({layer, expert});
  if (it != res_.end()) return slot_addr(it->second);
  return pool_.has(layer, expert) ? pool_.slot(layer, expert, o_.rank) : nullptr;
}
bool HotCache::resident(int layer, int expert) const { return res_.count({layer, expert}) != 0; }
bool HotCache::pinned(int layer, int expert) const { return pinned_.count({layer, expert}) != 0; }
uint8_t *HotCache::slot_addr(int64_t s) const { return static_cast<uint8_t *>(slab_[static_cast<size_t>(s / per_piece_)].data()) + (s % per_piece_) * slot_.bytes; }
int64_t HotCache::slab_bytes() const {
  int64_t t = 0;
  for (const Buffer &b : slab_) t += static_cast<int64_t>(b.bytes());
  return t;
}
bool HotCache::slab_contains(const void *p) const {
  const uint8_t *q = static_cast<const uint8_t *>(p);
  for (const Buffer &b : slab_) {
    const uint8_t *a = static_cast<const uint8_t *>(b.data());
    if (q >= a && q < a + b.bytes()) return true;
  }
  return false;
}

void HotCache::check_invariants() const {
  for (const auto &kv : res_) {
    const int64_t s = kv.second;
    if (s < 0 || s >= o_.slots || !(owner_[static_cast<size_t>(s)] == kv.first)) fail("invariant: slot owner mismatch");
  }
  int64_t used = 0;
  for (int64_t i = 0; i < o_.slots; ++i)
    if (owner_[static_cast<size_t>(i)].layer >= 0) {
      ++used;
      auto it = res_.find(owner_[static_cast<size_t>(i)]);
      if (it == res_.end() || it->second != i) fail("invariant: owner not in map");
    }
  if (used != static_cast<int64_t>(res_.size())) fail("invariant: slot count");
  for (const auto &kv : pinned_)
    if (!res_.count(kv.first)) fail("invariant: pinned expert not resident");
  const bool x = pool_.options().fmt == ExpertFmt::xf4;
  for (const auto &lt : tbls_) {
    const int layer = lt.first;
    const LayerTbl &T = lt.second;
    const size_t n = static_cast<size_t>(T.n);
    for (int e = 0; e < T.n; ++e) {
      const uint8_t *base = slot_ptr(layer, e);
      const uint8_t *g = T.host[static_cast<size_t>(e)];
      if (!base) {
        if (g && !pool_.options().evict) fail("invariant: table points at an expert that is nowhere");  // c537: evicting pool: a stale entry, never read
        continue;
      }
      if (g != base + slot_.gu_codes) fail("invariant: gu_codes entry of (" + std::to_string(layer) + ", " + std::to_string(e) + ") is not where the expert is");
      const uint8_t *dn = T.host[(x ? 1 : 2) * n + static_cast<size_t>(e)];
      if (dn != base + slot_.dn_codes) fail("invariant: dn_codes entry");
      const uint8_t *s1 = T.host[(x ? 2 : 1) * n + static_cast<size_t>(e)], *s2 = T.host[3 * n + static_cast<size_t>(e)];
      if (s1 != base + (x ? slot_.gu_s8 : slot_.gu_scales) || s2 != base + (x ? slot_.dn_s8 : slot_.dn_scales)) fail("invariant: scale entries");
    }
  }
}

std::vector<ExpertKey> select_hot(const std::vector<int> &layers, const std::vector<std::vector<float>> &score, int64_t count) {
  struct Item {
    float s;
    int layer, expert;
  };
  std::vector<Item> v;
  for (size_t li = 0; li < layers.size() && li < score.size(); ++li)
    for (size_t e = 0; e < score[li].size(); ++e) v.push_back({score[li][e], layers[li], static_cast<int>(e)});
  std::sort(v.begin(), v.end(), [](const Item &a, const Item &b) {
    if (a.s != b.s) return a.s > b.s;
    if (a.layer != b.layer) return a.layer < b.layer;
    return a.expert < b.expert;
  });
  std::vector<ExpertKey> out;
  for (int64_t i = 0; i < count && i < static_cast<int64_t>(v.size()); ++i) out.push_back({v[static_cast<size_t>(i)].layer, v[static_cast<size_t>(i)].expert});
  return out;
}

}  // namespace xenithium::arch::ds41
