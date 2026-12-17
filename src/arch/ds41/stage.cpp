// Xenithium · ds41 runtime: stage, hand-off links, pipeline executor. See stage.hpp. Host only.
// Our port on Niluthon's Xenithium (Apache-2.0).
#include "stage.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>

namespace xenithium::arch::ds41 {

namespace {
[[noreturn]] void fail(const std::string &w) { throw std::runtime_error("ds41 stage: " + w); }
}  // namespace

// ---- link ------------------------------------------------------------------------------------------------------------------------------
StageLink::StageLink(DeviceAllocator &pinned, int packets, int max_rows, int64_t token_bytes) : max_rows_(max_rows), token_bytes_(token_bytes) {
  if (packets < 1 || max_rows < 1 || token_bytes < 2) fail("bad link");
  const size_t per = static_cast<size_t>(max_rows) * static_cast<size_t>(token_bytes);
  const size_t stride = (per + 255) / 256 * 256;
  buf_ = Buffer(&pinned, pinned.alloc(stride * static_cast<size_t>(packets), 256), stride * static_cast<size_t>(packets));
  pk_.resize(static_cast<size_t>(packets));
  for (int i = 0; i < packets; ++i) {
    pk_[static_cast<size_t>(i)].index = i;
    pk_[static_cast<size_t>(i)].hidden = reinterpret_cast<uint16_t *>(static_cast<uint8_t *>(buf_.data()) + static_cast<size_t>(i) * stride);
    free_.push_back(i);
  }
}
Packet &StageLink::acquire() {
  std::unique_lock<std::mutex> g(m_);
  cv_.wait(g, [&] { return closed_ || !free_.empty(); });
  if (closed_) fail("link closed (the pipeline was aborted)");
  const int i = free_.front();
  free_.pop_front();
  Packet &p = pk_[static_cast<size_t>(i)];
  p.kv.clear();
  return p;
}
void StageLink::submit(Packet &p) {
  {
    std::lock_guard<std::mutex> g(m_);
    ready_.push_back(p.index);
    ++packets_;
    hidden_bytes_ += static_cast<uint64_t>(p.rows) * static_cast<uint64_t>(token_bytes_);
    for (const KvChunk &k : p.kv) kv_bytes_ += k.bytes.size();
  }
  cv_.notify_all();
}
Packet *StageLink::take() {
  std::unique_lock<std::mutex> g(m_);
  cv_.wait(g, [&] { return !ready_.empty() || closed_; });
  if (ready_.empty()) return nullptr;
  const int i = ready_.front();
  ready_.pop_front();
  return &pk_[static_cast<size_t>(i)];
}
void StageLink::release(Packet &p) {
  {
    std::lock_guard<std::mutex> g(m_);
    free_.push_back(p.index);
  }
  cv_.notify_all();
}
void StageLink::close() {
  {
    std::lock_guard<std::mutex> g(m_);
    closed_ = true;
  }
  cv_.notify_all();
}

void StageLink::reset() {
  std::lock_guard<std::mutex> g(m_);
  closed_ = false;
  ready_.clear();
  free_.clear();
  for (Packet &p : pk_) {
    p.kv.clear();
    free_.push_back(p.index);
  }
}

// ---- kv --------------------------------------------------------------------------------------------------------------------------------
StageKv::StageKv(DeviceAllocator &a, const StageKvSpec &spec, int slots) : spec_(spec), slots_(slots) {
  std::vector<Arena::Piece> pcs;
  for (int s = 0; s < slots; ++s) {
    for (int l : spec.ring_layers) pcs.push_back({"ring." + std::to_string(s) + "." + std::to_string(l), spec.ring_bytes});
    for (const KvPoolSpec &p : spec.pools) {
      pcs.push_back({"pool." + std::to_string(s) + "." + std::to_string(p.layer), p.rows * p.row_bytes});
      if (p.state_bytes > 0) pcs.push_back({"state." + std::to_string(s) + "." + std::to_string(p.layer), p.state_bytes});
    }
  }
  arena_ = Arena(a, pcs);
  for (int s = 0; s < slots; ++s) reset(s);
}
uint8_t *StageKv::ring(int slot, int layer) const { return arena_.as<uint8_t>("ring." + std::to_string(slot) + "." + std::to_string(layer)); }
uint8_t *StageKv::pool(int slot, int source) const { return arena_.as<uint8_t>("pool." + std::to_string(slot) + "." + std::to_string(source)); }
uint8_t *StageKv::state(int slot, int source) const {
  for (const KvPoolSpec &p : spec_.pools)
    if (p.layer == source && p.state_bytes > 0) return arena_.as<uint8_t>("state." + std::to_string(slot) + "." + std::to_string(source));
  return nullptr;
}
void StageKv::reset(int slot) {
  for (int l : spec_.ring_layers) std::memset(ring(slot, l), 0, static_cast<size_t>(spec_.ring_bytes));
  for (const KvPoolSpec &p : spec_.pools) {
    std::memset(pool(slot, p.layer), 0, static_cast<size_t>(p.rows * p.row_bytes));
    if (uint8_t *s = state(slot, p.layer)) std::memset(s, 0, static_cast<size_t>(p.state_bytes));
  }
}

// ---- stage -----------------------------------------------------------------------------------------------------------------------------
Stage::Stage(const StageSpec &spec, const StageOptions &o, const ExpertPool &pool, const std::vector<DeviceAllocator *> &cards, const StageKvSpec &kvspec) : spec_(spec), o_(o) {
  if (static_cast<int>(cards.size()) != o.tp) fail("a stage needs tp card allocators");
  cards_.resize(static_cast<size_t>(o.tp));
  for (int r = 0; r < o.tp; ++r) {
    StageCard &c = cards_[static_cast<size_t>(r)];
    c.alloc = cards[static_cast<size_t>(r)];
    CacheOptions co;
    co.rank = r;
    co.slots = o.cache_slots;
    co.upload_tables = o.upload_tables;
    c.cache = std::make_unique<HotCache>(*c.alloc, pool, spec.layers, co);
    c.kv = std::make_unique<StageKv>(*c.alloc, kvspec, o.kv_slots);
    const size_t sb = static_cast<size_t>(o.max_rows) * static_cast<size_t>(o.token_bytes);
    c.streams = Buffer(c.alloc, c.alloc->alloc(sb, 256), sb);
  }
}
FetchStats Stage::fetch_total() const {
  FetchStats t;
  for (const StageCard &c : cards_) t.add(c.cache->stats());
  return t;
}

// ---- pipeline --------------------------------------------------------------------------------------------------------------------------
Pipeline::Pipeline(const StagePlan &plan, std::vector<std::unique_ptr<Stage>> stages, StageModel &model, std::vector<Transport *> transports, DeviceAllocator &pinned, const PipelineOptions &o)
    : plan_(plan), stages_(std::move(stages)), model_(model), tr_(std::move(transports)), o_(o) {
  if (stages_.size() != plan_.stages.size() || tr_.size() != stages_.size()) fail("stages / transports do not match the plan");
  const int64_t tb = stages_[0]->options().token_bytes;
  for (size_t i = 0; i + 1 < stages_.size(); ++i) links_.push_back(std::make_unique<StageLink>(pinned, o.packets, o.max_rows, tb));
}

void Pipeline::do_stage(int s, const Job &j, int job_id, Packet *in, Packet *out, JobResult *res) {
  Stage &st = *stages_[static_cast<size_t>(s)];
  const StageSpec &sp = plan_.stages[static_cast<size_t>(s)];
  const int rows = static_cast<int>(j.ids.size());
  if (rows < 1 || rows > st.options().max_rows) fail("job rows outside 1 .. max_rows");
  StageCall call;
  call.job = job_id, call.slot = j.slot, call.rows = rows, call.pos0 = j.pos0, call.ids = j.ids.data();
  const size_t hb = static_cast<size_t>(rows) * static_cast<size_t>(st.options().token_bytes);
  if (s == 0) {
    model_.embed(st, call);
  } else {
    if (!in || in->rows != rows || in->slot != j.slot || in->pos0 != j.pos0) fail("hand-off packet does not belong to this job");
    for (int r = 0; r < st.tp(); ++r) tr_[static_cast<size_t>(s)]->h2d(st.streams(r), in->hidden, hb);  // host -> each card of the pair
    for (const KvChunk &k : in->kv)
      if (std::find(sp.kv_replica.begin(), sp.kv_replica.end(), k.source) != sp.kv_replica.end()) model_.import_kv(st, call, k.source, k.row0, k.n, k.bytes.data());
  }
  model_.run_layers(st, call);
  if (s + 1 == static_cast<int>(stages_.size())) {
    model_.head(st, call, res->logits);
    res->job = job_id;
    return;
  }
  out->job = job_id, out->slot = j.slot, out->rows = rows, out->pos0 = j.pos0;
  tr_[static_cast<size_t>(s)]->d2h(out->hidden, st.streams(0), hb);  // one card of the pair writes the hidden state out (the pair holds identical copies)
  out->kv.clear();
  for (int src : plan_.carry[static_cast<size_t>(s)]) {
    if (std::find(sp.kv_owned.begin(), sp.kv_owned.end(), src) != sp.kv_owned.end()) {
      KvChunk k;
      k.source = src;
      model_.kv_new_rows(src, j.pos0, rows, k.row0, k.n);
      if (k.n > 0) {
        model_.export_kv(st, call, src, k.row0, k.n, k.bytes);
        out->kv.push_back(std::move(k));
      }
    } else if (in) {  // passes through this stage unchanged
      for (const KvChunk &k : in->kv)
        if (k.source == src) out->kv.push_back(k);
    }
  }
}

JobResult Pipeline::run(const Job &j, int job_id) {
  JobResult res;
  Packet *in = nullptr;
  for (int s = 0; s < static_cast<int>(stages_.size()); ++s) {
    Packet *out = s + 1 < static_cast<int>(stages_.size()) ? &links_[static_cast<size_t>(s)]->acquire() : nullptr;
    do_stage(s, j, job_id, in, out, &res);
    if (in) links_[static_cast<size_t>(s) - 1]->release(*in);
    if (out) {
      links_[static_cast<size_t>(s)]->submit(*out);
      in = links_[static_cast<size_t>(s)]->take();
    }
  }
  return res;
}

std::vector<JobResult> Pipeline::run_overlapped(const std::vector<Job> &jobs) {
  const int NS = static_cast<int>(stages_.size());
  std::vector<JobResult> results(jobs.size());
  std::mutex em;
  std::exception_ptr err;
  auto abort_all = [&] {
    for (auto &l : links_) l->close();
  };
  auto guard = [&](auto &&fn) {
    try {
      fn();
    } catch (...) {
      {
        std::lock_guard<std::mutex> g(em);
        if (!err) err = std::current_exception();
      }
      abort_all();
    }
  };
  std::vector<std::thread> th;
  for (int s = 0; s < NS; ++s)
    th.emplace_back([&, s] {
      guard([&] {
        if (s == 0) {
          for (size_t i = 0; i < jobs.size(); ++i) {
            Packet *out = NS > 1 ? &links_[0]->acquire() : nullptr;
            do_stage(0, jobs[i], static_cast<int>(i), nullptr, out, &results[i]);
            if (out) links_[0]->submit(*out);
          }
          if (NS > 1) links_[0]->close();  // consumers drain what is ready, then see the end
        } else {
          for (;;) {
            Packet *in = links_[static_cast<size_t>(s) - 1]->take();
            if (!in) break;
            Packet *out = s + 1 < NS ? &links_[static_cast<size_t>(s)]->acquire() : nullptr;
            const size_t ji = static_cast<size_t>(in->job);
            do_stage(s, jobs[ji], in->job, in, out, &results[ji]);
            links_[static_cast<size_t>(s) - 1]->release(*in);
            if (out) links_[static_cast<size_t>(s)]->submit(*out);
          }
          if (s + 1 < NS) links_[static_cast<size_t>(s)]->close();
        }
      });
    });
  for (std::thread &t : th) t.join();
  for (auto &l : links_) l->reset();
  if (err) std::rethrow_exception(err);
  return results;
}

FetchStats Pipeline::fetch_total() const {
  FetchStats t;
  for (const auto &s : stages_) t.add(s->fetch_total());
  return t;
}
uint64_t Pipeline::handoff_bytes() const {
  uint64_t b = 0;
  for (const auto &l : links_) b += l->hidden_bytes() + l->kv_bytes();
  return b;
}

}  // namespace xenithium::arch::ds41
