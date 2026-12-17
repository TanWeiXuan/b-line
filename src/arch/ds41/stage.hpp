// Xenithium · ds41 runtime: one pipeline stage and the pipeline that connects them (M7 host side). Host code, no SYCL.
//
//   Transport     card <-> host copies (queue memcpy on a card, memcpy in the tests). The interface has NO peer copy on purpose.
//   StageLink     the host-pinned hand-off buffers between two stages: a few packets (hidden state of the micro-batch + the kv rows a later
//                 stage replicates), bounded, FIFO. The only path a hidden state takes from one pair of cards to the next.
//   StageKv       the KV state one card of a stage holds, from a StageKvSpec (window rings, pools, compressor states), per slot.
//   Stage         layers + one HotCache and one StageKv per card of the pair + the stream buffer of every card.
//   StageModel    what the model does on a stage (embed, the layers, the head, kv export / import): the device forward on a card, a host
//                 emulation in the tests. The pipeline knows nothing about the math.
//   Pipeline      runs a job (a prefill chunk or a decode step of one sequence slot) through all stages, one after the other (run) or with one
//                 thread per stage and bounded links (run_overlapped); the results are the same bit for bit.
//
// Our port on Niluthon's Xenithium (Apache-2.0).
#pragma once

#include <atomic>
#include <cstring>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

#include "device_arena.hpp"
#include "expert_pool.hpp"
#include "pipeline.hpp"

namespace xenithium::arch::ds41 {

class Transport {
 public:
  virtual ~Transport() = default;
  virtual void d2h(void *host, const void *dev, size_t bytes) = 0;
  virtual void h2d(void *dev, const void *host, size_t bytes) = 0;
};

class HostTransport : public Transport {
 public:
  void d2h(void *host, const void *dev, size_t bytes) override {
    std::memcpy(host, dev, bytes);
    d2h_bytes += bytes, ++calls;
  }
  void h2d(void *dev, const void *host, size_t bytes) override {
    std::memcpy(dev, host, bytes);
    h2d_bytes += bytes, ++calls;
  }
  std::atomic<uint64_t> d2h_bytes{0}, h2d_bytes{0}, calls{0};
};

struct KvChunk {
  int source = -1;
  int64_t row0 = 0, n = 0;
  std::vector<uint8_t> bytes;
};

struct Packet {
  int index = -1;                // slot in the link
  int job = -1, slot = 0, rows = 0;
  int64_t pos0 = 0;
  uint16_t *hidden = nullptr;    // [rows][streams * hidden] bf16 in host-pinned memory
  std::vector<KvChunk> kv;
};

class StageLink {
 public:
  StageLink(DeviceAllocator &pinned, int packets, int max_rows, int64_t token_bytes);
  Packet &acquire();             // blocks for a free packet; throws when the link was closed
  void submit(Packet &p);        // to the consumer
  Packet *take();                // blocks; nullptr when closed and empty
  void release(Packet &p);       // back to the free list
  void close();
  void reset();                  // after close() and every thread has left: all packets free, open again (counters stay)
  uint64_t packets() const { return packets_; }
  uint64_t hidden_bytes() const { return hidden_bytes_; }
  uint64_t kv_bytes() const { return kv_bytes_; }
  int capacity() const { return static_cast<int>(pk_.size()); }
  int max_rows() const { return max_rows_; }

 private:
  Buffer buf_;
  std::vector<Packet> pk_;
  std::deque<int> free_, ready_;
  std::mutex m_;
  std::condition_variable cv_;
  bool closed_ = false;
  int max_rows_;
  int64_t token_bytes_;
  uint64_t packets_ = 0, hidden_bytes_ = 0, kv_bytes_ = 0;
};

class StageKv {
 public:
  StageKv(DeviceAllocator &a, const StageKvSpec &spec, int slots);
  uint8_t *ring(int slot, int layer) const;
  uint8_t *pool(int slot, int source) const;
  uint8_t *state(int slot, int source) const;  // nullptr when the source has no compressor state here
  int64_t bytes() const { return arena_.total(); }
  int slots() const { return slots_; }
  const StageKvSpec &spec() const { return spec_; }
  void reset(int slot);                        // zero everything of one slot

 private:
  StageKvSpec spec_;
  int slots_;
  Arena arena_;
};

struct StageOptions {
  int tp = 2;
  int max_rows = 64;
  int64_t token_bytes = 0;     // streams * hidden * 2
  int kv_slots = 1;
  int64_t cache_slots = 0;     // expert slice slots per card
  bool upload_tables = true;
};

struct StageCard {
  DeviceAllocator *alloc = nullptr;
  std::unique_ptr<HotCache> cache;
  std::unique_ptr<StageKv> kv;
  Buffer streams;              // [max_rows][token_bytes] on the card
};

class Stage {
 public:
  Stage(const StageSpec &spec, const StageOptions &o, const ExpertPool &pool, const std::vector<DeviceAllocator *> &cards, const StageKvSpec &kvspec);
  const StageSpec &spec() const { return spec_; }
  const StageOptions &options() const { return o_; }
  int tp() const { return o_.tp; }
  StageCard &card(int rank) { return cards_[static_cast<size_t>(rank)]; }
  const StageCard &card(int rank) const { return cards_[static_cast<size_t>(rank)]; }
  uint16_t *streams(int rank) const { return static_cast<uint16_t *>(cards_[static_cast<size_t>(rank)].streams.data()); }
  FetchStats fetch_total() const;

 private:
  StageSpec spec_;
  StageOptions o_;
  std::vector<StageCard> cards_;
};

struct Job {
  int slot = 0;                 // sequence slot (KV slot of every stage)
  int64_t pos0 = 0;             // first position of the call
  std::vector<int32_t> ids;     // n tokens: n > 1 a prefill chunk, n == 1 a decode step
};
struct StageCall {
  int job = 0, slot = 0, rows = 0;
  int64_t pos0 = 0;
  const int32_t *ids = nullptr;  // stage 0 only
};
struct JobResult {
  int job = 0;
  std::vector<float> logits;     // what StageModel::head produced
};

class StageModel {
 public:
  virtual ~StageModel() = default;
  virtual void embed(Stage &s, const StageCall &c) = 0;        // stage 0: token ids -> the streams of every card of the pair
  virtual void run_layers(Stage &s, const StageCall &c) = 0;   // the stage's layers, in place on the streams of every card
  virtual void head(Stage &s, const StageCall &c, std::vector<float> &logits) = 0;  // last stage, from the streams
  // rows of kv source `source` this call completed (row0 = first new row, n may be 0), and their bytes / their import on a replica
  virtual void kv_new_rows(int source, int64_t pos0, int rows, int64_t &row0, int64_t &n) const = 0;
  virtual void export_kv(Stage &s, const StageCall &c, int source, int64_t row0, int64_t n, std::vector<uint8_t> &out) = 0;
  virtual void import_kv(Stage &s, const StageCall &c, int source, int64_t row0, int64_t n, const uint8_t *bytes) = 0;
};

struct PipelineOptions {
  int max_rows = 64;
  int packets = 3;             // per link
};

class Pipeline {
 public:
  // transports: one per stage (the copies of that stage's cards). `pinned`: allocator of the hand-off buffers.
  Pipeline(const StagePlan &plan, std::vector<std::unique_ptr<Stage>> stages, StageModel &model, std::vector<Transport *> transports, DeviceAllocator &pinned, const PipelineOptions &o);
  JobResult run(const Job &j, int job_id = 0);                       // all stages in the calling thread
  std::vector<JobResult> run_overlapped(const std::vector<Job> &jobs);  // one thread per stage; jobs of one slot stay in order
  Stage &stage(int i) { return *stages_[static_cast<size_t>(i)]; }
  const StagePlan &plan() const { return plan_; }
  StageLink &link(int i) { return *links_[static_cast<size_t>(i)]; }
  FetchStats fetch_total() const;
  uint64_t handoff_bytes() const;  // hidden + kv bytes that crossed the links

 private:
  void do_stage(int s, const Job &j, int job_id, Packet *in, Packet *out, JobResult *res);
  StagePlan plan_;
  std::vector<std::unique_ptr<Stage>> stages_;
  StageModel &model_;
  std::vector<Transport *> tr_;
  std::vector<std::unique_ptr<StageLink>> links_;
  PipelineOptions o_;
};

}  // namespace xenithium::arch::ds41
