// Xenithium · nemo arch: host reference forward. See model.hpp for the M1 scope.
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/nemo/model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "xenithium/arch/nemo/weights.hpp"

namespace xenithium::arch::nemo {

namespace {

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("nemo model: " + what); }

inline float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// relu(16 * tanh(x / 16))^2: vLLM's clamped_relu2 and llama.cpp's build_relu_clamp + sqr.
inline float clamped_relu2(float x, float clamp) {
  const float c = clamp * std::tanh(x / clamp);
  return c > 0.0f ? c * c : 0.0f;
}

inline float siluf(float x) { return x * sigmoidf(x); }

// softplus as ggml_softplus: x > 20 ? x : log1p(exp(x)).
inline float softplusf(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// F16 round-to-nearest-even, for the reference's default F16 KV cache (ggml_cpy f32 -> f16).
inline uint16_t f32_to_f16(float f) {
  uint32_t x;
  __builtin_memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t exp = (x >> 23) & 0xffu;
  const uint32_t mant = x & 0x7fffffu;
  if (exp == 0xffu) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x200u | (mant >> 13) : 0u));
  const int e = static_cast<int>(exp) - 127 + 15;
  if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x800000u;
    const int shift = 14 - e;
    uint32_t half = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
  }
  uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
  return static_cast<uint16_t>(sign | half);
}

inline float f16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t out;
  if (exp == 0) {
    if (mant == 0) {
      out = sign;
    } else {
      int e = -14;
      while (!(mant & 0x400u)) {
        mant <<= 1;
        --e;
      }
      mant &= 0x3ffu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    out = sign | 0x7f800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  __builtin_memcpy(&f, &out, 4);
  return f;
}

constexpr int8_t kMxfp4Int[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// A small persistent worker pool: run(n, f) fans f(i) over the workers plus the caller.
// Every job is a shared object, so a worker that wakes late on a finished job cannot
// disturb the next one; the caller waits until every worker has claimed the job and all
// its indices are done.
class Pool {
 public:
  explicit Pool(int threads) {
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker(); });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto &t : workers_) t.join();
  }
  int workers() const { return static_cast<int>(workers_.size()) + 1; }

  template <class F>
  void run(int n, F &&f) {
    if (n <= 0) return;
    if (workers_.empty() || n < 2 * workers()) {  // small ranges: the wake cost dominates
      for (int i = 0; i < n; ++i) f(i);
      return;
    }
    auto job = std::make_shared<JobHolder>();
    job->f = [&f](int i) { f(i); };
    job->n = n;
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_ = job;
    }
    cv_.notify_all();
    for (;;) {
      const int i = job->next.fetch_add(1);
      if (i >= n) break;
      f(i);
    }
    std::unique_lock<std::mutex> lk(mu_);
    done_.wait(lk, [&] { return job->claimed == static_cast<int>(workers_.size()) && job->active.load() == 0; });
  }

 private:
  struct JobHolder {
    std::function<void(int)> f;
    int n = 0;
    std::atomic<int> next{0};
    std::atomic<int> active{0};
    int claimed = 0;
  };
  void worker() {
    std::shared_ptr<JobHolder> last;  // the job is kept until the next one: a worker that wakes
                                      // late still sees this job (not nullptr) and claims it
    for (;;) {
      std::shared_ptr<JobHolder> j;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || (job_ != nullptr && job_ != last); });
        if (stop_) return;
        j = job_;
        last = j;
        ++j->claimed;
        j->active.fetch_add(1);
      }
      for (;;) {
        const int i = j->next.fetch_add(1);
        if (i >= j->n) break;
        j->f(i);
      }
      if (j->active.fetch_sub(1) == 1) {
        std::lock_guard<std::mutex> lk(mu_);
        done_.notify_all();
      }
    }
  }

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_, done_;
  std::shared_ptr<JobHolder> job_;
  bool stop_ = false;
};

// ---------------------------------------------------------------------------------------------
// Weight structs

Bf16Matrix load_mat(const CheckpointReader &r, const std::string &name, int rows, int cols) {
  Bf16Matrix m;
  m.rows = rows;
  m.cols = cols;
  m.bits = r.read_bf16(name);
  if (static_cast<int64_t>(m.bits.size()) != static_cast<int64_t>(rows) * cols)
    fail(name + ": loaded " + std::to_string(m.bits.size()) + " elements, expected " + std::to_string(rows) + "x" + std::to_string(cols));
  return m;
}

// [heads][steps][head_dim] rows -> [steps][heads][head_dim] rows (the checkpoint's k / v /
// beta and their conv kernels are head-major; the reference graph, like the GGUF conversion,
// works step-major).
Bf16Matrix reorder_steps(const Bf16Matrix &in, int heads, int steps, int head_dim) {
  Bf16Matrix out;
  out.rows = in.rows;
  out.cols = in.cols;
  out.bits.resize(in.bits.size());
  const size_t row = static_cast<size_t>(in.cols);
  for (int h = 0; h < heads; ++h)
    for (int s = 0; s < steps; ++s)
      for (int i = 0; i < head_dim; ++i) {
        const size_t src = (static_cast<size_t>(h) * steps + s) * head_dim + i;
        const size_t dst = (static_cast<size_t>(s) * heads + h) * head_dim + i;
        std::memcpy(out.bits.data() + dst * row, in.bits.data() + src * row, row * sizeof(uint16_t));
      }
  return out;
}

// Emulate the reference GGUF's Q8_0 from the BF16 values (see ModelOptions::q8_dense):
// ggml quantize_row_q8_0_ref, d = amax/127, F16 scale, codes roundf(x * id). The codes and
// F16 scales are kept for the reference matvec (integer dp4a side + scale), and the dequantised
// f32 values for the embedding row lookup.
void q8_0_emulate(Bf16Matrix &m) {
  if (m.cols % 32 != 0) fail("Q8_0 emulation needs a multiple-of-32 inner dimension");
  const int nb = m.cols / 32;
  std::vector<float> out(m.bits.size());
  std::vector<int8_t> codes(m.bits.size());
  std::vector<uint16_t> scales(static_cast<size_t>(m.rows) * nb);
  for (int r = 0; r < m.rows; ++r) {
    const uint16_t *row = m.bits.data() + static_cast<size_t>(r) * m.cols;
    for (int b = 0; b < nb; ++b) {
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(bf16_to_f32(row[b * 32 + j])));
      const float d = amax / 127.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;
      const uint16_t d16b = f32_to_f16(d);
      const float d16 = f16_to_f32(d16b);
      scales[static_cast<size_t>(r) * nb + b] = d16b;
      for (int j = 0; j < 32; ++j) {
        const float q = std::roundf(bf16_to_f32(row[b * 32 + j]) * id);
        const size_t idx = static_cast<size_t>(r) * m.cols + b * 32 + j;
        codes[idx] = static_cast<int8_t>(q);
        out[idx] = q * d16;
      }
    }
  }
  m.f32 = std::move(out);
  m.q8 = std::move(codes);
  m.q8_scale = std::move(scales);
  m.bits.clear();
  m.bits.shrink_to_fit();
}

// Q8_1 activation quantisation of the reference's CUDA path (quantize_q8_1): per 32-block
// d = amax/127, codes roundf(x / d), the stored scale is F16(d). The integer codes and the F16
// scale then feed the dp4a dot: sum_blocks (d_w * d_x) * sum_i q_w q_x.
void quantize_act_q8_1(const float *x, int n, int8_t *q, float *dscale) {
  for (int b = 0; b < n; b += 32) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b + j]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    dscale[b / 32] = f16_to_f32(f32_to_f16(d));
    for (int j = 0; j < 32; ++j) {
      const float qv = amax == 0.0f ? 0.0f : std::roundf(x[b + j] / d);
      q[b + j] = static_cast<int8_t>(qv > 127.0f ? 127.0f : (qv < -127.0f ? -127.0f : qv));
    }
  }
}

struct StreamFactors {
  std::vector<float> read, write, retain;
};

struct GdpW {
  Bf16Matrix wq;      // [h*dq, D]
  Bf16Matrix wk;      // [r*h*dq, D] step-major
  Bf16Matrix wv;      // [r*h*dv, D] step-major
  Bf16Matrix wo;      // [D, h*dv]
  Bf16Matrix wgate;   // [h*dv, D]
  Bf16Matrix conv;    // [h*dq + r*h*dq + r*h*dv, conv_kernel], channel order q | k | v
  Bf16Matrix w_beta;  // [r*h, D] step-major
  Bf16Matrix w_decay; // [h, D]
  std::vector<float> neg_a;    // [h] = -exp(A_log)
  std::vector<float> dt_bias;  // [h]
  std::vector<float> o_norm;   // [h*dv]
};

struct AttnW {
  Bf16Matrix wq, wk, wv, wo;
};

struct DenseW {
  Bf16Matrix w1, w2;
};

struct MoeW {
  int hf_layer = -1;
  std::string override_file;
  Bf16Matrix gate;                 // [E, D]
  std::vector<float> bias;         // [E]
  Bf16Matrix down;                 // [L, D]
  Bf16Matrix up;                   // [D, L]
  std::vector<float> routed_norm;  // [L]
  Bf16Matrix shared_w1, shared_w2; // [H, D], [D, H]
  std::vector<ExpertMxfp4> experts;  // [E] when preloaded
};

struct BlockW {
  Mixer mixer = Mixer::gdp;
  Ffn ffn = Ffn::none;
  std::vector<float> attn_norm;
  StreamFactors attn_c;
  GdpW gdp;
  AttnW attn;
  DenseW dense;
  std::vector<float> ffn_norm;
  StreamFactors ffn_c;
  std::vector<float> shortcut_read;  // [N]
  std::vector<float> shortcut_norm;  // [D]
  MoeW moe;
};

struct GdnState {
  std::vector<float> S;     // [h*dq*dq] with M[j*dq+i] = S[i][j]
  std::vector<float> hist;  // [(conv_kernel-1)*C] conv history: [0]=t-1, [1]=t-2, [2]=t-3
};

struct KvState {
  std::vector<float> k, v;  // [max_ctx * hd] (F16-rounded when kv_f16)
};

}  // namespace

// ---------------------------------------------------------------------------------------------
// Model::Impl

struct Model::Impl {
  Config cfg;
  ModelOptions opts;
  CheckpointReader reader;
  int threads = 1;
  std::unique_ptr<Pool> pool;
  ModelStats stats;
  std::vector<BlockW> blocks;
  Bf16Matrix embed, head;
  std::vector<float> out_norm, head_read;

  // Sequence state
  int pos = 0;
  std::vector<GdnState> gdn;
  std::vector<KvState> kv;

  // Scratch
  std::vector<float> streams, x, attn_in, shortcut, attn_out, ffn_in, ffn_out;
  std::vector<float> qbuf, kbuf, vbuf, betabuf, decbuf, gatebuf, mixed, out_gdp, cur;
  std::vector<float> delta, scores, obuf;
  std::vector<int8_t> act_q;  // Q8_1 activation scratch (reference mode)
  std::vector<float> act_d;   // Q8_1 activation block scales (reference mode)
  std::vector<float> logits, moe_scores, moe_keys, moe_w, latent, routed, tmp_l, hidden, tmp_big, routed_out, shared_out;
  std::vector<int> moe_ids;
  std::vector<uint8_t> moe_used;
  ExpertMxfp4 expert_scratch;

  bool debug = false;

  Impl(const std::string &dir, const ModelOptions &o) : cfg(Config::load(dir)), opts(o), reader(dir) {
    debug = std::getenv("XEN_NEMO_DEBUG") != nullptr;
    threads = opts.threads > 0 ? opts.threads : default_threads();
    if (threads < 1) threads = 1;
    pool = std::make_unique<Pool>(threads);
    load();
  }

  static int default_threads() {
    const unsigned n = std::thread::hardware_concurrency();
    return n == 0 ? 1 : static_cast<int>(n);
  }

  void load();
  void alloc_scratch();
  void reset();
  std::vector<float> step(int32_t tok);
  void dbg(const char *where, const float *v, int n, int bi) const {
    if (!debug) return;
    float mx = 0.0f;
    int nan = 0;
    for (int i = 0; i < n; ++i) {
      if (!std::isfinite(v[i])) ++nan;
      mx = std::max(mx, std::fabs(v[i]));
    }
    std::printf("  [dbg] blk %d %-8s max=%.6g nonfinite=%d\n", bi, where, mx, nan);
  }

  void read_norm(const std::vector<float> &read, const std::vector<float> &norm, float *out);
  void gdp_layer(const BlockW &bw, int bi, const float *x, float *y);
  void attn_layer(const BlockW &bw, int bi, const float *x, float *y);
  void moe_layer(BlockW &bw, const float *ffn_in, const float *shortcut, float *y);
  static void rms_norm(const float *x, int n, float eps, const float *w, float *y);
  static float l2_norm_scale(const float *x, int n, float eps);
  void matvec(const Bf16Matrix &w, const float *x, float *y);
  void matvec_mxfp4(const uint8_t *packed, const uint8_t *scale, int rows, int cols, const float *x, float *y);
};

void Model::Impl::load() {
  const auto t0 = std::chrono::steady_clock::now();
  const Config &c = cfg;
  const int D = c.dim, N = c.n_streams;
  int64_t params = 0;
  size_t dense_bytes = 0;

  auto vec = [&](const std::string &name) {
    auto v = reader.read_f32(name);
    params += reader.info(name).numel();
    dense_bytes += v.size() * sizeof(float);
    return v;
  };
  auto mat = [&](const std::string &name, int rows, int cols) {
    auto m = load_mat(reader, name, rows, cols);
    params += static_cast<int64_t>(rows) * cols;
    dense_bytes += m.bits.size() * sizeof(uint16_t);
    return m;
  };
  // dense matrices the reference GGUF quantises to Q8_0 (norms, biases, conv kernels and the
  // router gate stay F32/F16 there and are not quantised here either)
  auto matq = [&](const std::string &name, int rows, int cols) {
    auto m = mat(name, rows, cols);
    if (opts.q8_dense) q8_0_emulate(m);
    return m;
  };
  // step-major reorder first, then Q8_0 (per-row: the two commute)
  auto matqr = [&](const std::string &name, int rows, int cols, int heads, int steps, int head_dim) {
    auto m = reorder_steps(mat(name, rows, cols), heads, steps, head_dim);
    if (opts.q8_dense) q8_0_emulate(m);
    return m;
  };
  auto conn = [&](const std::string &prefix) {
    StreamFactors f;
    const auto rl = vec(prefix + ".reader.read_logit");
    const auto wl = vec(prefix + ".writer.write_logit");
    const auto tl = vec(prefix + ".writer.discount.retention_logit");
    if (static_cast<int>(rl.size()) != N || static_cast<int>(wl.size()) != N || static_cast<int>(tl.size()) != N)
      fail(prefix + ": stream factors are not [" + std::to_string(N) + "]");
    f.read.resize(N);
    f.write.resize(N);
    f.retain.resize(N);
    for (int s = 0; s < N; ++s) {
      f.read[s] = sigmoidf(rl[s]);
      f.write[s] = 2.0f * sigmoidf(wl[s]);
      float ret = 1.0f - static_cast<float>(c.max_forget) * sigmoidf(-tl[s]);
      if (opts.q8_dense) ret = f16_to_f32(f32_to_f16(ret));  // the reference GGUF stores the retention diagonal as F16
      f.retain[s] = ret;
    }
    return f;
  };

  embed = matq("tok_embeddings.weight", c.vocab, D);
  head = matq("output.weight", c.vocab, D);
  out_norm = vec("norm.weight");
  {
    const auto hr = vec("wide_residual_readout.read_logit");
    if (static_cast<int>(hr.size()) != N) fail("wide_residual_readout.read_logit: not [" + std::to_string(N) + "]");
    head_read.resize(N);
    for (int s = 0; s < N; ++s) head_read[s] = sigmoidf(hr[s]);
  }

  blocks.resize(c.blocks.size());
  for (size_t bi = 0; bi < c.blocks.size(); ++bi) {
    const Block &b = c.blocks[bi];
    BlockW &bw = blocks[bi];
    bw.mixer = b.mixer;
    bw.ffn = b.ffn;
    const std::string at = "layers." + std::to_string(b.hf_mixer) + ".";
    bw.attn_norm = vec(at + "attention_norm.weight");
    bw.attn_c = conn(at + "attention_connection");
    if (b.mixer == Mixer::gdp) {
      GdpW &g = bw.gdp;
      const int h = c.gdp.qk_heads, dq = c.gdp.qk_dim, dv = c.gdp.v_dim, r = c.gdp.householder, vh = c.gdp.v_heads;
      g.wq = matq(at + "attention.wq.weight", h * dq, D);
      g.wk = matqr(at + "attention.wk.weight", r * h * dq, D, h, r, dq);
      g.wv = matqr(at + "attention.wv.weight", r * vh * dv, D, vh, r, dv);
      g.wo = matq(at + "attention.wo.weight", D, vh * dv);
      g.wgate = matq(at + "attention.wo_gate.weight", vh * dv, D);
      {
        const int C = h * dq + r * h * dq + r * vh * dv;
        const int ck = c.gdp.conv_kernel;
        g.conv.rows = C;
        g.conv.cols = ck;
        g.conv.bits.resize(static_cast<size_t>(C) * ck);
        auto copy_rows = [&](const Bf16Matrix &src, int dst_row) {
          std::memcpy(g.conv.bits.data() + static_cast<size_t>(dst_row) * ck, src.bits.data(), src.bits.size() * sizeof(uint16_t));
        };
        copy_rows(mat(at + "attention.q_conv1d.weight", h * dq, ck), 0);
        copy_rows(reorder_steps(mat(at + "attention.k_conv1d.weight", r * h * dq, ck), h, r, dq), h * dq);
        copy_rows(reorder_steps(mat(at + "attention.v_conv1d.weight", r * vh * dv, ck), vh, r, dv), h * dq + r * h * dq);
      }
      g.w_beta = matqr(at + "attention.w_beta.weight", r * h, D, h, r, 1);
      g.w_decay = matq(at + "attention.w_decay.weight", vh, D);
      g.neg_a = vec(at + "attention.decay.A_log");
      g.dt_bias = vec(at + "attention.decay.dt_bias");
      for (float &a : g.neg_a) a = -std::exp(a);
      g.o_norm = vec(at + "attention.o_norm.weight");
    } else {
      AttnW &a = bw.attn;
      a.wq = matq(at + "attention.wq.weight", c.n_heads * c.head_dim, D);
      a.wk = matq(at + "attention.wk.weight", c.head_dim, D);
      a.wv = matq(at + "attention.wv.weight", c.head_dim, D);
      a.wo = matq(at + "attention.wo.weight", D, c.n_heads * c.head_dim);
    }

    if (b.ffn == Ffn::none) continue;
    const std::string ff = "layers." + std::to_string(b.hf_ffn) + ".";
    bw.ffn_norm = vec(ff + "ffn_norm.weight");
    bw.ffn_c = conn(ff + "ffn_connection");
    if (b.ffn == Ffn::dense) {
      bw.dense.w1 = matq(ff + "ffn.ffn.w1.weight", c.dense_ffn, D);
      bw.dense.w2 = matq(ff + "ffn.ffn.w2.weight", D, c.dense_ffn);
    } else {
      MoeW &m = bw.moe;
      m.hf_layer = b.hf_ffn;
      const int E = c.moe.experts, H = c.moe.hidden, L = c.moe.latent;
      if (!opts.expert_override_dir.empty()) {
        const std::string fo = opts.expert_override_dir + "/layers." + std::to_string(b.hf_ffn) + ".experts.bin";
        std::ifstream tf(fo, std::ios::binary);
        if (tf.good()) m.override_file = fo;
      }
      {
        const auto sr = vec(ff + "shortcut_moe_reader.read_logit");
        if (static_cast<int>(sr.size()) != N) fail(ff + "shortcut_moe_reader.read_logit: not [" + std::to_string(N) + "]");
        bw.shortcut_read.resize(N);
        for (int s = 0; s < N; ++s) bw.shortcut_read[s] = sigmoidf(sr[s]);
      }
      bw.shortcut_norm = vec(ff + "shortcut_moe_pre_norm.weight");
      m.gate = mat(ff + "gate.weight", E, D);
      m.bias = vec(ff + "router_biases");
      m.down = matq(ff + "routed_expert_down_proj.weight", L, D);
      m.up = matq(ff + "routed_expert_up_proj.weight", D, L);
      m.routed_norm = vec(ff + "routed_expert_norm.weight");
      m.shared_w1 = matq(ff + "shared_experts.w1.weight", H, D);
      m.shared_w2 = matq(ff + "shared_experts.w2.weight", D, H);
      params += static_cast<int64_t>(E) * (2 * static_cast<int64_t>(H) * L);
      stats.expert_bytes += static_cast<size_t>(E) * (static_cast<size_t>(H) * L + static_cast<size_t>(H) * L / 16);
      if (opts.preload_experts) {
        m.experts.resize(E);
        for (int e = 0; e < E; ++e) {
          if (!m.override_file.empty()) m.experts[e].read_override(m.override_file, e, E, H, L);
          else m.experts[e].read(reader, b.hf_ffn, e);
        }
      }
    }
  }
  stats.dense_bytes = dense_bytes;
  stats.parameters = params;
  stats.blocks = static_cast<int>(c.blocks.size());
  stats.gdp_layers = c.n_gdp;
  stats.full_layers = c.n_full;
  stats.moe_layers = c.n_moe;
  stats.dense_layers = c.n_dense;
  stats.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  alloc_scratch();
  gdn.resize(c.blocks.size());
  kv.resize(c.blocks.size());
  for (size_t bi = 0; bi < c.blocks.size(); ++bi) {
    const Block &b = c.blocks[bi];
    if (b.mixer == Mixer::gdp) {
      const int h = c.gdp.qk_heads, dq = c.gdp.qk_dim, dv = c.gdp.v_dim, r = c.gdp.householder, vh = c.gdp.v_heads;
      gdn[bi].S.assign(static_cast<size_t>(h) * dq * dq, 0.0f);
      gdn[bi].hist.assign(static_cast<size_t>(c.gdp.conv_kernel - 1) * (h * dq + r * h * dq + r * vh * dv), 0.0f);
    } else {
      kv[bi].k.assign(static_cast<size_t>(opts.max_context) * c.head_dim, 0.0f);
      kv[bi].v.assign(static_cast<size_t>(opts.max_context) * c.head_dim, 0.0f);
    }
  }
}

void Model::Impl::alloc_scratch() {
  const Config &c = cfg;
  const int D = c.dim, N = c.n_streams, h = c.gdp.qk_heads, dq = c.gdp.qk_dim, dv = c.gdp.v_dim, r = c.gdp.householder, vh = c.gdp.v_heads;
  const int C = h * dq + r * h * dq + r * vh * dv;
  streams.assign(static_cast<size_t>(N) * D, 0.0f);
  x.assign(D, 0.0f);
  attn_in.assign(D, 0.0f);
  shortcut.assign(D, 0.0f);
  attn_out.assign(D, 0.0f);
  ffn_in.assign(D, 0.0f);
  ffn_out.assign(D, 0.0f);
  qbuf.assign(std::max(h * dq, c.n_heads * c.head_dim), 0.0f);
  kbuf.assign(std::max(r * h * dq, c.head_dim), 0.0f);
  vbuf.assign(std::max(r * vh * dv, c.head_dim), 0.0f);
  betabuf.assign(r * h, 0.0f);
  decbuf.assign(h, 0.0f);
  gatebuf.assign(h * dv, 0.0f);
  mixed.assign(C, 0.0f);
  cur.assign(C, 0.0f);
  out_gdp.assign(h * dv, 0.0f);
  delta.assign(static_cast<size_t>(h) * dq, 0.0f);
  scores.assign(static_cast<size_t>(c.n_heads) * opts.max_context, 0.0f);
  obuf.assign(c.n_heads * c.head_dim, 0.0f);
  {
    const int max_cols = std::max({c.dim, c.dense_ffn, c.moe.hidden, c.moe.latent, c.head_dim, c.moe.latent});
    act_q.assign(max_cols, 0);
    act_d.assign(max_cols / 32, 0.0f);
  }
  logits.assign(c.vocab, 0.0f);
  moe_scores.assign(c.moe.experts, 0.0f);
  moe_keys.assign(c.moe.experts, 0.0f);
  moe_ids.assign(c.moe.topk, 0);
  moe_used.assign(c.moe.experts, 0);
  moe_w.assign(c.moe.topk, 0.0f);
  latent.assign(c.moe.latent, 0.0f);
  routed.assign(c.moe.latent, 0.0f);
  tmp_l.assign(c.moe.latent, 0.0f);
  hidden.assign(std::max(c.dense_ffn, c.moe.hidden), 0.0f);
  tmp_big.assign(std::max(c.dense_ffn, c.moe.hidden), 0.0f);
  routed_out.assign(D, 0.0f);
  shared_out.assign(D, 0.0f);
}

void Model::Impl::reset() {
  pos = 0;
  for (auto &g : gdn) {
    std::fill(g.S.begin(), g.S.end(), 0.0f);
    std::fill(g.hist.begin(), g.hist.end(), 0.0f);
  }
  for (auto &k : kv) {
    std::fill(k.k.begin(), k.k.end(), 0.0f);
    std::fill(k.v.begin(), k.v.end(), 0.0f);
  }
}

void Model::Impl::rms_norm(const float *x, int n, float eps, const float *w, float *y) {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += static_cast<double>(x[i] * x[i]);
  const float mean = static_cast<float>(sum / n);
  const float scale = 1.0f / std::sqrt(mean + eps);
  for (int i = 0; i < n; ++i) {
    const float t = x[i] * scale;
    y[i] = w != nullptr ? t * w[i] : t;
  }
}

float Model::Impl::l2_norm_scale(const float *x, int n, float eps) {
  double sum = 0.0;
  for (int i = 0; i < n; ++i) sum += static_cast<double>(x[i] * x[i]);
  const float mean = static_cast<float>(sum / n);
  const float scale = 1.0f / std::sqrt(mean + eps / static_cast<float>(n));
  return scale * (1.0f / std::sqrt(static_cast<float>(n)));
}

void Model::Impl::read_norm(const std::vector<float> &read, const std::vector<float> &norm, float *out) {
  const int D = cfg.dim, N = cfg.n_streams;
  for (int i = 0; i < D; ++i) {
    float v = 0.0f;
    for (int s = 0; s < N; ++s) v += read[s] * streams[static_cast<size_t>(s) * D + i];
    x[i] = v;
  }
  rms_norm(x.data(), D, static_cast<float>(cfg.norm_eps), norm.data(), out);
}

void Model::Impl::matvec(const Bf16Matrix &w, const float *x, float *y) {
  const int n = w.rows, k = w.cols;
  if (!w.q8.empty()) {
    // reference CUDA MMVQ of a Q8_0 matrix: Q8_1-quantised activations, integer dot per 32-block,
    // then (d_w * d_x) * sum; accumulated in F32.
    const int nb = k / 32;
    quantize_act_q8_1(x, k, act_q.data(), act_d.data());
    const int8_t *wc = w.q8.data();
    const uint16_t *ws = w.q8_scale.data();
    const int8_t *xq = act_q.data();
    const float *xd = act_d.data();
    pool->run(n, [&](int r) {
      const int8_t *row = wc + static_cast<size_t>(r) * k;
      const uint16_t *sc = ws + static_cast<size_t>(r) * nb;
      float acc = 0.0f;
      for (int b = 0; b < nb; ++b) {
        int sumi = 0;
        const int8_t *wr = row + b * 32;
        const int8_t *xr = xq + b * 32;
        for (int i = 0; i < 32; ++i) sumi += static_cast<int>(wr[i]) * static_cast<int>(xr[i]);
        acc += (f16_to_f32(sc[b]) * xd[b]) * static_cast<float>(sumi);
      }
      y[r] = acc;
    });
    return;
  }
  if (!w.f32.empty()) {
    const float *mat = w.f32.data();
    pool->run(n, [&](int r) {
      const float *row = mat + static_cast<size_t>(r) * k;
      float acc = 0.0f;
      for (int i = 0; i < k; ++i) acc += row[i] * x[i];
      y[r] = acc;
    });
    return;
  }
  const uint16_t *bits = w.bits.data();
  pool->run(n, [&](int r) {
    const uint16_t *row = bits + static_cast<size_t>(r) * k;
    float acc = 0.0f;
    for (int i = 0; i < k; ++i) acc += bf16_to_f32(row[i]) * x[i];
    y[r] = acc;
  });
}

void Model::Impl::matvec_mxfp4(const uint8_t *packed, const uint8_t *scale, int rows, int cols, const float *x, float *y) {
  const int blocks = cols / 32;
  if (opts.q8_dense) {
    // reference CUDA MMVQ of MXFP4 experts: Q8_1 activations, dp4a with the doubled kvalues,
    // d = e8m0(e) * 0.5 * d_x; our e8m0_to_f32(e) already is 2^(e-128) = e8m0 * 0.5.
    quantize_act_q8_1(x, cols, act_q.data(), act_d.data());
    const int8_t *xq = act_q.data();
    const float *xd = act_d.data();
    pool->run(rows, [&](int r) {
      const uint8_t *p = packed + static_cast<size_t>(r) * (cols / 2);
      const uint8_t *s = scale + static_cast<size_t>(r) * blocks;
      float acc = 0.0f;
      for (int b = 0; b < blocks; ++b) {
        const float d = e8m0_to_f32(s[b]) * xd[b];
        const uint8_t *pb = p + b * 16;
        const int8_t *xr = xq + b * 32;
        int sumi = 0;
        for (int k = 0; k < 16; ++k) {
          const uint8_t byte = pb[k];
          sumi += static_cast<int>(kMxfp4Int[byte & 0x0Fu]) * static_cast<int>(xr[2 * k]) +
                  static_cast<int>(kMxfp4Int[byte >> 4]) * static_cast<int>(xr[2 * k + 1]);
        }
        acc += d * static_cast<float>(sumi);
      }
      y[r] = acc;
    });
    return;
  }
  pool->run(rows, [&](int r) {
    const uint8_t *p = packed + static_cast<size_t>(r) * (cols / 2);
    const uint8_t *s = scale + static_cast<size_t>(r) * blocks;
    float acc = 0.0f;
    for (int b = 0; b < blocks; ++b) {
      const float d = e8m0_to_f32(s[b]);
      const uint8_t *pb = p + b * 16;
      const float *xb = x + b * 32;
      for (int k = 0; k < 16; ++k) {
        const uint8_t byte = pb[k];
        acc += (d * kMxfp4Values[byte & 0x0Fu]) * xb[2 * k] + (d * kMxfp4Values[byte >> 4]) * xb[2 * k + 1];
      }
    }
    y[r] = acc;
  });
}

void Model::Impl::gdp_layer(const BlockW &bw, int bi, const float *x_in, float *y) {
  const Config &c = cfg;
  const Gdp &g = c.gdp;
  const GdpW &w = bw.gdp;
  const int h = g.qk_heads, dq = g.qk_dim, dv = g.v_dim, r = g.householder, vh = g.v_heads, ck = g.conv_kernel;
  const int C = h * dq + r * h * dq + r * vh * dv;
  GdnState &st = gdn[bi];

  matvec(w.wq, x_in, qbuf.data());
  matvec(w.wk, x_in, kbuf.data());
  matvec(w.wv, x_in, vbuf.data());
  matvec(w.w_beta, x_in, betabuf.data());
  matvec(w.w_decay, x_in, decbuf.data());
  matvec(w.wgate, x_in, gatebuf.data());

  // channel order of the reference: q | k (step-major) | v (step-major)
  std::memcpy(cur.data(), qbuf.data(), sizeof(float) * h * dq);
  std::memcpy(cur.data() + h * dq, kbuf.data(), sizeof(float) * r * h * dq);
  std::memcpy(cur.data() + h * dq + r * h * dq, vbuf.data(), sizeof(float) * r * vh * dv);

  // causal depthwise conv then SiLU; the history shifts in the same pass (one column per task)
  pool->run(C, [&](int ch) {
    const uint16_t *wr = w.conv.bits.data() + static_cast<size_t>(ch) * ck;
    float s = 0.0f;
    for (int j = 0; j < ck - 1; ++j) s += bf16_to_f32(wr[j]) * st.hist[static_cast<size_t>(ck - 2 - j) * C + ch];
    s += bf16_to_f32(wr[ck - 1]) * cur[ch];
    mixed[ch] = siluf(s);
    for (int q = ck - 2; q >= 1; --q) st.hist[static_cast<size_t>(q) * C + ch] = st.hist[static_cast<size_t>(q - 1) * C + ch];
    st.hist[ch] = cur[ch];
  });

  const int k_off = h * dq, v_off = h * dq + r * h * dq;
  // q: head-major, L2-normalized; placed at the last Householder step
  pool->run(h, [&](int head) {
    const float *src = mixed.data() + static_cast<size_t>(head) * dq;  // q: offset 0, head-major
    const float sc = l2_norm_scale(src, dq, 1e-6f);
    float *dst = qbuf.data() + static_cast<size_t>(head) * dq;
    for (int i = 0; i < dq; ++i) dst[i] = src[i] * sc;
  });
  // k: [step][head][dq], L2-normalized
  pool->run(r * h, [&](int sh) {
    const int step = sh / h, head = sh % h;
    const float *src = mixed.data() + k_off + (static_cast<size_t>(step) * h + head) * dq;
    const float sc = l2_norm_scale(src, dq, 1e-6f);
    float *dst = kbuf.data() + (static_cast<size_t>(step) * h + head) * dq;
    for (int i = 0; i < dq; ++i) dst[i] = src[i] * sc;
  });
  // v: [step][head][dv], no norm
  std::memcpy(vbuf.data(), mixed.data() + v_off, sizeof(float) * r * vh * dv);

  // decay factor of the first step: exp(softplus(w_decay x + dt_bias) * (-exp(A_log)))
  for (int head = 0; head < h; ++head)
    decbuf[head] = std::exp(softplusf(decbuf[head] + w.dt_bias[head]) * w.neg_a[head]);
  for (int i = 0; i < r * h; ++i) betabuf[i] = sigmoidf(betabuf[i]);

  if (debug) {
    float mn = decbuf[0], mx = decbuf[0];
    for (int hh = 1; hh < h; ++hh) { mn = std::min(mn, decbuf[hh]); mx = std::max(mx, decbuf[hh]); }
    float smax = 0.0f; int snan = 0;
    for (float v : st.S) { if (!std::isfinite(v)) ++snan; smax = std::max(smax, std::fabs(v)); }
    std::printf("  [dbg] blk %d gdp decay=[%.4g,%.4g] state_max=%.4g nonfinite=%d\n", bi, mn, mx, smax, snan);
  }
  const float inv_sqrt_dq = 1.0f / std::sqrt(static_cast<float>(dq));
  pool->run(h, [&](int head) {
    float *M = st.S.data() + static_cast<size_t>(head) * dq * dq;  // M[j*dq + i] = S[i][j]
    float *delta = this->delta.data() + static_cast<size_t>(head) * dq;
    float *outh = out_gdp.data() + static_cast<size_t>(head) * dv;
    for (int step = 0; step < r; ++step) {
      if (step == 0) {
        const float decay = decbuf[head];
        if (decay != 1.0f)
          for (int q = 0; q < dq * dq; ++q) M[q] *= decay;
      }
      const float *kk = kbuf.data() + (static_cast<size_t>(step) * h + head) * dq;
      const float *vv = vbuf.data() + (static_cast<size_t>(step) * h + head) * dv;
      const float bs = betabuf[static_cast<size_t>(step) * h + head];
      for (int j = 0; j < dq; ++j) {
        const float *Mj = M + static_cast<size_t>(j) * dq;
        float sum = 0.0f;
        for (int i = 0; i < dq; ++i) sum += Mj[i] * kk[i];
        const float vj = j < dv ? vv[j] : 0.0f;
        delta[j] = (vj - sum) * bs;
      }
      for (int j = 0; j < dq; ++j) {
        const float dj = delta[j];
        float *Mj = M + static_cast<size_t>(j) * dq;
        for (int i = 0; i < dq; ++i) Mj[i] += kk[i] * dj;
      }
    }
    const float *qq = qbuf.data() + static_cast<size_t>(head) * dq;
    for (int j = 0; j < dv; ++j) {
      const float *Mj = M + static_cast<size_t>(j) * dq;
      float sum = 0.0f;
      for (int i = 0; i < dq; ++i) sum += Mj[i] * qq[i];
      outh[j] = sum * inv_sqrt_dq;
    }
  });

  // output gate (mamba2), per-head RMSNorm over v, gain, then wo
  for (int i = 0; i < h * dv; ++i) out_gdp[i] *= siluf(gatebuf[i]);
  pool->run(h, [&](int head) {
    float *o = out_gdp.data() + static_cast<size_t>(head) * dv;
    double sum = 0.0;
    for (int j = 0; j < dv; ++j) sum += static_cast<double>(o[j] * o[j]);
    const float mean = static_cast<float>(sum / dv);
    const float sc = 1.0f / std::sqrt(mean + static_cast<float>(c.norm_eps));
    for (int j = 0; j < dv; ++j) o[j] = (o[j] * sc) * w.o_norm[static_cast<size_t>(head) * dv + j];
  });
  matvec(w.wo, out_gdp.data(), y);
}

void Model::Impl::attn_layer(const BlockW &bw, int bi, const float *x_in, float *y) {
  const Config &c = cfg;
  const int hd = c.head_dim, nh = c.n_heads;
  matvec(bw.attn.wq, x_in, qbuf.data());
  matvec(bw.attn.wk, x_in, kbuf.data());
  matvec(bw.attn.wv, x_in, vbuf.data());

  const int at = pos;
  KvState &ks = kv[bi];
  auto rnd = [&](float f) { return opts.kv_f16 ? f16_to_f32(f32_to_f16(f)) : f; };
  for (int i = 0; i < hd; ++i) {
    ks.k[static_cast<size_t>(at) * hd + i] = rnd(kbuf[i]);
    ks.v[static_cast<size_t>(at) * hd + i] = rnd(vbuf[i]);
  }
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const float *kdata = ks.k.data(), *vdata = ks.v.data();
  pool->run(nh, [&](int head) {
    const float *qh = qbuf.data() + static_cast<size_t>(head) * hd;
    float *sc = scores.data() + static_cast<size_t>(head) * opts.max_context;
    float mx = -std::numeric_limits<float>::infinity();
    for (int j = 0; j <= at; ++j) {
      const float *kj = kdata + static_cast<size_t>(j) * hd;
      float d = 0.0f;
      for (int i = 0; i < hd; ++i) d += qh[i] * kj[i];
      const float s = d * scale;
      sc[j] = s;
      if (s > mx) mx = s;
    }
    double sum = 0.0;
    for (int j = 0; j <= at; ++j) {
      const float e = std::exp(sc[j] - mx);
      sc[j] = e;
      sum += e;
    }
    const float inv = static_cast<float>(1.0 / sum);
    float *oh = obuf.data() + static_cast<size_t>(head) * hd;
    for (int i = 0; i < hd; ++i) oh[i] = 0.0f;
    for (int j = 0; j <= at; ++j) {
      const float p = sc[j] * inv;
      const float *vj = vdata + static_cast<size_t>(j) * hd;
      for (int i = 0; i < hd; ++i) oh[i] += p * vj[i];
    }
  });
  matvec(bw.attn.wo, obuf.data(), y);
}

void Model::Impl::moe_layer(BlockW &bw, const float *ffn_in, const float *shortcut, float *y) {
  const Config &c = cfg;
  MoeW &m = bw.moe;
  const int E = c.moe.experts, K = c.moe.topk, D = c.dim, L = c.moe.latent, H = c.moe.hidden;
  const float scale = static_cast<float>(c.moe.routed_scale);
  const float clamp = static_cast<float>(c.clamp_scale);

  matvec(m.gate, shortcut, logits.data());  // [E]
  if (debug) {
    float mx = 0.0f; int nan = 0;
    for (int e = 0; e < E; ++e) { if (!std::isfinite(logits[e])) ++nan; mx = std::max(mx, std::fabs(logits[e])); }
    std::printf("  [dbg] router: max=%.6g nonfinite=%d\n", mx, nan);
  }
  for (int e = 0; e < E; ++e) {
    const float logit = logits[e];
    const float score = sigmoidf(logit);
    moe_scores[e] = score;
    float key = logit;
    if (!c.moe.bias_on_logits) key = score;
    if (c.moe.use_bias && e < static_cast<int>(m.bias.size())) key += m.bias[e];
    moe_keys[e] = key;
  }
  // top-k on the keys; equal keys prefer the lower expert id (vLLM's packed key order)
  std::fill(moe_used.begin(), moe_used.end(), 0);
  double wsum = 0.0;
  for (int k = 0; k < K; ++k) {
    int best = -1;
    float best_key = -std::numeric_limits<float>::infinity();
    for (int e = 0; e < E; ++e) {
      if (!moe_used[e] && moe_keys[e] > best_key) {
        best_key = moe_keys[e];
        best = e;
      }
    }
    if (best < 0) fail("router: no expert left for top-k");
    moe_used[best] = 1;
    moe_ids[k] = best;
    moe_w[k] = moe_scores[best];
    wsum += moe_w[k];
  }
  if (c.moe.norm_topk) {
    if (wsum <= 0.0) fail("router: zero weight sum");
    for (int k = 0; k < K; ++k) moe_w[k] = static_cast<float>(moe_w[k] / wsum) * scale;
  } else {
    for (int k = 0; k < K; ++k) moe_w[k] = moe_w[k] * scale;
  }

  matvec(m.down, shortcut, latent.data());  // routed input [L]
  if (debug) dbg("latent_in", latent.data(), L, -2);
  std::fill(routed.begin(), routed.end(), 0.0f);
  for (int k = 0; k < K; ++k) {
    const int id = moe_ids[k];
    const ExpertMxfp4 *ex = nullptr;
    if (!m.experts.empty()) {
      ex = &m.experts[id];
    } else {
      if (!m.override_file.empty()) expert_scratch.read_override(m.override_file, id, E, H, L);
      else expert_scratch.read(reader, m.hf_layer, id);
      ex = &expert_scratch;
    }
    matvec_mxfp4(ex->w1.data(), ex->w1_scale.data(), H, L, latent.data(), hidden.data());
    if (debug) {
      float mx = 0.0f; int nan = 0;
      for (int i = 0; i < H; ++i) { if (!std::isfinite(hidden[i])) ++nan; mx = std::max(mx, std::fabs(hidden[i])); }
      std::printf("  [dbg] expert k=%d id=%d w=%.4g w1_max=%.4g nonfinite=%d\n", k, id, static_cast<double>(moe_w[k]), mx, nan);
    }
    for (int i = 0; i < H; ++i) hidden[i] = clamped_relu2(hidden[i], clamp);
    matvec_mxfp4(ex->w2.data(), ex->w2_scale.data(), L, H, hidden.data(), tmp_l.data());
    if (debug) dbg("expert_out", tmp_l.data(), L, -2);
    const float w = moe_w[k];
    for (int j = 0; j < L; ++j) routed[j] += w * tmp_l[j];
  }
  if (debug) dbg("routed_sum", routed.data(), L, -2);
  rms_norm(routed.data(), L, static_cast<float>(c.norm_eps), m.routed_norm.data(), tmp_l.data());
  matvec(m.up, tmp_l.data(), routed_out.data());  // [D]

  matvec(m.shared_w1, ffn_in, hidden.data());  // [H]
  for (int i = 0; i < H; ++i) hidden[i] = clamped_relu2(hidden[i], clamp);
  matvec(m.shared_w2, hidden.data(), shared_out.data());  // [D]
  for (int i = 0; i < D; ++i) y[i] = routed_out[i] + shared_out[i];
}

std::vector<float> Model::Impl::step(int32_t tok) {
  const Config &c = cfg;
  const int D = c.dim, N = c.n_streams;
  if (tok < 0 || tok >= c.vocab) fail("token id " + std::to_string(tok) + " out of range");
  if (pos >= opts.max_context)
    fail("context " + std::to_string(pos) + " exceeds the dense attention limit " + std::to_string(opts.max_context) +
         " (the sparse indexer is not implemented yet)");

  if (!embed.f32.empty()) {
    const float *erow = embed.f32.data() + static_cast<size_t>(tok) * D;
    for (int i = 0; i < D; ++i)
      for (int s = 0; s < N; ++s) streams[static_cast<size_t>(s) * D + i] = erow[i];
  } else {
    const uint16_t *erow = embed.bits.data() + static_cast<size_t>(tok) * D;
    for (int i = 0; i < D; ++i) {
      const float v = bf16_to_f32(erow[i]);
      for (int s = 0; s < N; ++s) streams[static_cast<size_t>(s) * D + i] = v;
    }
  }

  if (debug) dbg("embed", streams.data(), D, -1);
  for (size_t bi = 0; bi < blocks.size(); ++bi) {
    BlockW &bw = blocks[bi];
    read_norm(bw.attn_c.read, bw.attn_norm, attn_in.data());
    if (debug) dbg("attn_in", attn_in.data(), D, static_cast<int>(bi));
    if (bw.ffn == Ffn::moe) read_norm(bw.shortcut_read, bw.shortcut_norm, shortcut.data());
    if (bw.mixer == Mixer::gdp) gdp_layer(bw, static_cast<int>(bi), attn_in.data(), attn_out.data());
    else attn_layer(bw, static_cast<int>(bi), attn_in.data(), attn_out.data());
    if (debug) dbg("mixer", attn_out.data(), D, static_cast<int>(bi));
    for (int s = 0; s < N; ++s) {
      const float ret = bw.attn_c.retain[s], wr = bw.attn_c.write[s];
      float *st = streams.data() + static_cast<size_t>(s) * D;
      for (int i = 0; i < D; ++i) st[i] = ret * st[i] + wr * attn_out[i];
    }
    if (bw.ffn != Ffn::none) {
      if (debug) dbg("streams", streams.data(), N * D, static_cast<int>(bi));
      read_norm(bw.ffn_c.read, bw.ffn_norm, ffn_in.data());
      if (debug) dbg("ffn_in", ffn_in.data(), D, static_cast<int>(bi));
      if (bw.ffn == Ffn::dense) {
        matvec(bw.dense.w1, ffn_in.data(), tmp_big.data());
        for (int i = 0; i < c.dense_ffn; ++i) tmp_big[i] = clamped_relu2(tmp_big[i], static_cast<float>(c.clamp_scale));
        matvec(bw.dense.w2, tmp_big.data(), ffn_out.data());
      } else {
        if (debug) dbg("shortcut", shortcut.data(), D, static_cast<int>(bi));
        moe_layer(bw, ffn_in.data(), shortcut.data(), ffn_out.data());
      }
      if (debug) dbg("ffn_out", ffn_out.data(), D, static_cast<int>(bi));
      for (int s = 0; s < N; ++s) {
        const float ret = bw.ffn_c.retain[s], wr = bw.ffn_c.write[s];
        float *st = streams.data() + static_cast<size_t>(s) * D;
        for (int i = 0; i < D; ++i) st[i] = ret * st[i] + wr * ffn_out[i];
      }
    }
  }

  read_norm(head_read, out_norm, x.data());
  matvec(head, x.data(), logits.data());
  ++pos;
  return logits;
}

// ---------------------------------------------------------------------------------------------
// Model (public facade)

Model::Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Model::~Model() = default;
Model::Model(Model &&) noexcept = default;
Model &Model::operator=(Model &&) noexcept = default;

Model Model::open(const std::string &model_dir, const ModelOptions &opts) {
  return Model(std::make_unique<Impl>(model_dir, opts));
}

const Config &Model::config() const { return impl_->cfg; }
const ModelOptions &Model::options() const { return impl_->opts; }
const ModelStats &Model::stats() const { return impl_->stats; }
void Model::reset() { impl_->reset(); }
int Model::position() const { return impl_->pos; }

std::vector<float> Model::forward(const std::vector<int32_t> &tokens) {
  if (tokens.empty()) fail("forward: empty token list");
  std::vector<float> last;
  for (const int32_t t : tokens) last = impl_->step(t);
  return last;
}

std::vector<std::vector<float>> Model::forward_all(const std::vector<int32_t> &tokens) {
  std::vector<std::vector<float>> out;
  out.reserve(tokens.size());
  for (const int32_t t : tokens) out.push_back(impl_->step(t));
  return out;
}

int32_t Model::argmax(const std::vector<float> &logits) {
  if (logits.empty()) fail("argmax: empty logits");
  int32_t best = 0;
  float bv = logits[0];
  for (size_t i = 1; i < logits.size(); ++i)
    if (logits[i] > bv) {
      bv = logits[i];
      best = static_cast<int32_t>(i);
    }
  return best;
}

std::vector<std::string> Model::validate(const std::string &model_dir) {
  const Config cfg = Config::load(model_dir);
  CheckpointReader r(model_dir);
  return validate_checkpoint(cfg, r);
}

}  // namespace xenithium::arch::nemo
