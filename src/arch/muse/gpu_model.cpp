// Xenithium · muse arch: the B70 (SYCL) forward of Muse-Glimmer-1.5-30B from the `muse-text-w4g32` pack.
// Changed in 2026 by nxtlvltech: new file for the GPU path (not upstream; see NOTICE, CHANGES.md).
//
// This is the first GPU path (B70, one card, text only): the weights are read from the B-Line dense W4 ct_zp g32
// pack and dequantised on the fly in the kernels (gpu_kernels.cpp), the KV cache is F32, the prompt runs as causal
// chunks of `prefill_chunk` rows. It is the reference check for the engine/XMX path; the engine integration
// (src/arch/muse/engine_*, W4 XMX GEMM, served model) is separate.
#include "xenithium/arch/muse/gpu_model.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "gpu_kernels.hpp"
#include "xenithium/arch/muse/weights.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::muse {

namespace {

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("muse gpu: " + what); }

constexpr const char *kPrefix = "model.language_model.";
constexpr const char *kLayerNorms[4] = {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"};

struct MatDef {
  const char *name;
  int rows, cols;
};

MatDef mat_defs(int hidden, int q_dim, int kv_dim, int inter) {
  (void)hidden;
  return {};
}

}  // namespace

struct GpuModel::Impl {
  GpuOptions opts;
  Config cfg;
  GpuStats stats;
  model::Checkpoint ck;
  std::vector<int> fds;
  sycl::device dev;
  sycl::context ctx;
  sycl::queue q;
  std::vector<void *> owned;
  size_t device_bytes = 0;

  gpu::W4Mat embed, head;
  struct LayerW {
    gpu::W4Mat q, k, v, o, gate, mlp_gate, mlp_up, mlp_down;
    const float *in_norm = nullptr, *post_attn = nullptr, *pre_ffn = nullptr, *post_ffn = nullptr;
  };
  std::vector<LayerW> layers;
  float *final_norm = nullptr, *inv_freq = nullptr;

  std::vector<float *> kv_k, kv_v;
  std::vector<int64_t> caps;
  int64_t max_ctx = 8192, pos = 0;
  int rows_max = 1;

  float *h = nullptr, *normed = nullptr, *qbuf = nullptr, *kbuf = nullptr, *vbuf = nullptr, *gbuf = nullptr, *abuf = nullptr;
  float *obuf = nullptr, *fgate = nullptr, *fup = nullptr, *logits = nullptr;
  std::vector<float> logits_host;

  Impl(const std::string &dir, const GpuOptions &o) : opts(o), ck(model::Checkpoint::open(dir, false)) {
    cfg = Config::load(dir);
    stats.format = "w4g32";
    stats.layers = cfg.layers;
    stats.local_layers = cfg.n_local;
    stats.global_layers = cfg.n_global;
    if (cfg.head_dim != 128) fail("the GPU kernels are built for head_dim 128 (config has " + std::to_string(cfg.head_dim) + ")");
    if (cfg.heads % cfg.kv_heads) fail("num_attention_heads not a multiple of num_key_value_heads");
    max_ctx = opts.max_context > 0 ? opts.max_context : 8192;
    rows_max = std::max(1, std::min(256, opts.prefill_chunk));
    for (const auto &s : ck.shards()) {
      const int fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) fail(s.path + ": open: " + std::strerror(errno));
      fds.push_back(fd);
    }
    for (const auto &d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
      dev = d;
      break;
    }
    if (dev.get_info<sycl::info::device::name>().empty()) fail("no GPU visible (set ZE_AFFINITY_MASK / check the driver)");
    ctx = sycl::context(std::vector<sycl::device>{dev});
    q = sycl::queue(ctx, dev, sycl::property_list{sycl::property::queue::in_order()});
    const auto t0 = std::chrono::steady_clock::now();
    load_weights();
    stats.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    stats.weight_bytes = weight_bytes_;
    stats.device_bytes = device_bytes;
    kv_alloc();
    scratch_alloc();
    stats.device_bytes = device_bytes;
    pos = 0;
  }

  ~Impl() {
    try {
      q.wait();
    } catch (...) {
    }
    for (void *p : owned) sycl::free(p, q);
    for (int fd : fds) ::close(fd);
  }

  // ---- checkpoint access -------------------------------------------------------------------------------------------
  const model::TensorInfo &expect(const std::string &name, model::DType dt, const std::vector<int64_t> &shape) const {
    const model::TensorInfo *t = ck.find(name);
    if (!t) fail("missing tensor " + name);
    if (t->dtype != dt) fail(name + ": dtype " + t->dtype_str + ", expected " + std::string(model::dtype_name(dt)));
    if (t->shape != shape) fail(name + ": unexpected shape");
    return *t;
  }
  void pread_tensor(const std::string &name, void *dst, size_t bytes) const {
    const model::TensorInfo &t = ck.at(name);
    if (bytes > t.bytes) fail(name + ": read exceeds tensor");
    const int fd = fds[t.shard];
    uint8_t *p = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < bytes) {
      const ssize_t n = ::pread(fd, p + done, bytes - done, static_cast<off_t>(t.offset + done));
      if (n < 0) {
        if (errno == EINTR) continue;
        fail(name + ": pread: " + std::strerror(errno));
      }
      if (n == 0) fail(name + ": short read");
      done += static_cast<size_t>(n);
    }
  }
  std::vector<std::vector<uint8_t>> read_all(const std::vector<std::string> &names) const {
    std::vector<std::vector<uint8_t>> out(names.size());
    for (size_t i = 0; i < names.size(); ++i) out[i].resize(ck.at(names[i]).bytes);
    std::atomic<size_t> next{0};
    auto worker = [&]() {
      for (;;) {
        const size_t i = next.fetch_add(1);
        if (i >= names.size()) break;
        pread_tensor(names[i], out[i].data(), out[i].size());
      }
    };
    const int nt = static_cast<int>(std::min<size_t>(names.size(), 24));
    std::vector<std::thread> th;
    th.reserve(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) th.emplace_back(worker);
    for (auto &t : th) t.join();
    return out;
  }
  void *upload(const void *src, size_t bytes) {
    void *d = sycl::malloc_device(bytes, q);
    if (!d) fail("device allocation of " + std::to_string(bytes) + " bytes failed (" + std::to_string(device_bytes) + " bytes so far)");
    owned.push_back(d);
    device_bytes += bytes;
    q.memcpy(d, src, bytes);
    q.wait();
    return d;
  }
  gpu::W4Mat w4_from(const std::string &prefix, int rows, int cols) {
    const int k8 = cols / 8, kb = cols / 32;
    const auto &p = expect(prefix + ".weight_packed", model::DType::i32, {rows, k8});
    const auto &s = expect(prefix + ".weight_scale", model::DType::f16, {rows, kb});
    const auto &z = expect(prefix + ".weight_zero_point", model::DType::i32, {rows / 8, kb});
    const auto &sh = expect(prefix + ".weight_shape", model::DType::i32, {2});
    int32_t sv[2] = {0, 0};
    pread_tensor(prefix + ".weight_shape", sv, sizeof sv);
    if (sv[0] != rows || sv[1] != cols) fail(prefix + ".weight_shape: [" + std::to_string(sv[0]) + "," + std::to_string(sv[1]) + "]");
    auto bufs = read_all({p.name, s.name, z.name});
    gpu::W4Mat m;
    m.n = rows;
    m.k = cols;
    m.codes = static_cast<const uint32_t *>(upload(bufs[0].data(), bufs[0].size()));
    m.scale = static_cast<const sycl::half *>(upload(bufs[1].data(), bufs[1].size()));
    m.zp = static_cast<const uint32_t *>(upload(bufs[2].data(), bufs[2].size()));
    weight_bytes_ += p.bytes + s.bytes + z.bytes;
    params_ += static_cast<int64_t>(rows) * cols;
    (void)sh;
    return m;
  }
  float *norm_from(const std::string &name, bool centered) {
    const int D = cfg.hidden;
    expect(name, model::DType::bf16, {D});
    auto buf = read_all({name});
    std::vector<float> g(static_cast<size_t>(D));
    const uint16_t *bits = reinterpret_cast<const uint16_t *>(buf[0].data());
    for (int i = 0; i < D; ++i) g[static_cast<size_t>(i)] = bf16_to_f32(bits[i]) + (centered ? 1.0f : 0.0f);
    weight_bytes_ += static_cast<size_t>(D) * 2;
    params_ += D;
    return static_cast<float *>(upload(g.data(), g.size() * sizeof(float)));
  }

  size_t weight_bytes_ = 0;
  int64_t params_ = 0;

  void load_weights() {
    const int D = cfg.hidden, H = cfg.heads, KVH = cfg.kv_heads, HD = cfg.head_dim, I = cfg.intermediate, V = cfg.vocab;
    const int QD = H * HD, KVD = KVH * HD;
    const std::string P = kPrefix;
    embed = w4_from(P + "embed_tokens", V, D);
    head = w4_from("lm_head", V, D);
    final_norm = norm_from(P + "norm.weight", false);

    layers.resize(static_cast<size_t>(cfg.layers));
    for (int L = 0; L < cfg.layers; ++L) {
      const std::string LP = P + "layers." + std::to_string(L) + ".";
      const MatDef md[8] = {{"self_attn.q_proj", QD, D}, {"self_attn.k_proj", KVD, D}, {"self_attn.v_proj", KVD, D},
                            {"self_attn.o_proj", D, QD}, {"self_attn.gate_proj", QD, D}, {"mlp.gate_proj", I, D},
                            {"mlp.up_proj", I, D}, {"mlp.down_proj", D, I}};
      std::vector<std::string> names;
      for (const MatDef &m : md) {
        const std::string pre = LP + m.name;
        const int k8 = m.cols / 8, kb = m.cols / 32;
        expect(pre + ".weight_packed", model::DType::i32, {m.rows, k8});
        expect(pre + ".weight_scale", model::DType::f16, {m.rows, kb});
        expect(pre + ".weight_zero_point", model::DType::i32, {m.rows / 8, kb});
        expect(pre + ".weight_shape", model::DType::i32, {2});
        names.push_back(pre + ".weight_packed");
        names.push_back(pre + ".weight_scale");
        names.push_back(pre + ".weight_zero_point");
      }
      for (const char *n : kLayerNorms) {
        expect(LP + n + ".weight", model::DType::bf16, {D});
        names.push_back(LP + n + ".weight");
      }
      auto bufs = read_all(names);
      LayerW &lw = layers[static_cast<size_t>(L)];
      gpu::W4Mat *mats[8] = {&lw.q, &lw.k, &lw.v, &lw.o, &lw.gate, &lw.mlp_gate, &lw.mlp_up, &lw.mlp_down};
      for (int mi = 0; mi < 8; ++mi) {
        const size_t b = static_cast<size_t>(mi) * 3;
        gpu::W4Mat &m = *mats[mi];
        m.n = md[mi].rows;
        m.k = md[mi].cols;
        m.codes = static_cast<const uint32_t *>(upload(bufs[b].data(), bufs[b].size()));
        m.scale = static_cast<const sycl::half *>(upload(bufs[b + 1].data(), bufs[b + 1].size()));
        m.zp = static_cast<const uint32_t *>(upload(bufs[b + 2].data(), bufs[b + 2].size()));
        weight_bytes_ += bufs[b].size() + bufs[b + 1].size() + bufs[b + 2].size();
        params_ += static_cast<int64_t>(m.n) * m.k;
      }
      float *gains[4] = {nullptr, nullptr, nullptr, nullptr};
      for (int ni = 0; ni < 4; ++ni) {
        const std::vector<uint8_t> &buf = bufs[static_cast<size_t>(24 + ni)];
        std::vector<float> g(static_cast<size_t>(D));
        const uint16_t *bits = reinterpret_cast<const uint16_t *>(buf.data());
        for (int i = 0; i < D; ++i) g[static_cast<size_t>(i)] = bf16_to_f32(bits[i]) + 1.0f;
        gains[ni] = static_cast<float *>(upload(g.data(), g.size() * sizeof(float)));
        weight_bytes_ += static_cast<size_t>(D) * 2;
        params_ += D;
      }
      lw.in_norm = gains[0];
      lw.post_attn = gains[1];
      lw.pre_ffn = gains[2];
      lw.post_ffn = gains[3];
      if (L % 8 == 0 || L == cfg.layers - 1) {
        std::printf("  loaded layer %2d/%d (%.2f GB on card, %.0f s)\n", L + 1, cfg.layers, device_bytes / 1e9, stats.load_seconds);
        std::fflush(stdout);
      }
    }
    std::vector<float> inv(static_cast<size_t>(HD / 2));
    for (int j = 0; j < HD / 2; ++j) inv[static_cast<size_t>(j)] = 1.0f / std::pow(cfg.rope_theta, static_cast<float>(2 * j) / static_cast<float>(HD));
    inv_freq = static_cast<float *>(upload(inv.data(), inv.size() * sizeof(float)));
    stats.parameters = params_;
  }

  void kv_alloc() {
    const int KVH = cfg.kv_heads, HD = cfg.head_dim;
    const int64_t local_cap = std::min<int64_t>(cfg.sliding_window, max_ctx);
    kv_k.resize(static_cast<size_t>(cfg.layers));
    kv_v.resize(static_cast<size_t>(cfg.layers));
    caps.assign(static_cast<size_t>(cfg.layers), max_ctx);
    for (int l = 0; l < cfg.layers; ++l) {
      const bool local = cfg.local[static_cast<size_t>(l)] != 0;
      const int64_t cap = local ? local_cap : max_ctx;
      caps[static_cast<size_t>(l)] = cap;
      const size_t n = static_cast<size_t>(cap) * KVH * HD;
      kv_k[static_cast<size_t>(l)] = static_cast<float *>(alloc(n * sizeof(float)));
      kv_v[static_cast<size_t>(l)] = static_cast<float *>(alloc(n * sizeof(float)));
      stats.kv_bytes += static_cast<int64_t>(n * 2 * sizeof(float));
    }
  }
  float *alloc(size_t bytes) {
    void *d = sycl::malloc_device(bytes, q);
    if (!d) fail("device allocation of " + std::to_string(bytes) + " bytes failed (" + std::to_string(device_bytes) + " bytes so far)");
    owned.push_back(d);
    device_bytes += bytes;
    return static_cast<float *>(d);
  }
  void scratch_alloc() {
    const int D = cfg.hidden, QD = cfg.heads * cfg.head_dim, KVD = cfg.kv_heads * cfg.head_dim, I = cfg.intermediate, V = cfg.vocab;
    const size_t R = static_cast<size_t>(rows_max);
    h = alloc(R * D * sizeof(float));
    normed = alloc(R * D * sizeof(float));
    qbuf = alloc(R * QD * sizeof(float));
    kbuf = alloc(R * KVD * sizeof(float));
    vbuf = alloc(R * KVD * sizeof(float));
    gbuf = alloc(R * QD * sizeof(float));
    abuf = alloc(R * QD * sizeof(float));
    obuf = alloc(R * D * sizeof(float));
    fgate = alloc(R * I * sizeof(float));
    fup = alloc(R * I * sizeof(float));
    logits = alloc(R * V * sizeof(float));
    logits_host.assign(R * V, 0.0f);
  }

  void run_chunk(const int32_t *ids, int R) {
    const int D = cfg.hidden, H = cfg.heads, KVH = cfg.kv_heads, HD = cfg.head_dim, I = cfg.intermediate, V = cfg.vocab;
    const int QD = H * HD;
    if (pos + R > max_ctx) fail("context " + std::to_string(pos + R) + " exceeds --max-context " + std::to_string(max_ctx));
    for (int r = 0; r < R; ++r) {
      if (ids[r] < 0 || ids[r] >= V) fail("token id out of range: " + std::to_string(ids[r]));
      gpu::embed_norm(q, embed, ids[r], cfg.rms_eps, h + static_cast<size_t>(r) * D);
    }
    for (int l = 0; l < cfg.layers; ++l) {
      const LayerW &lw = layers[static_cast<size_t>(l)];
      const bool local = cfg.local[static_cast<size_t>(l)] != 0;
      const int64_t cap = caps[static_cast<size_t>(l)];
      gpu::rms_norm_rows(q, h, lw.in_norm, D, cfg.rms_eps, R, normed);
      gpu::gemv_w4(q, lw.q, normed, R, qbuf);
      gpu::gemv_w4(q, lw.k, normed, R, kbuf);
      gpu::gemv_w4(q, lw.v, normed, R, vbuf);
      gpu::gemv_w4(q, lw.gate, normed, R, gbuf);
      gpu::qk_rope_kv(q, qbuf, kbuf, vbuf, qbuf, kv_k[static_cast<size_t>(l)], kv_v[static_cast<size_t>(l)], R, pos, inv_freq, H, KVH, HD,
                      cfg.qk_scale, cfg.rms_eps, local, cap);
      gpu::gated_attn(q, qbuf, kv_k[static_cast<size_t>(l)], kv_v[static_cast<size_t>(l)], gbuf, abuf, R, pos, H, KVH, HD, local, cap,
                      cfg.sliding_window);
      gpu::gemv_w4(q, lw.o, abuf, R, obuf);
      gpu::rms_norm_add_rows(q, obuf, lw.post_attn, D, cfg.post_norm_eps, h, R, h);
      gpu::rms_norm_rows(q, h, lw.pre_ffn, D, cfg.rms_eps, R, normed);
      gpu::gemv_w4(q, lw.mlp_gate, normed, R, fgate);
      gpu::gemv_w4(q, lw.mlp_up, normed, R, fup);
      gpu::swiglu_rows(q, fgate, fup, I, R, fgate);
      gpu::gemv_w4(q, lw.mlp_down, fgate, R, obuf);
      gpu::rms_norm_add_rows(q, obuf, lw.post_ffn, D, cfg.post_norm_eps, h, R, h);
    }
    gpu::rms_norm_rows(q, h, final_norm, D, cfg.rms_eps, R, normed);
    gpu::gemv_w4(q, head, normed, R, logits);
    gpu::softcap_rows(q, logits, V, R, cfg.output_multiplier, cfg.logit_softcap);
    (void)QD;
    pos += R;
  }
};

GpuModel::GpuModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GpuModel::~GpuModel() = default;
GpuModel::GpuModel(GpuModel &&) noexcept = default;
GpuModel &GpuModel::operator=(GpuModel &&) noexcept = default;

GpuModel GpuModel::open(const std::string &model_dir, const GpuOptions &opts) { return GpuModel(std::make_unique<Impl>(model_dir, opts)); }

const Config &GpuModel::config() const { return impl_->cfg; }
const GpuStats &GpuModel::stats() const { return impl_->stats; }
void GpuModel::reset() { impl_->pos = 0; }
int64_t GpuModel::position() const { return impl_->pos; }

std::vector<std::vector<float>> GpuModel::forward(const std::vector<int32_t> &tokens) {
  if (tokens.empty()) fail("forward() with no tokens");
  Impl &im = *impl_;
  const int V = im.cfg.vocab;
  std::vector<std::vector<float>> out;
  out.reserve(tokens.size());
  size_t at = 0;
  while (at < tokens.size()) {
    const int R = static_cast<int>(std::min<size_t>(static_cast<size_t>(im.rows_max), tokens.size() - at));
    im.run_chunk(tokens.data() + at, R);
    im.q.memcpy(im.logits_host.data(), im.logits, sizeof(float) * static_cast<size_t>(R) * static_cast<size_t>(V));
    im.q.wait();
    for (int r = 0; r < R; ++r) {
      const float *row = im.logits_host.data() + static_cast<size_t>(r) * static_cast<size_t>(V);
      out.emplace_back(row, row + V);
    }
    at += static_cast<size_t>(R);
  }
  return out;
}

int32_t GpuModel::argmax(const std::vector<float> &logits) {
  if (logits.empty()) return -1;
  int32_t best = 0;
  for (int32_t i = 1; i < static_cast<int32_t>(logits.size()); ++i)
    if (logits[static_cast<size_t>(i)] > logits[static_cast<size_t>(best)]) best = i;
  return best;
}

std::vector<std::string> GpuModel::validate(const std::string &model_dir) {
  std::vector<std::string> bad;
  try {
    const Config cfg = Config::load(model_dir);
    const auto ck = model::Checkpoint::open(model_dir, false);
    auto want = [&](const std::string &name, model::DType dt, std::vector<int64_t> shape, const char *what) {
      const model::TensorInfo *t = ck.find(name);
      if (!t) {
        bad.push_back("missing " + name + " (" + what + ")");
        return;
      }
      if (t->dtype != dt || t->shape != shape) bad.push_back(name + ": " + t->dtype_str + " / wrong shape (" + what + ")");
    };
    const int D = cfg.hidden, H = cfg.heads, KVH = cfg.kv_heads, HD = cfg.head_dim, I = cfg.intermediate, V = cfg.vocab;
    const int QD = H * HD, KVD = KVH * HD;
    auto w4 = [&](const std::string &pre, int rows, int cols) {
      want(pre + ".weight_packed", model::DType::i32, {rows, cols / 8}, "weight_packed");
      want(pre + ".weight_scale", model::DType::f16, {rows, cols / 32}, "weight_scale");
      want(pre + ".weight_zero_point", model::DType::i32, {rows / 8, cols / 32}, "weight_zero_point");
      want(pre + ".weight_shape", model::DType::i32, {2}, "weight_shape");
    };
    const std::string P = kPrefix;
    w4(P + "embed_tokens", V, D);
    w4("lm_head", V, D);
    want(P + "norm.weight", model::DType::bf16, {D}, "final norm");
    const MatDef md[8] = {{"self_attn.q_proj", QD, D}, {"self_attn.k_proj", KVD, D}, {"self_attn.v_proj", KVD, D},
                          {"self_attn.o_proj", D, QD}, {"self_attn.gate_proj", QD, D}, {"mlp.gate_proj", I, D},
                          {"mlp.up_proj", I, D}, {"mlp.down_proj", D, I}};
    for (int L = 0; L < cfg.layers; ++L) {
      const std::string LP = P + "layers." + std::to_string(L) + ".";
      for (const MatDef &m : md) w4(LP + m.name, m.rows, m.cols);
      for (const char *n : kLayerNorms) want(LP + n + ".weight", model::DType::bf16, {D}, "layer norm");
    }
  } catch (const std::exception &e) {
    bad.push_back(std::string("config: ") + e.what());
  }
  return bad;
}

}  // namespace xenithium::arch::muse
