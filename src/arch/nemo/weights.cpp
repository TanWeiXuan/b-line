// Xenithium · nemo arch: checkpoint reader, MXFP4 dequant, checkpoint validation.
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/arch/nemo/weights.hpp"

#include <cerrno>
#include <cstring>
#include <stdexcept>

#include <fcntl.h>
#include <unistd.h>

namespace xenithium::arch::nemo {

namespace {

[[noreturn]] void fail(const std::string &what) { throw std::runtime_error("nemo weights: " + what); }

std::string shape_str(const std::vector<int64_t> &s) {
  std::string out = "[";
  for (size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s[i]);
  return out + "]";
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// MXFP4

void mxfp4_row(const uint8_t *packed, int cols, const uint8_t *scale, float *out) {
  const int blocks = cols / 32;
  for (int b = 0; b < blocks; ++b) {
    const float d = e8m0_to_f32(scale[b]);
    const uint8_t *p = packed + b * 16;
    float *o = out + b * 32;
    for (int k = 0; k < 16; ++k) {
      o[2 * k] = d * kMxfp4Values[p[k] & 0x0F];
      o[2 * k + 1] = d * kMxfp4Values[p[k] >> 4];
    }
  }
}

// ---------------------------------------------------------------------------------------------
// CheckpointReader

CheckpointReader::CheckpointReader(const std::string &dir) : ck_(model::Checkpoint::open(dir, false)) {
  fds_.assign(ck_.shards().size(), -1);
}

int CheckpointReader::shard_fd(uint32_t shard) const {
  if (shard >= fds_.size()) fail("shard index out of range");
  if (fds_[shard] < 0) {
    const int fd = ::open(ck_.shards()[shard].path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail(ck_.shards()[shard].path + ": open: " + std::strerror(errno));
    fds_[shard] = fd;
  }
  return fds_[shard];
}

void CheckpointReader::pread(std::string_view name, uint64_t offset, size_t bytes, void *dst) const {
  const model::TensorInfo &t = ck_.at(name);
  if (offset > t.bytes || bytes > t.bytes - offset) fail(std::string(name) + ": read outside the tensor");
  const int fd = shard_fd(t.shard);
  uint8_t *p = static_cast<uint8_t *>(dst);
  while (bytes > 0) {
    const ssize_t n = ::pread(fd, p, bytes, static_cast<off_t>(t.offset + offset));
    if (n < 0) {
      if (errno == EINTR) continue;
      fail(std::string(name) + ": pread: " + std::strerror(errno));
    }
    if (n == 0) fail(std::string(name) + ": short read");
    p += n;
    offset += static_cast<uint64_t>(n);
    bytes -= static_cast<size_t>(n);
  }
}

std::vector<uint8_t> CheckpointReader::read_bytes(std::string_view name) const {
  const model::TensorInfo &t = ck_.at(name);
  std::vector<uint8_t> out(t.bytes);
  if (t.bytes) pread(name, 0, t.bytes, out.data());
  return out;
}

std::vector<uint16_t> CheckpointReader::read_bf16(std::string_view name) const {
  const model::TensorInfo &t = ck_.at(name);
  if (t.dtype != model::DType::bf16) fail(std::string(name) + ": expected BF16, got " + t.dtype_str);
  std::vector<uint16_t> out(static_cast<size_t>(t.numel()));
  if (t.bytes) pread(name, 0, t.bytes, out.data());
  return out;
}

std::vector<float> CheckpointReader::read_f32(std::string_view name) const {
  const model::TensorInfo &t = ck_.at(name);
  if (t.dtype == model::DType::f32) {
    std::vector<float> out(static_cast<size_t>(t.numel()));
    if (t.bytes) pread(name, 0, t.bytes, out.data());
    return out;
  }
  if (t.dtype == model::DType::bf16) {
    std::vector<uint16_t> b(static_cast<size_t>(t.numel()));
    if (t.bytes) pread(name, 0, t.bytes, b.data());
    std::vector<float> out(b.size());
    for (size_t i = 0; i < b.size(); ++i) out[i] = bf16_to_f32(b[i]);
    return out;
  }
  fail(std::string(name) + ": expected BF16 or F32, got " + t.dtype_str);
}

// ---------------------------------------------------------------------------------------------
// ExpertMxfp4

void ExpertMxfp4::read(const CheckpointReader &r, int hf_layer, int expert) {
  const std::string p = "layers." + std::to_string(hf_layer) + ".experts." + std::to_string(expert) + ".";
  w1 = r.read_bytes(p + "w1.weight");
  w1_scale = r.read_bytes(p + "w1.weight_scale");
  w2 = r.read_bytes(p + "w2.weight");
  w2_scale = r.read_bytes(p + "w2.weight_scale");
}

void ExpertMxfp4::read_override(const std::string &path, int expert, int n_experts, int h, int l) {
  hidden = h;
  latent = l;
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot read " + path);
  const size_t w1p = static_cast<size_t>(n_experts) * h * (l / 2);
  const size_t w1s = static_cast<size_t>(n_experts) * h * (l / 32);
  const size_t w2p = static_cast<size_t>(n_experts) * l * (h / 2);
  auto rd = [&](size_t off, size_t n, std::vector<uint8_t> &out) {
    out.resize(n);
    f.seekg(static_cast<std::streamoff>(off));
    f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(n));
    if (!f) fail(path + ": short read");
  };
  rd(static_cast<size_t>(expert) * h * (l / 2), static_cast<size_t>(h) * (l / 2), w1);
  rd(w1p + static_cast<size_t>(expert) * h * (l / 32), static_cast<size_t>(h) * (l / 32), w1_scale);
  rd(w1p + w1s + static_cast<size_t>(expert) * l * (h / 2), static_cast<size_t>(l) * (h / 2), w2);
  rd(w1p + w1s + w2p + static_cast<size_t>(expert) * l * (h / 32), static_cast<size_t>(l) * (h / 32), w2_scale);
}

void ExpertMxfp4::dequant_w1(std::vector<float> &out) const {
  out.assign(static_cast<size_t>(hidden) * latent, 0.0f);
  const int packed_cols = latent / 2, scale_cols = latent / 32;
  for (int row = 0; row < hidden; ++row)
    mxfp4_row(w1.data() + static_cast<size_t>(row) * packed_cols, latent, w1_scale.data() + static_cast<size_t>(row) * scale_cols,
              out.data() + static_cast<size_t>(row) * latent);
}

void ExpertMxfp4::dequant_w2(std::vector<float> &out) const {
  out.assign(static_cast<size_t>(latent) * hidden, 0.0f);
  const int packed_cols = hidden / 2, scale_cols = hidden / 32;
  for (int row = 0; row < latent; ++row)
    mxfp4_row(w2.data() + static_cast<size_t>(row) * packed_cols, hidden, w2_scale.data() + static_cast<size_t>(row) * scale_cols,
              out.data() + static_cast<size_t>(row) * hidden);
}

// ---------------------------------------------------------------------------------------------
// validate_checkpoint

std::vector<std::string> validate_checkpoint(const Config &cfg, const CheckpointReader &r) {
  std::vector<std::string> errs;

  auto expect = [&](const std::string &name, std::vector<int64_t> shape, model::DType dtype) {
    const model::TensorInfo *t = r.catalog().find(name);
    if (t == nullptr) {
      errs.push_back("missing " + name);
      return;
    }
    if (shape != t->shape) errs.push_back(name + ": shape " + shape_str(t->shape) + ", expected " + shape_str(shape));
    if (t->dtype != dtype) errs.push_back(name + ": dtype " + t->dtype_str + ", expected " + std::string(model::dtype_name(dtype)));
  };
  using model::DType;
  const int64_t D = cfg.dim;
  const std::vector<int64_t> stream_shape = {cfg.n_streams};
  const std::string conns[3] = {"reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"};

  auto expect_connection = [&](int hf, const std::string &prefix) {
    for (const auto &k : conns) expect("layers." + std::to_string(hf) + "." + prefix + "." + k, stream_shape, DType::bf16);
  };

  for (const Block &b : cfg.blocks) {
    const std::string at = "layers." + std::to_string(b.hf_mixer) + ".";
    expect(at + "attention_norm.weight", {D}, DType::bf16);
    expect_connection(b.hf_mixer, "attention_connection");
    if (b.mixer == Mixer::gdp) {
      const int64_t h = cfg.gdp.qk_heads, dq = cfg.gdp.qk_dim, dv = cfg.gdp.v_dim, v = cfg.gdp.v_heads, rr = cfg.gdp.householder;
      expect(at + "attention.wq.weight", {h * dq, D}, DType::bf16);
      expect(at + "attention.wk.weight", {h * dq * rr, D}, DType::bf16);
      expect(at + "attention.wv.weight", {v * dv * rr, D}, DType::bf16);
      expect(at + "attention.wo.weight", {D, v * dv}, DType::bf16);
      expect(at + "attention.wo_gate.weight", {v * dv, D}, DType::bf16);
      expect(at + "attention.q_conv1d.weight", {h * dq, cfg.gdp.conv_kernel}, DType::bf16);
      expect(at + "attention.k_conv1d.weight", {h * dq * rr, cfg.gdp.conv_kernel}, DType::bf16);
      expect(at + "attention.v_conv1d.weight", {v * dv * rr, cfg.gdp.conv_kernel}, DType::bf16);
      expect(at + "attention.w_beta.weight", {h * rr, D}, DType::bf16);
      expect(at + "attention.w_decay.weight", {v, D}, DType::bf16);
      expect(at + "attention.decay.A_log", {v}, DType::bf16);
      expect(at + "attention.decay.dt_bias", {v}, DType::bf16);
      expect(at + "attention.o_norm.weight", {v * dv}, DType::bf16);
    } else {
      const int64_t hd = cfg.head_dim, nh = cfg.n_heads;
      expect(at + "attention.wq.weight", {nh * hd, D}, DType::bf16);
      expect(at + "attention.wk.weight", {hd, D}, DType::bf16);
      expect(at + "attention.wv.weight", {hd, D}, DType::bf16);
      expect(at + "attention.wo.weight", {D, nh * hd}, DType::bf16);
    }
    if (b.ffn == Ffn::none) continue;
    const std::string ff = "layers." + std::to_string(b.hf_ffn) + ".";
    expect(ff + "ffn_norm.weight", {D}, DType::bf16);
    expect_connection(b.hf_ffn, "ffn_connection");
    if (b.ffn == Ffn::dense) {
      expect(ff + "ffn.ffn.w1.weight", {cfg.dense_ffn, D}, DType::bf16);
      expect(ff + "ffn.ffn.w2.weight", {D, cfg.dense_ffn}, DType::bf16);
    } else {
      const int64_t E = cfg.moe.experts, H = cfg.moe.hidden, L = cfg.moe.latent;
      expect(ff + "shortcut_moe_reader.read_logit", stream_shape, DType::bf16);
      expect(ff + "shortcut_moe_pre_norm.weight", {D}, DType::bf16);
      expect(ff + "gate.weight", {E, D}, DType::bf16);
      expect(ff + "router_biases", {E}, DType::f32);
      expect(ff + "routed_expert_down_proj.weight", {L, D}, DType::bf16);
      expect(ff + "routed_expert_up_proj.weight", {D, L}, DType::bf16);
      expect(ff + "routed_expert_norm.weight", {L}, DType::bf16);
      expect(ff + "shared_experts.w1.weight", {H, D}, DType::bf16);
      expect(ff + "shared_experts.w2.weight", {D, H}, DType::bf16);
      for (int64_t e = 0; e < E; ++e) {
        const std::string ep = ff + "experts." + std::to_string(e) + ".";
        expect(ep + "w1.weight", {H, L / 2}, DType::u8);
        expect(ep + "w1.weight_scale", {H, L / 32}, DType::u8);
        expect(ep + "w2.weight", {L, H / 2}, DType::u8);
        expect(ep + "w2.weight_scale", {L, H / 32}, DType::u8);
      }
    }
  }
  expect("tok_embeddings.weight", {cfg.vocab, D}, DType::bf16);
  expect("output.weight", {cfg.vocab, D}, DType::bf16);
  expect("norm.weight", {D}, DType::bf16);
  expect("wide_residual_readout.read_logit", stream_shape, DType::bf16);
  return errs;
}

}  // namespace xenithium::arch::nemo
