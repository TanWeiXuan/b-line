// Xenithium · ds41 loader: the converted DeepSeek-V4.1-Flash format (tools/ds41, docs/ds41/FORMAT.md) -> buffers.
//
// What it reads (version 1 of the format): trunk-LNN / trunk-mtpI (BF16 + F32 tensors), experts-LNN / experts-mtpI (w4g128-sym-rtn:
// I32 qweight / I32 qzeros / F16 scales per projection), top (embed, norm, head). One or more directories are opened as one
// store (layers may sit in different conversion runs). Every tensor is checked against its header (dtype, shape, byte count) and,
// when asked, against the sha256 in manifest.json. Buffers come from a DeviceAllocator: HostAllocator (plain memory, used by the
// host tests) or, later, a Level Zero / SYCL allocator that implements the same four calls. This file and loader*.cpp are host code
// only: nothing here opens a device.
//
// Also here: exact host dequant for the number formats of the checkpoint (bf16, f16, w4 g128, fp8 e4m3 + e8m0 32x32 blocks, mxfp4),
// the reference the later device kernels are tested against.
//
// Our port on Niluthon's Xenithium (Apache-2.0). Format and number-format conventions follow the DeepSeek-V4.1 release (MIT).
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/dtype.hpp"

namespace xenithium::arch::ds41 {

// ---- allocator -------------------------------------------------------------------------------------------------------
class DeviceAllocator {
 public:
  virtual ~DeviceAllocator() = default;
  virtual void *alloc(size_t bytes, size_t align) = 0;  // throws on failure
  virtual void release(void *p) noexcept = 0;
  virtual void copy_in(void *dst, const void *host_src, size_t bytes) = 0;  // host -> buffer
  virtual bool host_visible() const { return false; }  // true: the loader reads the file straight into the buffer
  virtual const char *name() const = 0;
};

class HostAllocator final : public DeviceAllocator {
 public:
  void *alloc(size_t bytes, size_t align) override;
  void release(void *p) noexcept override;
  void copy_in(void *dst, const void *src, size_t bytes) override;
  bool host_visible() const override { return true; }
  const char *name() const override { return "host"; }
};

// One allocation, released with its allocator. Move-only. Views into a blob (ExpertBlob) are plain pointers.
class Buffer {
 public:
  Buffer() = default;
  Buffer(DeviceAllocator *a, void *p, size_t bytes) : a_(a), p_(p), bytes_(bytes) {}
  Buffer(Buffer &&o) noexcept : a_(o.a_), p_(o.p_), bytes_(o.bytes_) { o.p_ = nullptr; o.bytes_ = 0; }
  Buffer &operator=(Buffer &&o) noexcept;
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() { reset(); }
  void reset() noexcept;
  void *data() const { return p_; }
  size_t bytes() const { return bytes_; }
  explicit operator bool() const { return p_ != nullptr; }

 private:
  DeviceAllocator *a_ = nullptr;
  void *p_ = nullptr;
  size_t bytes_ = 0;
};

// ---- loaded things ---------------------------------------------------------------------------------------------------
struct LoadedTensor {
  std::string name;
  model::DType dtype = model::DType::unknown;
  std::vector<int64_t> shape;
  Buffer buf;
  int64_t numel() const;
};

// One int4 g128 matrix: w[n][k] = (stored - (zero + 1)) * scale[k / 128][n], stored / zero are nibbles (zero is 7 in the files).
struct W4View {
  int64_t n = 0, k = 0;  // output columns n, reduction k (w[n][k])
  const uint32_t *qweight = nullptr;  // [k / 8][n]
  const uint32_t *qzeros = nullptr;  // [k / 128][n / 8]
  const uint16_t *scales = nullptr;  // f16 [k / 128][n]
};

// One routed expert in one allocation (gate, up, down; each qweight | qzeros | scales, 256-byte aligned).
struct ExpertBlob {
  int layer = 0, expert = 0;
  Buffer blob;
  W4View gate, up, down;  // views are valid while `blob` lives and the allocator is host-visible
  uint64_t gate_off[3] = {}, up_off[3] = {}, down_off[3] = {};  // offsets of qweight / qzeros / scales inside the blob
};

// c220 m6: one mxfp4 matrix exactly as DeepSeek stores it (converter --experts-format xf4): w = two E2M1 per byte [n][k / 2] (LOW nibble =
// even k), s = e8m0 [n][k / 32]. w[n][k] = e2m1(nibble) * 2^(s - 127).
struct Xf4View {
  int64_t n = 0, k = 0;
  const uint8_t *w = nullptr;  // [n][k / 2]
  const uint8_t *s = nullptr;  // [n][k / 32]
};
// One routed expert in XF4 in one allocation (gate, up, down; each fp4_weight | fp4_scale, 256-byte aligned).
struct ExpertBlobXF4 {
  int layer = 0, expert = 0;
  Buffer blob;
  Xf4View gate, up, down;  // valid while `blob` lives and the allocator is host-visible
};

struct TrunkLayer {
  int layer = 0;
  std::map<std::string, LoadedTensor> t;  // source names: "layers.2.attn.wq_a.weight" ...
  const LoadedTensor &at(const std::string &name) const;  // throws when absent
};

struct LoadOptions {
  bool verify_sha = true;  // re-hash every tensor read and compare with manifest.json (when the manifest has it)
  size_t staging_bytes = 8u << 20;  // for allocators that are not host-visible
};

struct LoadStats {
  uint64_t tensors = 0, bytes = 0, hashed = 0;
};

// ---- the store -------------------------------------------------------------------------------------------------------
class Store {
 public:
  // dirs: converter output directories; the first holding config.json supplies the config. Throws with the directory and
  // the problem on a bad header, a duplicate tensor, a scheme / manifest mismatch.
  static Store open(const std::vector<std::string> &dirs);

  const deepseek41::Config &config() const { return cfg_; }
  const model::TensorInfo *find(const std::string &name) const;
  const model::TensorInfo &at(const std::string &name) const;
  std::string shard_path(const model::TensorInfo &t) const;
  size_t tensor_count() const;
  bool has_layer(int layer) const;  // trunk file present
  bool has_experts(int layer) const;  // expert file present
  bool has_experts_xf4(int layer) const;  // experts-xf4-<stem>.safetensors present (c220 m6)
  // sha256 hex from manifest.json, "" when the manifest does not list it
  std::string manifest_sha(const std::string &tensor) const;
  std::string manifest_scheme(const std::string &tensor) const;  // the file's scheme, "" when unknown

 private:
  friend class Loader;
  struct Dir {
    std::string path;
    model::Checkpoint ck;
    std::map<std::string, std::string> sha;  // this directory's manifest: tensor -> sha256
  };
  std::vector<Dir> dirs_;
  std::map<std::string, std::pair<uint32_t, uint32_t>> index_;  // tensor -> (dir, tensor index in dir)
  std::map<std::string, std::string> sha_, scheme_;
  deepseek41::Config cfg_;
};

class Loader {
 public:
  Loader(const Store &s, DeviceAllocator &a, LoadOptions o = {}) : s_(s), a_(a), o_(o) {}

  // one tensor, any dtype, shape and byte count as in the header
  LoadedTensor load(const std::string &name);
  // all trunk tensors of a layer (backbone L, or L >= config.layers for an MTP layer)
  TrunkLayer load_trunk(int layer);
  // embed.weight / head.weight / norm.weight style single tensors (just load(name)); kept for the call sites' readability
  LoadedTensor load_top(const std::string &name) { return load(name); }
  // expert e of a layer: all nine tensors checked (dtype I32 / I32 / F16, shapes from the config, qzeros all 0x77777777)
  ExpertBlob load_expert(int layer, int expert);
  // c220 m6: expert e of a layer from the XF4 file (six tensors: fp4_weight I8 [n][k/2], fp4_scale F8_E8M0 [n][k/32] per projection; dtypes and shapes checked)
  ExpertBlobXF4 load_expert_xf4(int layer, int expert);

  const LoadStats &stats() const { return st_; }

 private:
  void read_into(const model::TensorInfo &ti, void *dst_host_or_device, bool direct);
  const Store &s_;
  DeviceAllocator &a_;
  LoadOptions o_;
  LoadStats st_;
};

// ---- names -----------------------------------------------------------------------------------------------------------
std::string expert_prefix(const deepseek41::Config &c, int layer, int expert);  // model.language_model.layers.L.mlp.experts.E.
std::string trunk_file_stem(const deepseek41::Config &c, int layer);  // "trunk-L02" / "trunk-mtp0"

// ---- host dequant (exact; the device kernels are tested against these) -----------------------------------------------------
float bf16_to_f32(uint16_t b);
float f16_to_f32(uint16_t h);
float e4m3_to_f32(uint8_t b);  // OCP e4m3fn: bias 7, no inf, 0x7F / 0xFF NaN
float e8m0_to_f32(uint8_t b);  // 2^(b-127), 0xFF NaN
float e2m1_to_f32(uint8_t nib);  // magnitudes 0 .5 1 1.5 2 3 4 6, bit 3 sign

void dequant_bf16(const uint16_t *src, float *dst, int64_t n);
// out[n][k] row-major (n rows of k); zeros: nibble + 1 is the zero point
void dequant_w4(const W4View &w, float *out);
// w e4m3 [n][k], s e8m0 [ceil(n/block)][ceil(k/block)]: one scale per block x block
void dequant_fp8_block(const uint8_t *w, const uint8_t *s, int64_t n, int64_t k, int block, float *out);
// w two e2m1 per byte [n][k/2] (LOW nibble = even index along k), s e8m0 [n][k/32]
void dequant_mxfp4(const uint8_t *w, const uint8_t *s, int64_t n, int64_t k, float *out);

// ---- sha256 ----------------------------------------------------------------------------------------------------------------
class Sha256 {
 public:
  Sha256();
  void update(const void *p, size_t n);
  std::string hex();  // finishes; call once
 private:
  void block(const uint8_t *p);
  uint32_t h_[8];
  uint8_t buf_[64];
  uint64_t len_ = 0;
  size_t fill_ = 0;
};
std::string sha256_hex(const void *p, size_t n);

}  // namespace xenithium::arch::ds41
