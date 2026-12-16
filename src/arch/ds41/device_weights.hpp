// Xenithium · ds41 runtime: the weights of the converted DeepSeek-V4.1 format on a device, as typed views the forward pass hands to the
// kernels. Host code (no SYCL): every byte goes through a DeviceAllocator (loader.hpp), so the same code runs on HostAllocator in the
// tests, on the SYCL allocator of device_alloc.hpp on a card, and under BudgetAllocator for the VRAM accounting.
//
// Format v1 (docs/ds41/FORMAT.md): trunk BF16 / F32 (norms are widened to F32 on upload: the kernels take F32 norm weights), routed
// experts int4 g128 re-packed from the loader's GPTQ words into the kernels' tile layout (src/kernels/ds41/moe_body.hpp), one pointer
// table per layer. How qwen38 / qwen4 do it: a DenseStore per card (one block per card and layer group, tensors as views into it), an
// ExpertStore with hot experts on the card and cold ones in pinned host RAM. This is the same shape without the TP slicing (M2 is one
// card); the TP6 slice of the inter dimension is a column range of the kernels (MoeShape c0 / nc), not a different layout.
//
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 formats MIT.
#pragma once
#include <cstdlib>

#include "iq_experts.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/ds41/loader.hpp"
#include "xenithium/arch/deepseek41/config.hpp"

namespace xenithium::arch::ds41 {

// ---- ds-15: the dense trunk in the checkpoint's own fp8 ---------------------------------------------------------------------------
// The trunk Linears DeepSeek releases as block-scaled fp8 (deepseek41/names.cpp `fp8(...)`: F8_E4M3 codes + one F8_E8M0 per block)
// can stay fp8 on the card instead of the bf16 of their exact product: half the bytes to read per token, and the dequantization
// happens inside the GEMM (forward_ops gemm_fp8, sub-4) instead of on the upload. UploadOptions::trunk selects it and is bf16 by
// default: the bf16 trunk is the path every earlier job used, it is untouched, and it stays the oracle of the fp8 path.
enum class TrunkFmt : int { bf16 = 0, fp8 = 1 };
const char *trunk_fmt_name(TrunkFmt f);
bool parse_trunk_fmt(const std::string &s, TrunkFmt &out);  // "bf16" | "fp8"
// ds-15 sub-5: THE one place the switch is read. DS41_TRUNK unset -> bf16 (the old path, unchanged); "bf16" / "fp8" are the only
// accepted values (parse_trunk_fmt, exact match); anything else, empty included, throws, so a typo can never silently pick a
// trunk format. Every default-constructed UploadOptions below goes through this, and an explicit `uo.trunk = ...` still overrides.
TrunkFmt trunk_fmt_from_env();
// ds-15 sub-5: of a layer's fp8 Linears, the ones whose GEMM forward.cpp cannot dispatch to gemm_fp8 yet: attn.wo_a runs through
// gemm_bf16_grouped and ffn.shared_experts.w1/w2/w3 through kd::shared_gate_up / kd::shared_down, all bf16-only today. A layer
// holding an fp8 version of one is refused by forward.cpp instead of reading the null bf16 pointer (tests/ds41_trunk_switch.cpp).
struct LayerWeights;  // defined below; the two helpers only read it
bool trunk_gemm_fp8_supported(const std::string &name);  // the plain [n][k] call sites: attn.wq_a / wq_b / wkv / wo_b, attn.indexer.wq_b
std::vector<std::string> trunk_fp8_unwired_linears(const LayerWeights &w);  // in trunk_fp8 order; empty when the layer has none unwired

// One fp8 trunk Linear as it sits on the card: codes w[n][k] e4m3 row major, scales s[ceil(n / block)][ceil(k / block)] e8m0, so
// w[i][j] = e4m3(w) * 2^(e8m0(s) - 127). That is exactly what the loader's dequant_fp8_block reads, which is what makes the
// in-kernel dequantization and the bf16 oracle the same numbers.
struct Fp8Mat {
  std::string name;        // the Linear's trunk name without the layer prefix and without ".weight", e.g. "attn.wq_a"
  int64_t n = 0, k = 0;    // output columns, reduction (w[n][k])
  int64_t rows = 0;        // c750: rows THIS card holds (n for a whole matrix, n / ranks for a TP4 row slice); n above stays the checkpoint's full n
  int block = 0;           // rows x cols holding one e8m0 scale
  mutable bool wo_tiled = false;  // c738: set once the c731 tile-contiguous repack was applied IN PLACE to w / s (state of THIS rank's weights: every TP4 rank uploads its own slices into its own LayerWeights / device memory, so the flag is per rank by construction; shared by every Forward on these weights)
  mutable bool wo_poisoned = false;  // c757: set the moment the in-place wo_tile repack starts WRITING this matrix, cleared when it is complete (then wo_tiled = true): a matrix left poisoned is half repacked in place; every Forward on these weights refuses to run (shared state, not per Forward)
  const uint8_t *w = nullptr, *s = nullptr;
  int64_t bytes = 0;       // codes + scales: what the card holds for this Linear
};

// The layer's fp8 Linears in format order: the F8_E4M3 tensors of deepseek41::layer_tensors, as "attn.wq_a" style names. Staying
// derived from the format spec means a new fp8 Linear in names.cpp needs no change here.
std::vector<std::string> trunk_fp8_linears(const deepseek41::Config &c, int layer);
// Exact host dequantization of one fp8 Linear back to bf16 bits (the on-the-fly oracle: every e4m3 x 2^k is exactly a bf16, so
// this loses nothing). Host side, n * k floats; used by the twin gate, never by the forward pass.
void fp8_to_bf16_bits(const uint8_t *w, const uint8_t *s, int64_t n, int64_t k, int block, uint16_t *out);

// ---- one layer's non-expert weights ------------------------------------------------------------------------------------------------
struct AttnWeights {
  const uint16_t *wq_a = nullptr, *wq_b = nullptr, *wkv = nullptr, *wo_a = nullptr, *wo_b = nullptr;  // bf16 [n][k]
  const float *q_norm = nullptr, *kv_norm = nullptr, *attn_sink = nullptr;                              // f32 [q_lora], [512], [heads]
  const uint16_t *comp_wkv = nullptr, *comp_wgate = nullptr;  // bf16 [512][hidden] (kv owners; gate: ratio > 1 only)
  const float *comp_norm = nullptr;                           // f32 [512]
  const uint16_t *idx_wq_b = nullptr, *idx_weights_proj = nullptr, *idx_wk = nullptr;  // bf16 (index sources; wk: key owners)
  const float *idx_k_norm = nullptr;                          // f32 [128]
};

struct LayerWeights {
  int layer = 0;
  deepseek41::LayerRole role;
  const float *attn_norm = nullptr, *ffn_norm = nullptr;  // f32 [hidden]
  const float *hc_attn_fn = nullptr, *hc_attn_base = nullptr, *hc_ffn_fn = nullptr, *hc_ffn_base = nullptr;
  const float *hc_attn_fn_full = nullptr, *hc_ffn_fn_full = nullptr;  // c738 XEN_DS41_HC_NORM (TP4 only): the whole [24][20480] mixers next to the row slices, for the replicated fused hc + norm launch  // f32 [24][20480], [24]
  float hc_attn_scale[3] = {}, hc_ffn_scale[3] = {};      // host copies (the launch takes them by value)
  AttnWeights attn;
  const uint16_t *gate_w = nullptr;                       // bf16 [384][hidden]
  const float *gate_bias = nullptr;                       // f32 [384]
  const uint16_t *sh_w1 = nullptr, *sh_w3 = nullptr, *sh_w2 = nullptr;  // bf16 shared expert [inter][hidden], [hidden][inter]
  // c360, XEN_DS41_ENGRAM only (layers 1 and 14): wkv bf16 [(hc + 1) * hidden][24 * 256] and q / k weights f32 [hc][hidden] from engram-small.safetensors
  const uint16_t *eng_wkv = nullptr;
  int eng_wkv_ranks = 1;  // c743: > 1 = eng_wkv is this card's 1 / ranks of the output rows (TP4: the wkv GEMM runs on the slice, the exchange gathers the rows)
  const float *eng_q = nullptr, *eng_k = nullptr;
  // ds-15: the dense trunk Linears as they are on the card. fmt bf16 (default) is the unchanged path; fmt fp8 puts the e4m3 codes +
  // e8m0 block scales in trunk_fp8 and leaves the bf16 pointer of every fp8 Linear null (the GEMM dequantizes them, sub-4).
  TrunkFmt fmt = TrunkFmt::bf16;
  std::vector<Fp8Mat> trunk_fp8;  // order = trunk_fp8_linears(config, layer); empty when fmt == bf16
  const Fp8Mat *fp8_mat(const std::string &name) const;  // "attn.wq_a" style name, nullptr when that Linear is not fp8 here
  std::vector<Buffer> bufs;                               // owners of everything above
  int64_t bytes = 0;
};

// ---- routed experts of one layer: tile layout, pointer tables ----------------------------------------------------------------------
// The four pointer arrays have the type of kernels::ds41::ExpertTable (moe.hpp); they live in memory the kernels can read (the target allocator).
struct ExpertPtrs {
  const uint8_t *const *gu_codes = nullptr;
  const uint16_t *const *gu_scales = nullptr;
  const uint8_t *const *dn_codes = nullptr;
  const uint16_t *const *dn_scales = nullptr;
  // c220 m6, XF4 only: e8m0 bytes (gu [hidden / 32][2 * inter], dn [inter / 32][hidden]); the fp16 pointers stay null then
  const uint8_t *const *gu_s8 = nullptr;
  const uint8_t *const *dn_s8 = nullptr;
};
// Expert weight format of a layer's ExpertSet (DESIGN D4 / D5): int4 g128 re-round (format v1, default) or DeepSeek's own mxfp4 (XF4, lossless).
enum class ExpertFmt : int { int4 = 0, xf4 = 1 };
const char *expert_fmt_name(ExpertFmt f);
bool parse_expert_fmt(const std::string &s, ExpertFmt &out);  // "int4" | "xf4"

// Byte offsets inside one expert slot (every piece 256-byte aligned) and the slot size.
struct ExpertSlot {
  int64_t gu_codes = 0, gu_scales = 0, dn_codes = 0, dn_scales = 0, bytes = 0;
  int64_t gu_s8 = 0, dn_s8 = 0;  // XF4 only (gu_scales / dn_scales are 0 then): the e8m0 arrays
  static ExpertSlot make(int hidden, int inter, ExpertFmt fmt = ExpertFmt::int4);
};
struct ExpertSet {
  int layer = 0, first = 0, count = 0;
  ExpertFmt fmt = ExpertFmt::int4;
  ExpertSlot slot;
  std::vector<Buffer> blobs;  // experts_per_blob slots each (a single allocation stays under the driver's per-allocation cap)
  Buffer table_buf;           // the four pointer arrays, count entries each
  ExpertPtrs table;           // = views into table_buf: index by (expert - first)
  int64_t bytes() const;
};

// gate / up / down of one expert (loader views, GPTQ words) -> one slot in the kernels' layout. `out` is slot.bytes long.
void repack_expert(const W4View &gate, const W4View &up, const W4View &down, int hidden, int inter, const ExpertSlot &slot, uint8_t *out);
// c220 m6: the XF4 twin (fmt xf4 slot): gate / up / down as DeepSeek stores them -> XF4 tiles [k/128][n/16][1024] (gate | up concatenated along n)
// plus the e8m0 arrays [k/32][n] ([k/128][n/16][lane][4] when XEN_DS41_XF4_V8=1, see xf4_v8.hpp; v8 = 0 / 1 forces it, tests). A byte move, nothing is re-rounded.
void repack_expert_xf4(const Xf4View &gate, const Xf4View &up, const Xf4View &down, int hidden, int inter, const ExpertSlot &slot, uint8_t *out, int v8 = -1);

// ---- top level ------------------------------------------------------------------------------------------------------------------------
struct TopWeights {
  Buffer embed;        // bf16 [vocab][hidden] (host-visible allocator in the full plan: one row per token is read)
  Buffer head;         // bf16 [vocab][hidden]
  Buffer norm;         // f32 [hidden]
  Buffer head_q8;      // c743: the head slice as repacked Q8_0 (head_q8.hpp), instead of the bf16 one
  const uint16_t *embed_p = nullptr, *head_p = nullptr;
  const uint8_t *head_q8_p = nullptr;
  const float *norm_p = nullptr;
  int64_t vocab = 0;
};

struct UploadOptions {
  bool verify_sha = true;
  int threads = 4;                    // expert repack threads (the octo rule: at most 16)
  int64_t blob_bytes = 1ll << 30;     // target size of one expert allocation
  ExpertFmt experts = ExpertFmt::int4;  // c220 m6: which expert file / format upload_experts reads (runner --experts int4|xf4)
  // ds-15: the dense trunk format on the card. bf16 is the default and the only value any earlier job used; fp8 is the new path
  // (DS41_TRUNK, wired in sub-5). The fp8 trunk file set must keep its F8_E4M3 / F8_E8M0 tensors OUT of trunk-LNN.safetensors:
  // Loader::load_trunk takes BF16 / F32 trunk tensors only, so they belong in their own file set.
  // sub-5: the default comes from DS41_TRUNK (trunk_fmt_from_env, unset -> bf16), so every default-constructed options -- the
  // runner's, the tests' -- honor the switch; an explicit assignment below still wins over the environment.
  TrunkFmt trunk = trunk_fmt_from_env();
  int trunk_fp8_block = 128;          // rows x cols of one e8m0 scale in the trunk fp8 file set (the checkpoint's own is 32)
  bool fp8_allow_lossy = false;       // on-the-fly recovery from a bf16 trunk tensor: false refuses anything that is not exact
  // c677, XEN_DS41_IQ: directory of the compact quant (experts-iq-L??.safetensors). Empty = off (default; the env var XEN_DS41_IQ_DIR fills it). On: upload_model uploads IqExpertSets, no int4 / xf4 experts.
  std::string iq_dir;
};

// Everything a forward pass over some backbone layers needs.
struct ModelWeights {
  TopWeights top;
  std::vector<LayerWeights> layers;  // ascending layer ids
  std::vector<ExpertSet> experts;    // same order; every expert of the layer (first = 0); empty placeholders when the layer has compact (IQ) experts
  std::vector<IqExpertSet> iq;       // c677: compact experts per layer (XEN_DS41_IQ)
  const IqExpertSet *find_iq(int id) const;
  const LayerWeights &layer(int id) const;
  const ExpertSet &expert_set(int id) const;
  uint64_t bytes() const;
};

// Reads from the Store (always through host memory), writes through `dst`. Nothing here opens a device.
class DeviceWeights {
 public:
  DeviceWeights(const Store &s, DeviceAllocator &dst, UploadOptions o = {}) : s_(s), dst_(dst), o_(o) {
    if (o_.iq_dir.empty())
      if (const char *e = std::getenv("XEN_DS41_IQ_DIR")) o_.iq_dir = e;
  }
  const deepseek41::Config &config() const { return s_.config(); }

  LayerWeights upload_layer(int layer);
  // c693 TP4 dense trunk: this card's exact slices of one layer (rank of ranks). Every dense Linear is row-sliced by output rows
  // (fp8 codes + re-based 32-row scale blocks, or bf16 rows); norms, hc_base, gate_bias, idx_weights_proj / idx_wk, compressor
  // norm and the Engram weights are replicated whole. hc_*_fn is 24/ranks rows, attn_sink heads/ranks floats.
  LayerWeights upload_layer_tp4(int layer, int rank, int ranks);
  // c693 TP4 top level: embed / head hold vocab/ranks rows each (rank's contiguous vocab block); final norm is replicated.
  TopWeights upload_top_tp4(bool embed, bool head, int rank, int ranks);
  // experts [first, first + count) of a layer; `dst` may be a different allocator (pinned host for cold experts)
  ExpertSet upload_experts(int layer, int first, int count, DeviceAllocator *dst = nullptr);
  // embed (when asked), head (when asked), final norm
  TopWeights upload_top(bool embed, bool head, DeviceAllocator *embed_dst = nullptr);

  // layers (trunk + all routed experts, experts through `expert_dst` when given: pinned host for the "cold" test), top level.
  ModelWeights upload_model(const std::vector<int> &layers, bool embed, bool head, DeviceAllocator *expert_dst = nullptr, DeviceAllocator *embed_dst = nullptr);

  uint64_t uploaded_bytes() const { return uploaded_; }

 private:
  const Store &s_;
  DeviceAllocator &dst_;
  UploadOptions o_;
  uint64_t uploaded_ = 0;
};

}  // namespace xenithium::arch::ds41
