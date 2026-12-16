// ds-15 sub-3: the fp8 trunk upload path of src/arch/ds41/device_weights.cpp, host only, plain g++, never opens a device.
//
// What this proves, and what it does not:
//   * the new switch is OFF by default (UploadOptions{} is bf16) and the bf16 upload is the same path as before: identical bytes,
//     run twice, identical;
//   * with UploadOptions::trunk = fp8 the trunk Linears the checkpoint releases as fp8 go on the card as e4m3 codes + e8m0 block
//     scales, the bf16 pointer of every one of them is null, and dequantizing those buffers gives the bf16 trunk BIT FOR BIT --
//     the oracle sub-6 compares the GEMM against;
//   * the on-the-fly recovery of the codes from a bf16 trunk tensor (a store with no fp8 file set) is exact at the checkpoint's
//     own 32 block, and the 128 block this job's text asks for is MEASURED here, not assumed;
//   * a file set whose scales do not match the declared block is refused.
// It does NOT prove anything on a card: no SYCL queue, no device, no GEMM (sub-4). Host proof of the upload path only.
//
// Our port on Niluthon's Xenithium (Apache-2.0); DeepSeek-V4.1 formats MIT.
#include "device_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include "attn_core.hpp"
#include "device_arena.hpp"
#include "runtime_plan.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/arch/deepseek41/names.hpp"
#include "xenithium/arch/ds41/loader.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/quant/export.hpp"

namespace fs = std::filesystem;
namespace r = xenithium::arch::ds41;
namespace d = xenithium::arch::deepseek41;
namespace m = xenithium::model;
namespace A = xenithium::ds41::attn;
namespace q = xenithium::quant;

static int g_checks = 0, g_fails = 0;
static void check(bool ok, const std::string &what) {
  ++g_checks;
  if (!ok) ++g_fails;
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
}
static std::string src_dir() {
#ifdef XENITHIUM_SOURCE_DIR
  return XENITHIUM_SOURCE_DIR;
#endif
  return fs::current_path().string();
}

// ---- one Linear's fp8 data the way the checkpoint stores it ----------------------------------------------------------------------
// One e8m0 per 32 x 32 block (Config::block), one e4m3 code per weight. The bf16 of the exact product is what today's converter
// writes into trunk-LNN.safetensors (docs/ds41/FORMAT.md: "written as BF16 of the exact product").
struct Fp8Src {
  int64_t n = 0, k = 0;
  std::vector<uint8_t> code;   // [n][k]
  std::vector<uint8_t> scale;  // [ceil(n / 32)][ceil(k / 32)]
  std::vector<uint16_t> bf16;  // [n][k]
};

static Fp8Src make_fp8(int64_t n, int64_t k, std::mt19937_64 &rng, int emin = -6, int emax = 3) {
  Fp8Src s;
  s.n = n;
  s.k = k;
  const int64_t b = 32;  // the checkpoint's own block
  const int64_t sr = (n + b - 1) / b, sc = (k + b - 1) / b;
  s.code.assign(static_cast<size_t>(n) * static_cast<size_t>(k), 0);
  s.scale.assign(static_cast<size_t>(sr) * static_cast<size_t>(sc), 0);
  s.bf16.assign(static_cast<size_t>(n) * static_cast<size_t>(k), 0);
  std::uniform_int_distribution<int> exp_d(emin, emax), code_d(0, 254);
  for (int64_t r0 = 0; r0 < n; r0 += b)
    for (int64_t c0 = 0; c0 < k; c0 += b) {
      const int e = exp_d(rng);
      s.scale[static_cast<size_t>(r0 / b) * static_cast<size_t>(sc) + static_cast<size_t>(c0 / b)] = static_cast<uint8_t>(e + 127);
      const float S = r::e8m0_to_f32(static_cast<uint8_t>(e + 127));
      for (int64_t rr = r0; rr < std::min(n, r0 + b); ++rr)
        for (int64_t cc = c0; cc < std::min(k, c0 + b); ++cc) {
          int code = code_d(rng);
          if (code == 0x7f || code == 0xff) code = 0;  // e4m3fn NaN is not a weight
          const size_t i = static_cast<size_t>(rr) * static_cast<size_t>(k) + static_cast<size_t>(cc);
          s.code[i] = static_cast<uint8_t>(code);
          s.bf16[i] = A::f2bf(r::e4m3_to_f32(s.code[i]) * S);  // exact: every e4m3 x 2^k is a bf16
        }
    }
  return s;
}

// ---- a synthetic converted store -----------------------------------------------------------------------------------------------
static size_t elem_bytes(m::DType t) {
  if (t == m::DType::f32) return 4;
  if (t == m::DType::bf16 || t == m::DType::f16) return 2;
  return 1;  // f8_e4m3 / f8_e8m0 / i8
}

// dir gets trunk-LNN.safetensors; when `split`, the fp8 Linears go into trunk-fp8-LNN.safetensors instead (their own file set,
// original tensor names, F8_E4M3 + F8_E8M0) so that Loader::load_trunk -- BF16 / F32 trunk tensors only -- still finds the rest.
static void write_trunk(const fs::path &dir, const d::Config &c, int layer, const std::vector<std::pair<std::string, Fp8Src>> &fp8, bool split, std::mt19937_64 &rng) {
  const auto roles = d::role_table(c);
  const std::string pre = d::layer_prefix(c, layer);
  std::vector<q::StTensor> plain, fp8t;
  std::vector<std::vector<uint8_t>> keep;  // payloads, alive until write_safetensors has copied them
  std::uniform_real_distribution<float> u(-0.05f, 0.05f);
  auto add = [&](std::vector<q::StTensor> &into, const std::string &name, const char *dt, std::vector<int64_t> shape, std::vector<uint8_t> payload) {
    q::StTensor t;
    t.name = name;
    t.dtype = dt;
    t.shape = std::move(shape);
    t.bytes = payload.size();
    into.push_back(std::move(t));
    into.back().data = payload.data();
    keep.push_back(std::move(payload));  // a moved vector keeps its buffer, so the pointer above stays valid
  };
  for (const d::TensorSpec &t : d::layer_tensors(c, roles, layer)) {
    int64_t n = 1;
    for (int64_t x : t.shape) n *= x;
    if (t.dtype == m::DType::f8_e4m3) {
      const std::string lin = t.name.substr(pre.size(), t.name.size() - pre.size() - 7);  // "layers.0.attn.wq_a.weight" -> "attn.wq_a"
      const auto it = std::find_if(fp8.begin(), fp8.end(), [&](const auto &p) { return p.first == lin; });
      if (it == fp8.end()) throw std::runtime_error("write_trunk: no fp8 source for " + t.name);
      const Fp8Src &s = it->second;
      if (split) {
        add(fp8t, t.name, "F8_E4M3", {t.shape[0], t.shape[1]}, s.code);
        add(fp8t, t.name.substr(0, t.name.size() - 7) + ".scale", "F8_E8M0", {(t.shape[0] + 31) / 32, (t.shape[1] + 31) / 32}, s.scale);
        continue;
      }
      std::vector<uint8_t> buf(static_cast<size_t>(n) * 2);
      std::memcpy(buf.data(), s.bf16.data(), buf.size());
      add(plain, t.name, "BF16", t.shape, std::move(buf));
      continue;
    }
    // the F8_E8M0 sibling of an fp8 Linear is written next to its F8_E4M3 weight above (split) or folded into the bf16 product
    // (today's format: docs/ds41/FORMAT.md writes the exact product and no scale tensor), never on its own here.
    if (t.dtype == m::DType::f8_e8m0) continue;
    std::vector<uint8_t> buf(static_cast<size_t>(n) * elem_bytes(t.dtype));
    if (t.dtype == m::DType::f32) {
      float *f = reinterpret_cast<float *>(buf.data());
      for (int64_t i = 0; i < n; ++i) f[i] = u(rng);
    } else if (t.dtype == m::DType::bf16 || t.dtype == m::DType::f16) {
      uint16_t *b = reinterpret_cast<uint16_t *>(buf.data());
      for (int64_t i = 0; i < n; ++i) {  // any bf16 bits that are not inf / nan
        uint16_t v = static_cast<uint16_t>(rng() & 0xffff);
        if ((v & 0x7f80) == 0x7f80) v = 0;
        b[i] = v;
      }
    } else {
      std::memset(buf.data(), 0x5a, buf.size());
    }
    add(plain, t.name, std::string(m::dtype_name(t.dtype)).c_str(), t.shape, std::move(buf));
  }
  const std::string stem = r::trunk_file_stem(c, layer);
  q::write_safetensors((dir / (stem + ".safetensors")).string(), plain, {{"format", "pt"}, {"xenithium_scheme", "trunk-bf16"}});
  if (split && !fp8t.empty()) q::write_safetensors((dir / (stem + "-fp8.safetensors")).string(), fp8t, {{"format", "pt"}, {"xenithium_scheme", "trunk-fp8"}});
}

// the bf16 pointer a LayerWeights holds for one fp8 Linear (null when it is on the card as fp8)
static const uint16_t *bf16_of(const r::LayerWeights &lw, const std::string &lin) {
  const std::string a = lin.substr(0, lin.find('.'));
  if (a != "attn" && a != "ffn") return nullptr;
  if (lin == "attn.wq_a") return lw.attn.wq_a;
  if (lin == "attn.wq_b") return lw.attn.wq_b;
  if (lin == "attn.wkv") return lw.attn.wkv;
  if (lin == "attn.wo_a") return lw.attn.wo_a;
  if (lin == "attn.wo_b") return lw.attn.wo_b;
  if (lin == "attn.indexer.wq_b") return lw.attn.idx_wq_b;
  if (lin == "ffn.shared_experts.w1") return lw.sh_w1;
  if (lin == "ffn.shared_experts.w2") return lw.sh_w2;
  if (lin == "ffn.shared_experts.w3") return lw.sh_w3;
  return nullptr;
}

// how many of n * k bf16 values differ, and the first one, between two bit patterns
static int64_t diff_bits(const uint16_t *a, const uint16_t *b, int64_t n, int64_t *first_at) {
  int64_t bad = 0;
  *first_at = -1;
  for (int64_t i = 0; i < n; ++i)
    if (a[i] != b[i]) {
      if (++bad == 1) *first_at = i;
    }
  return bad;
}

int main(int argc, char **argv) {
  try {
    const int layer = argc > 1 ? std::atoi(argv[1]) : 0;
    const fs::path work = fs::temp_directory_path() / ("ds15-fp8-trunk-upload-" + std::to_string(static_cast<long>(::getpid())));
    fs::remove_all(work);
    fs::create_directories(work);
    const m::ModelConfig mc = m::ModelConfig::load(src_dir() + "/tests/data/ds41");
    const d::Config c = d::Config::parse(mc);
    const std::string pre = d::layer_prefix(c, layer);
    std::printf("ds41-fp8-trunk-upload: layer %d (%s), hidden %d, moe_inter %d, checkpoint block %d, store %s\n", layer, pre.c_str(), c.hidden, c.moe_inter, c.block,
                (work / "bf16").string().c_str());

    // ---- 1. the switch ------------------------------------------------------------------------------------
    r::TrunkFmt f = r::TrunkFmt::fp8;
    check(r::parse_trunk_fmt("bf16", f) && f == r::TrunkFmt::bf16 && std::string(r::trunk_fmt_name(f)) == "bf16", "parse_trunk_fmt: \"bf16\"");
    check(r::parse_trunk_fmt("fp8", f) && f == r::TrunkFmt::fp8 && std::string(r::trunk_fmt_name(f)) == "fp8", "parse_trunk_fmt: \"fp8\"");
    check(!r::parse_trunk_fmt("fp16", f) && !r::parse_trunk_fmt("", f) && !r::parse_trunk_fmt("FP8", f), "parse_trunk_fmt refuses anything else");
    check(r::UploadOptions{}.trunk == r::TrunkFmt::bf16, "UploadOptions{} defaults to the bf16 trunk (the new path is OFF by default)");

    // ---- 2. the synthetic store -------------------------------------------------------------------------
    std::vector<std::string> lins = r::trunk_fp8_linears(c, layer);
    std::vector<std::pair<std::string, Fp8Src>> fp8;
    std::mt19937_64 rng(20261210);
    const auto roles = d::role_table(c);
    for (const std::string &lin : lins) {
      const std::vector<d::TensorSpec> specs = d::layer_tensors(c, roles, layer);  // alive: `spec` points into it
      const d::TensorSpec *spec = nullptr;
      for (const d::TensorSpec &t : specs)
        if (t.name == pre + lin + ".weight") spec = &t;
      if (!spec) throw std::runtime_error("trunk_fp8_linears returned a Linear that is not in the format: " + lin);
      fp8.emplace_back(lin, make_fp8(spec->shape[0], spec->shape[1], rng));
    }
    std::printf("     fp8 trunk Linears of layer %d: %zu\n", layer, lins.size());
    for (const auto &p : fp8) std::printf("       %-28s %ld x %ld\n", p.first.c_str(), (long)p.second.n, (long)p.second.k);
    const fs::path dir_bf16 = work / "bf16", dir_fp8 = work / "fp8";
    fs::create_directories(dir_bf16);
    fs::create_directories(dir_fp8);
    fs::copy_file(src_dir() + "/tests/data/ds41/config.json", dir_bf16 / "config.json", fs::copy_options::overwrite_existing);
    fs::copy_file(src_dir() + "/tests/data/ds41/config.json", dir_fp8 / "config.json", fs::copy_options::overwrite_existing);
    write_trunk(dir_bf16, c, layer, fp8, false, rng);  // today's format: every Linear as the bf16 of its exact product
    write_trunk(dir_fp8, c, layer, fp8, true, rng);    // the split file set: bf16 / f32 trunk + its own fp8 file set
    const r::Store sb = r::Store::open({dir_bf16.string()}), sf = r::Store::open({dir_fp8.string()});

    r::HostAllocator host;
    r::BudgetAllocator budget(host, 64ull << 30);  // the host stands in for a card
    r::UploadOptions uo;
    uo.verify_sha = false;
    r::UploadOptions uo32 = uo;
    uo32.trunk = r::TrunkFmt::fp8;
    uo32.trunk_fp8_block = 32;  // the file set this test writes: the checkpoint's own block
    r::DeviceWeights dw_bf16(sb, budget, uo), dw_fp8(sf, budget, uo32);

    // ---- 3. the bf16 path is the path it was -----------------------------------------------------------
    const r::LayerWeights ob = dw_bf16.upload_layer(layer);
    const r::LayerWeights ob2 = r::DeviceWeights(sb, budget, r::UploadOptions{}).upload_layer(layer);  // defaults == explicit bf16
    check(ob.fmt == r::TrunkFmt::bf16 && ob.trunk_fp8.empty(), "bf16 upload: fmt bf16, no fp8 buffers (the new path stays out)");
    check(ob2.bytes == ob.bytes, "bf16 upload with default options has the same bytes as the explicit bf16 one (" + std::to_string(ob.bytes) + ")");
    check(ob.bytes == r::trunk_layer_bytes(c, layer), "bf16 upload: bytes on the card = the plan's trunk_layer_bytes (" + std::to_string(ob.bytes) + " vs " +
                                                         std::to_string(r::trunk_layer_bytes(c, layer)) + ")");
    check(ob.attn.wq_a && ob.attn.wq_b && ob.sh_w1 && ob.sh_w3 && ob.sh_w2 && ob.gate_w, "bf16 upload: every Linear has its bf16 pointer");

    // ---- 4. the fp8 path -------------------------------------------------------------------------------
    const r::LayerWeights wf = dw_fp8.upload_layer(layer);
    check(wf.fmt == r::TrunkFmt::fp8, "fp8 upload: fmt fp8");
    check(wf.trunk_fp8.size() == lins.size(), "fp8 upload: one Fp8Mat per fp8 Linear of the format (" + std::to_string(wf.trunk_fp8.size()) + " of " + std::to_string(lins.size()) + ")");
    int64_t nulls = 0, kept = 0;
    for (const r::Fp8Mat &x : wf.trunk_fp8) {
      const uint16_t *bp = bf16_of(wf, x.name);
      if (!x.w || !x.s || x.bytes <= 0) ++nulls;
      if (bp) ++kept;
    }
    check(nulls == 0, "fp8 upload: every fp8 Linear has its codes, scales and a byte count");
    check(kept == 0, "fp8 upload: no fp8 Linear keeps a bf16 pointer (the GEMM reads the fp8 one)");
    check(wf.attn_norm && wf.ffn_norm && wf.hc_attn_fn && wf.gate_bias && wf.attn.attn_sink, "fp8 upload: the bf16 / f32 tensors of the layer are still uploaded");
    check(wf.bytes < ob.bytes, "fp8 upload: fewer bytes on the card than bf16 (" + std::to_string(wf.bytes) + " vs " + std::to_string(ob.bytes) + ", x" +
                                 std::to_string(static_cast<double>(ob.bytes) / static_cast<double>(wf.bytes)) + ")");

    // the oracle: dequantize the uploaded fp8 buffers on the host and compare with the bf16 upload, bit for bit
    int64_t worst = 0;
    std::string worst_name;
    for (const r::Fp8Mat &x : wf.trunk_fp8) {
      std::vector<uint16_t> back(static_cast<size_t>(x.n) * static_cast<size_t>(x.k));
      r::fp8_to_bf16_bits(x.w, x.s, x.n, x.k, x.block, back.data());
      const uint16_t *ref = bf16_of(ob, x.name);
      if (!ref) {
        check(false, "fp8 upload: no bf16 oracle pointer for " + x.name);
        continue;
      }
      int64_t first = -1;
      const int64_t bad = diff_bits(ref, back.data(), x.n * x.k, &first);
      if (bad > worst) {
        worst = bad;
        worst_name = x.name;
      }
    }
    check(worst == 0, std::string("fp8 upload: dequantized fp8 == the bf16 trunk bit for bit on all ") + std::to_string(lins.size()) + " Linears" + (worst ? " (worst " + worst_name + ": " + std::to_string(worst) + " elements)" : ""));

    // ---- 5. on-the-fly recovery from a bf16-only store ------------------------------------------------
    const r::UploadOptions of = uo32;  // a bf16-only store: the codes are recovered on the fly
    r::DeviceWeights dw_of(sb, budget, of);
    const r::LayerWeights w32 = dw_of.upload_layer(layer);
    int64_t bad32 = 0;
    for (const r::Fp8Mat &x : w32.trunk_fp8) {
      std::vector<uint16_t> back(static_cast<size_t>(x.n) * static_cast<size_t>(x.k));
      r::fp8_to_bf16_bits(x.w, x.s, x.n, x.k, x.block, back.data());
      int64_t first = -1;
      bad32 += diff_bits(bf16_of(ob, x.name), back.data(), x.n * x.k, &first);
    }
    check(bad32 == 0, "on-the-fly recovery at block 32 is exact on every element (" + std::to_string(bad32) + " of " + std::to_string(lins.size() * 1) + " Linears differ)");

    r::UploadOptions o128 = of;
    o128.trunk_fp8_block = 128;  // what this job's text asks for
    r::DeviceWeights dw_128(sb, budget, o128);
    bool threw128 = false;
    std::string msg128;
    try {
      (void)dw_128.upload_layer(layer);
    } catch (const std::exception &e) {
      threw128 = true;
      msg128 = e.what();
    }
    std::printf("     block 128 on a bf16-only store: %s\n", threw128 ? ("refused -- " + msg128).c_str() : "accepted");
    check(threw128, "on-the-fly recovery at block 128 is refused when it is not exact (the fp8 trunk must not change the numbers)");
    r::UploadOptions o128l = o128;
    o128l.fp8_allow_lossy = true;
    const r::LayerWeights w128 = r::DeviceWeights(sb, budget, o128l).upload_layer(layer);
    int64_t bad128 = 0, tot128 = 0;
    for (const r::Fp8Mat &x : w128.trunk_fp8) {
      std::vector<uint16_t> back(static_cast<size_t>(x.n) * static_cast<size_t>(x.k));
      r::fp8_to_bf16_bits(x.w, x.s, x.n, x.k, x.block, back.data());
      int64_t first = -1;
      bad128 += diff_bits(bf16_of(ob, x.name), back.data(), x.n * x.k, &first);
      tot128 += x.n * x.k;
    }
    std::printf("     block 128 measured: %ld of %ld elements of the trunk Linears are NOT the bf16 value (%.4f %%)\n", (long)bad128, (long)tot128,
                tot128 ? 100.0 * static_cast<double>(bad128) / static_cast<double>(tot128) : 0.0);

    // ---- 6. a file set that does not match the declared block -----------------------------------------
    r::UploadOptions obad = of;
    obad.trunk_fp8_block = 64;
    bool threw_bad = false;
    std::string msg_bad;
    try {
      (void)r::DeviceWeights(sf, budget, obad).upload_layer(layer);
    } catch (const std::exception &e) {
      threw_bad = true;
      msg_bad = e.what();
    }
    check(threw_bad && msg_bad.find("ceil(n / 64)") != std::string::npos, "a scale block that is not the file's is refused with the expected shape (" + msg_bad + ")");

    // ---- 6b. how much of that is the synthetic spread? (measurement, not a check) --------------------
    // The generator gives every 32 x 32 block a random e8m0 in [-6, 3], i.e. up to 9 binades between two sub-blocks of a
    // 128 x 128 block. Real weights spread less inside a block, so the same recovery is measured again on a narrow spread:
    // what changes is how much of a 128 block's dynamic range the smaller sub-blocks lose, not whether 32 is exact.
    {
      std::vector<std::pair<std::string, Fp8Src>> narrow;
      std::mt19937_64 rng2(777);
      for (const std::string &lin : lins) {
        const std::vector<d::TensorSpec> specs = d::layer_tensors(c, roles, layer);
        for (const d::TensorSpec &t : specs)
          if (t.name == pre + lin + ".weight") narrow.emplace_back(lin, make_fp8(t.shape[0], t.shape[1], rng2, -1, 1));
      }
      const fs::path dir_n = work / "narrow";
      fs::create_directories(dir_n);
      fs::copy_file(src_dir() + "/tests/data/ds41/config.json", dir_n / "config.json", fs::copy_options::overwrite_existing);
      write_trunk(dir_n, c, layer, narrow, false, rng2);
      const r::Store sn = r::Store::open({dir_n.string()});
      const r::LayerWeights obn = r::DeviceWeights(sn, budget, r::UploadOptions{}).upload_layer(layer);  // this store's own bf16 oracle
      for (const int blk : {32, 128}) {
        r::UploadOptions on = of;
        on.trunk_fp8_block = blk;
        on.fp8_allow_lossy = true;
        r::LayerWeights wn;
        try {
          wn = r::DeviceWeights(sn, budget, on).upload_layer(layer);
        } catch (const std::exception &e) {
          std::printf("     narrow spread, block %d: refused (%s)\n", blk, e.what());
          continue;
        }
        int64_t bad = 0, tot = 0;
        for (const r::Fp8Mat &x : wn.trunk_fp8) {
          std::vector<uint16_t> back(static_cast<size_t>(x.n) * static_cast<size_t>(x.k));
          r::fp8_to_bf16_bits(x.w, x.s, x.n, x.k, x.block, back.data());
          int64_t first = -1;
          bad += diff_bits(bf16_of(obn, x.name), back.data(), x.n * x.k, &first);
          tot += x.n * x.k;
        }
        std::printf("     narrow spread (3 binades per 32 block), block %d: %ld of %ld elements are not the bf16 value (%.4f %%)\n", blk, (long)bad, (long)tot,
                    tot ? 100.0 * static_cast<double>(bad) / static_cast<double>(tot) : 0.0);
      }
    }

    // ---- 7. repeat: the same run twice ---------------------------------------------------------------
    r::BudgetAllocator budget2(host, 64ull << 30);
    const r::LayerWeights wf2 = r::DeviceWeights(sf, budget2, of).upload_layer(layer);
    check(wf2.bytes == wf.bytes && wf2.trunk_fp8.size() == wf.trunk_fp8.size(), "the fp8 upload repeats: same bytes, same Linears (" + std::to_string(wf2.bytes) + ")");

    std::printf("\nds41-fp8-trunk-upload: %d passed, %d failed\n", g_checks - g_fails, g_fails);
    fs::remove_all(work);
    return g_fails ? 1 : 0;
  } catch (const std::exception &e) {
    std::printf("\nds41-fp8-trunk-upload: FAILED -- %s\n", e.what());
    return 2;
  }
}
