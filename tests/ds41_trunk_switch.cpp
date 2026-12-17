// ds-15 sub-5: the DS41_TRUNK=fp8|bf16 switch wiring of src/arch/ds41/device_weights.{hpp,cpp} + forward.cpp, host only, plain
// g++, never opens a device.
//
// What this proves, and what it does not:
//   * DS41_TRUNK is read in exactly one place (trunk_fmt_from_env): unset -> bf16, "bf16" / "fp8" exact, anything else refused;
//   * every default-constructed UploadOptions honors the switch (the runner's and the tests' included), and an explicit
//     `uo.trunk = ...` still overrides the environment;
//   * with DS41_TRUNK=fp8 the upload puts the checkpoint's fp8 Linears on the card as e4m3 + e8m0 (LayerWeights::fmt fp8, their
//     bf16 pointers null, fp8_mat() non-null) -- which is exactly the condition forward.cpp's trunk_gemm dispatch keys on, so
//     "DS41_TRUNK=fp8 selects the fp8 path" is proven at the data level for every trunk Linear of layers 0 and 2;
//   * the LayerWeights the dispatch reads carry an empty unwired set (c542: attn.wo_a grouped and ffn.shared_experts.w1/w2/w3 have fp8
//     GEMV kernels with XEN_DS41_GEMV on, the default), and the wired set (wq_a / wq_b / wkv / wo_b / indexer wq_b + those four) is
//     the set forward.cpp dispatches;
//   * the old refusals still throw where they threw: the bf16 default upload is byte-identical to the plan, and a scale block
//     that does not match the file set is still refused (now with the switch driven by the environment).
// It does NOT prove anything on a card, and it cannot compile forward.cpp (SYCL): the dispatch itself is checked by the icpx
// compile-only pass (sub-8's gate pattern) and by the diff that shows the bf16 call sites pass identical arguments.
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
// the environment is the switch under test: set / clear it, and never leak the test value into anything else
static void env_trunk(const char *v) {
  if (v) ::setenv("DS41_TRUNK", v, 1);
  else ::unsetenv("DS41_TRUNK");
}

// ---- one Linear's fp8 data the way the checkpoint stores it (fixture of tests/ds41_fp8_trunk_upload.cpp, sub-3) ---------------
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

// ---- a synthetic converted store (same as sub-3's: trunk-LNN.safetensors, optionally with its own fp8 file set) ----------------
static size_t elem_bytes(m::DType t) {
  if (t == m::DType::f32) return 4;
  if (t == m::DType::bf16 || t == m::DType::f16) return 2;
  return 1;  // f8_e4m3 / f8_e8m0 / i8
}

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
    keep.push_back(std::move(payload));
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

// the GEMM dispatch selection as forward.cpp reads it: fp8_mat() non-null -> trunk_gemm takes the gemm_fp8 branch, null -> gemm_bf16
static bool selects_fp8(const r::LayerWeights &lw, const std::string &lin) { return lw.fp8_mat(lin) != nullptr; }

int main() {
  try {
    const char *orig = ::getenv("DS41_TRUNK");
    const std::string orig_s = orig ? orig : "";
    const bool had_orig = orig != nullptr;
    const m::ModelConfig mc = m::ModelConfig::load(src_dir() + "/tests/data/ds41");
    const d::Config c = d::Config::parse(mc);
    const auto roles = d::role_table(c);
    std::printf("ds41-trunk-switch: hidden %d, moe_inter %d, checkpoint block %d\n", c.hidden, c.moe_inter, c.block);

    // ---- 1. the one env reader ------------------------------------------------------------------------------------------
    env_trunk(nullptr);
    check(r::trunk_fmt_from_env() == r::TrunkFmt::bf16, "DS41_TRUNK unset -> bf16 (the switch is OFF by default)");
    env_trunk("bf16");
    check(r::trunk_fmt_from_env() == r::TrunkFmt::bf16, "DS41_TRUNK=bf16 -> bf16");
    env_trunk("fp8");
    check(r::trunk_fmt_from_env() == r::TrunkFmt::fp8, "DS41_TRUNK=fp8 -> fp8");
    for (const char *bad : {"FP8", "fp16", "int4", "", " fp8", "fp8 "}) {
      env_trunk(bad);
      bool threw = false;
      std::string msg;
      try {
        (void)r::trunk_fmt_from_env();
      } catch (const std::exception &e) {
        threw = true;
        msg = e.what();
      }
      check(threw && msg.find("DS41_TRUNK") != std::string::npos, std::string("DS41_TRUNK=\"") + bad + "\" is refused, message names the variable");
    }

    // ---- 2. default-constructed options honor the switch; explicit overrides win ----------------------------------------
    env_trunk(nullptr);
    check(r::UploadOptions{}.trunk == r::TrunkFmt::bf16, "UploadOptions{} with no DS41_TRUNK -> bf16 (unchanged default)");
    env_trunk("fp8");
    check(r::UploadOptions{}.trunk == r::TrunkFmt::fp8, "UploadOptions{} with DS41_TRUNK=fp8 -> fp8 (the runner's default options follow the env)");
    {
      r::UploadOptions uo;  // constructed under DS41_TRUNK=fp8
      uo.trunk = r::TrunkFmt::bf16;
      check(uo.trunk == r::TrunkFmt::bf16, "explicit uo.trunk = bf16 overrides DS41_TRUNK=fp8");
    }
    env_trunk(nullptr);

    // ---- 3. the upload the switch drives, layers 0 and 2 (synthetic stores, host stands in for the card) ------------------
    std::mt19937_64 rng(20261210);
    r::HostAllocator host;
    r::BudgetAllocator budget(host, 64ull << 30);
    for (const int layer : {0, 2}) {
      const std::string pre = d::layer_prefix(c, layer);
      std::vector<std::string> lins = r::trunk_fp8_linears(c, layer);
      std::vector<std::pair<std::string, Fp8Src>> fp8;
      for (const std::string &lin : lins) {
        const std::vector<d::TensorSpec> specs = d::layer_tensors(c, roles, layer);
        const d::TensorSpec *spec = nullptr;
        for (const d::TensorSpec &t : specs)
          if (t.name == pre + lin + ".weight") spec = &t;
        if (!spec) throw std::runtime_error("trunk_fp8_linears returned a Linear that is not in the format: " + lin);
        fp8.emplace_back(lin, make_fp8(spec->shape[0], spec->shape[1], rng));
      }
      const fs::path work = fs::temp_directory_path() / ("ds15-trunk-switch-" + std::to_string(static_cast<long>(::getpid())) + "-" + std::to_string(layer));
      fs::remove_all(work);
      const fs::path dir_bf16 = work / "bf16", dir_fp8 = work / "fp8";
      fs::create_directories(dir_bf16);
      fs::create_directories(dir_fp8);
      fs::copy_file(src_dir() + "/tests/data/ds41/config.json", dir_bf16 / "config.json", fs::copy_options::overwrite_existing);
      fs::copy_file(src_dir() + "/tests/data/ds41/config.json", dir_fp8 / "config.json", fs::copy_options::overwrite_existing);
      write_trunk(dir_bf16, c, layer, fp8, false, rng);
      write_trunk(dir_fp8, c, layer, fp8, true, rng);
      const r::Store sb = r::Store::open({dir_bf16.string()}), sf = r::Store::open({dir_fp8.string()});
      std::printf("     layer %d: %zu fp8 Linears\n", layer, lins.size());

      // 3a. bf16 default with the env unset: the old path, byte-identical to the plan, nothing fp8 anywhere
      env_trunk(nullptr);
      r::UploadOptions uo_bf;
      uo_bf.verify_sha = false;
      const r::LayerWeights lb = r::DeviceWeights(sb, budget, uo_bf).upload_layer(layer);
      check(lb.fmt == r::TrunkFmt::bf16 && lb.trunk_fp8.empty(), "layer " + std::to_string(layer) + ": no DS41_TRUNK -> bf16 upload, no fp8 buffers");
      check(lb.bytes == r::trunk_layer_bytes(c, layer), "layer " + std::to_string(layer) + ": bf16 bytes = the plan's trunk_layer_bytes (" + std::to_string(lb.bytes) + ")");
      bool all_bf = lb.attn.wq_a && lb.attn.wq_b && lb.attn.wkv && lb.attn.wo_a && lb.attn.wo_b && lb.sh_w1 && lb.sh_w2 && lb.sh_w3 && lb.gate_w;
      check(all_bf, "layer " + std::to_string(layer) + ": every trunk Linear keeps its bf16 pointer (the old path is untouched)");
      bool none_sel = true;
      for (const std::string &lin : lins)
        if (selects_fp8(lb, lin)) none_sel = false;
      check(none_sel, "layer " + std::to_string(layer) + ": bf16 layer selects gemm_bf16 for every trunk Linear (fp8_mat null everywhere)");

      // 3b. DS41_TRUNK=fp8 with default options (only the file set's block is set explicitly): the fp8 upload
      env_trunk("fp8");
      r::UploadOptions uo_fp;
      uo_fp.verify_sha = false;
      uo_fp.trunk_fp8_block = 32;  // the block this synthetic file set stores; `trunk` itself comes from the environment
      check(uo_fp.trunk == r::TrunkFmt::fp8, "layer " + std::to_string(layer) + ": default options read DS41_TRUNK=fp8 at construction");
      const r::LayerWeights lf = r::DeviceWeights(sf, budget, uo_fp).upload_layer(layer);
      check(lf.fmt == r::TrunkFmt::fp8, "layer " + std::to_string(layer) + ": DS41_TRUNK=fp8 -> upload fmt fp8");
      check(lf.trunk_fp8.size() == lins.size(), "layer " + std::to_string(layer) + ": one Fp8Mat per fp8 Linear of the format (" + std::to_string(lf.trunk_fp8.size()) + " of " + std::to_string(lins.size()) + ")");
      int64_t nulls = 0, kept = 0, sel = 0;
      for (const r::Fp8Mat &x : lf.trunk_fp8) {
        if (!x.w || !x.s || x.bytes <= 0) ++nulls;
        if (bf16_of(lf, x.name)) ++kept;
        if (selects_fp8(lf, x.name)) ++sel;
      }
      check(nulls == 0, "layer " + std::to_string(layer) + ": every fp8 Linear has codes, scales and a byte count");
      check(kept == 0, "layer " + std::to_string(layer) + ": no fp8 Linear keeps a bf16 pointer (trunk_gemm must take the fp8 branch)");
      check(sel == static_cast<int64_t>(lins.size()), "layer " + std::to_string(layer) + ": DS41_TRUNK=fp8 selects the fp8 path for all " + std::to_string(lins.size()) + " trunk Linears");
      check(lf.bytes < lb.bytes, "layer " + std::to_string(layer) + ": fp8 upload is smaller than the bf16 one (" + std::to_string(lf.bytes) + " vs " + std::to_string(lb.bytes) + ")");
      // the non-fp8 tensors of the layer are still there (the switch only touches the trunk Linears)
      check(lf.attn_norm && lf.ffn_norm && lf.hc_attn_fn && lf.gate_bias && lf.attn.attn_sink && lf.gate_w, "layer " + std::to_string(layer) + ": norms / hc / router / sink still uploaded bf16 / f32");

      // 3c. the wired set (what forward.cpp dispatches) and the unwired set (what it refuses) are exactly as documented
      // c542: with XEN_DS41_GEMV on (default) the grouped wo_a and the shared experts have fp8 GEMV kernels too: nothing is unwired any more
      const std::vector<std::string> wired = {"attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_b", "attn.indexer.wq_b", "attn.wo_a",
                                              "ffn.shared_experts.w1", "ffn.shared_experts.w2", "ffn.shared_experts.w3"};
      std::vector<std::string> un = r::trunk_fp8_unwired_linears(lf);
      std::vector<std::string> un_sorted = un;
      std::sort(un_sorted.begin(), un_sorted.end());
      std::vector<std::string> want = {};
      std::sort(want.begin(), want.end());
      check(un_sorted == want, "layer " + std::to_string(layer) + ": the unwired fp8 set forward.cpp refuses is empty (c542: wo_a and the shared experts have fp8 GEMV kernels)");
      bool wires_ok = true;
      for (const std::string &lin : lins) {
        const bool exp = std::find(wired.begin(), wired.end(), lin) != wired.end();
        if (r::trunk_gemm_fp8_supported(lin) != exp) wires_ok = false;
      }
      check(wires_ok, "layer " + std::to_string(layer) + ": trunk_gemm_fp8_supported is true for the dispatched Linears only");

      // 3d. explicit trunk = bf16 beats the environment (the bf16-only store: it is the store that format's bf16 upload reads)
      r::UploadOptions uo_ob = uo_fp;  // constructed under DS41_TRUNK=fp8
      uo_ob.trunk = r::TrunkFmt::bf16;
      const r::LayerWeights lo = r::DeviceWeights(sb, budget, uo_ob).upload_layer(layer);
      check(lo.fmt == r::TrunkFmt::bf16 && lo.trunk_fp8.empty() && lo.bytes == lb.bytes, "layer " + std::to_string(layer) + ": explicit uo.trunk = bf16 wins over DS41_TRUNK=fp8");

      // 3e. the old refusals still throw where they threw, now with the switch driven by the environment
      r::UploadOptions uo_bad = uo_fp;
      uo_bad.trunk_fp8_block = 64;  // the file set stores 32
      bool threw = false;
      try {
        (void)r::DeviceWeights(sf, budget, uo_bad).upload_layer(layer);
      } catch (const std::exception &e) {
        threw = true;
      }
      check(threw, "layer " + std::to_string(layer) + ": a scale block that does not match the file set is still refused");
      fs::remove_all(work);
    }

    // ---- 4. restore the environment and report -------------------------------------------------------------------------
    if (had_orig) env_trunk(orig_s.c_str());
    else env_trunk(nullptr);
    std::printf("%s (%d failing check(s))\n", g_fails ? "FAILURES" : "ALL PASS", g_fails);
    return g_fails ? 1 : 0;
  } catch (const std::exception &e) {
    std::printf("EXCEPTION: %s\n", e.what());
    return 2;
  }
}