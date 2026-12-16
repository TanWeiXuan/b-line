// Xenithium · ds41 numerics study D3: where the fake-quant round trips sit relative to the rope and the bf16 roundings.
// Host only, plain g++, never opens a device. Our port on Xenithium (Niluthon, Apache-2.0); DeepSeek reference and weights MIT.
//
// For every golden prompt (p0..p5, pL), every golden file (prefill, or prefill_part + decode0..2) and the layers 0 and 2 it takes the
// reference's INPUT of a quantised stage out of the golden tensors, runs several placements of "rope / bf16 rounding / fake quant" with the kernels'
// own functions (attn_core.hpp: rope_tail, fq_fp8_block, fq_fp4_block, bfround) and counts bit differences against the golden OUTPUT.
//   KV   window row : kv_norm/out -> rope(tail) -> fq fp8 b32 (all 512)            vs attn/fakequant_fp8.out
//   O    attention  : sparse_attn.out -> inverse rope(tail) -> fq fp8 b32 (4096/head-row)  vs attn/fakequant_fp8.out#1   (and rope_inv.out)
//   COMP compressed : compressor.norm/out -> rope(tail, group start) -> fq fp4 b16 e4m3   vs attn/fakequant_fp4_b16.out
//   IDXK indexer key: indexer.k_norm/out -> rope(tail, group start) -> fq fp4 b32 e8m0    vs attn.indexer/fakequant_fp4_b32.out
// Placements: R = reference order (rope, bf16 round of the rotated tail, then fq); N = no bf16 round of the rotated tail; B = fq BEFORE the rope
// (rope then acts on the fq output, rounded); T = rope with the golden freqs_cis table (complex multiply) instead of the kernel's angle.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "attn_args.hpp"
#include "attn_comp.hpp"
#include "ds41_e2e_io.hpp"
#include "xenithium/arch/ds41/loader.hpp"

namespace A = xenithium::ds41::attn;
namespace ld = xenithium::arch::ds41;
using namespace e2e;

namespace {
struct Cnt {
  int64_t n = 0, bad = 0;
};
std::map<std::string, Cnt> g_cnt;  // key: stage/variant

inline uint16_t bits(float v) { return A::f2bf(v); }
void cmp(const std::string &key, const std::vector<float> &got, const std::vector<float> &gold) {
  Cnt &c = g_cnt[key];
  const size_t n = std::min(got.size(), gold.size());
  for (size_t i = 0; i < n; ++i) {
    c.n++;
    if (bits(got[i]) != bits(gold[i])) c.bad++;
  }
  if (got.size() != gold.size()) c.bad += 1000000000;  // shape mismatch is loud
}

std::vector<float> inv_freqs(const ld::Store &st, int ratio) {
  const auto &c = st.config();
  if (ratio == 0) return A::inv_freq_f32(c.rope_dim, c.rope_theta, 0, c.yarn_factor, c.yarn_beta_fast, c.yarn_beta_slow);
  return A::inv_freq_f32(c.rope_dim, c.compress_rope_theta, c.yarn_original_len, c.yarn_factor, c.yarn_beta_fast, c.yarn_beta_slow);
}
// torch: x * freqs_cis (complex fp32 multiply, no FMA), inverse = conjugate
void rope_table(float *x, const float *tab /*[32][2] of this position*/, bool inverse) {
  for (int i = 0; i < 32; ++i) {
    const float c = tab[2 * i], s = inverse ? -tab[2 * i + 1] : tab[2 * i + 1];
    const float a = x[2 * i], b = x[2 * i + 1];
    x[2 * i] = a * c - b * s;
    x[2 * i + 1] = a * s + b * c;
  }
}

// one row of `w` values whose last 64 are rotated; fq(row) = in place fake quant of the whole row
template <class FQ>
void place(char v, std::vector<float> &row, int w, const float *inv, int64_t pos, const float *tab, bool inverse, FQ fq) {
  float *tail = row.data() + w - 64;
  auto rope = [&](float *t) {
    if (v == 'T') {
      rope_table(t, tab + pos * 64, inverse);
    } else if (inverse) {
      A::rope_tail<true>(t, inv, pos);
    } else {
      A::rope_tail<false>(t, inv, pos);
    }
  };
  if (v == 'B') {
    fq(row.data());
    rope(tail);
    for (int i = 0; i < 64; ++i) tail[i] = A::bfround(tail[i]);
    return;
  }
  rope(tail);
  if (v != 'N') for (int i = 0; i < 64; ++i) tail[i] = A::bfround(tail[i]);
  fq(row.data());
}
}  // namespace

int main(int argc, char **argv) {
  std::string data = std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/octoserver-tests/xenithium-upgrades/xen-ds41-data";
  std::string variant = "fq1";
  std::vector<std::string> prompts = {"p0", "p1", "p2", "p3", "p4", "p5", "pL"};
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--data" && i + 1 < argc) data = argv[++i];
    else if (a == "--prompts" && i + 1 < argc) {
      prompts.clear();
      std::string s = argv[++i];
      size_t p = 0;
      while (p <= s.size()) {
        size_t q = s.find(',', p);
        prompts.push_back(s.substr(p, q == std::string::npos ? q : q - p));
        if (q == std::string::npos) break;
        p = q + 1;
      }
    }
  }
  ld::Store store = ld::Store::open({data + "/m1", data + "/m2"});
  St tabs = St::open(data + "/golden/rope_tables.safetensors");
  std::map<int, std::vector<float>> tab;  // layer -> [2048][32][2]
  tab[0] = tabs.f32("layers.0/freqs_cis");
  tab[2] = tabs.f32("layers.2/freqs_cis");
  const int ratio_of[3] = {0, 0, 2};
  int files_done = 0;
  for (const std::string &pr : prompts) {
    std::vector<std::string> files = {"prefill"};
    {
      std::vector<std::string> alt = {"prefill_part", "decode0", "decode1", "decode2"};
      if (pr != "pL") files.insert(files.end(), alt.begin(), alt.end());
    }
    int64_t pos0 = 0;
    for (const std::string &fn : files) {
      if (fn == "prefill_part") pos0 = 0;  // the decode chain restarts from the prefill-part file
      if (fn == "prefill") pos0 = 0;
      St g = St::open(data + "/golden/" + variant + "/" + pr + "/" + fn + ".safetensors");
      const int n = static_cast<int>(g.i64("embed/ids").size());
      for (int L : {0, 2}) {
        const int ratio = ratio_of[L];
        const std::string P = "layers." + std::to_string(L) + ".attn";
        const std::vector<float> inv = inv_freqs(store, ratio);
        const float *tb = tab[L].data();
        // ---- KV window row
        if (g.has(P + ".kv_norm/out") && g.has(P + "/fakequant_fp8.out")) {
          const std::vector<float> in = g.f32(P + ".kv_norm/out"), gold = g.f32(P + "/fakequant_fp8.out");
          for (char v : std::string("RNBT")) {
            std::vector<float> out(in.size());
            for (int t = 0; t < n; ++t) {
              std::vector<float> row(in.begin() + t * 512, in.begin() + (t + 1) * 512);
              place(v, row, 512, inv.data(), pos0 + t, tb, false, [](float *r) { A::fq_fp8_block(r, 512, 32); });
              std::copy(row.begin(), row.end(), out.begin() + t * 512);
            }
            cmp(std::string("KV   ") + v, out, gold);
          }
        }
        // ---- O: inverse rope + fp8 (rows of 512 per head)
        if (g.has(P + "/sparse_attn.out") && g.has(P + "/fakequant_fp8.out#1")) {
          const std::vector<float> in = g.f32(P + "/sparse_attn.out"), gold = g.f32(P + "/fakequant_fp8.out#1");
          const int64_t rows = static_cast<int64_t>(in.size()) / 512;
          for (char v : std::string("RNBT")) {
            std::vector<float> out(in.size());
            parfor(rows, [&](int64_t r) {
              const int t = static_cast<int>(r / 64);
              std::vector<float> row(in.begin() + r * 512, in.begin() + (r + 1) * 512);
              place(v, row, 512, inv.data(), pos0 + t, tb, true, [](float *x) { A::fq_fp8_block(x, 512, 32); });
              std::copy(row.begin(), row.end(), out.begin() + r * 512);
            }, 64);
            cmp(std::string("O    ") + v, out, gold);
          }
        }
        // ---- compressed KV (ratio 2 layer): group j starts at position (first member)
        const int64_t first_group = pos0 / (ratio ? ratio : 1);
        if (ratio > 0 && g.has(P + ".compressor.norm/out") && g.has(P + "/fakequant_fp4_b16.out")) {
          const std::vector<float> in = g.f32(P + ".compressor.norm/out"), gold = g.f32(P + "/fakequant_fp4_b16.out");
          const int m = static_cast<int>(in.size() / 512);
          for (char v : std::string("RNBT")) {
            std::vector<float> out(in.size());
            for (int j = 0; j < m; ++j) {
              std::vector<float> row(in.begin() + j * 512, in.begin() + (j + 1) * 512);
              place(v, row, 512, inv.data(), (first_group + j) * ratio, tb, false, [](float *x) { A::fq_fp4_block(x, 512, 16, true); });
              std::copy(row.begin(), row.end(), out.begin() + j * 512);
            }
            cmp(std::string("COMP ") + v, out, gold);
          }
        }
        // ---- indexer key
        if (ratio > 0 && g.has(P + ".indexer.k_norm/out") && g.has(P + ".indexer/fakequant_fp4_b32.out")) {
          const std::vector<float> in = g.f32(P + ".indexer.k_norm/out"), gold = g.f32(P + ".indexer/fakequant_fp4_b32.out");
          const int m = static_cast<int>(in.size() / 128);
          for (char v : std::string("RNBT")) {
            std::vector<float> out(in.size());
            for (int j = 0; j < m; ++j) {
              std::vector<float> row(in.begin() + j * 128, in.begin() + (j + 1) * 128);
              place(v, row, 128, inv.data(), (first_group + j) * ratio, tb, false, [](float *x) { A::fq_fp4_block(x, 128, 32, false); });
              std::copy(row.begin(), row.end(), out.begin() + j * 128);
            }
            cmp(std::string("IDXK ") + v, out, gold);
          }
        }
      }
      pos0 += n;
      ++files_done;
    }
  }
  std::printf("ds41_numerics_d3: %d golden files (%s), variant %s\n", files_done, data.c_str(), variant.c_str());
  std::printf("%-10s %14s %12s %10s\n", "stage/plc", "values", "mismatch", "fraction");
  for (auto &kv : g_cnt) std::printf("%-10s %14lld %12lld %10.3e\n", kv.first.c_str(), (long long)kv.second.n, (long long)kv.second.bad, kv.second.n ? (double)kv.second.bad / (double)kv.second.n : 0.0);
  int fail = 0;
  for (const char *k : {"KV   R", "O    R", "COMP R", "IDXK R"}) {
    auto it = g_cnt.find(k);
    if (it == g_cnt.end()) {
      std::printf("MISSING %s\n", k);
      ++fail;
    } else if (it->second.bad != 0) {
      std::printf("FAIL %s: %lld mismatches\n", k, (long long)it->second.bad);
      ++fail;
    }
  }
  std::printf("%s\n", fail ? "ds41_numerics_d3: FAILED" : "ds41_numerics_d3: reference placement R is bit exact on every stage");
  return fail ? 1 : 0;
}
