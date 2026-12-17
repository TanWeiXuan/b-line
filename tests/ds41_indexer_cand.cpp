// Xenithium · ds41 host gate (c319 ds41-next): the candidate-block (two-level) indexer flow of layers 20 .. 39.
// Host only: no SYCL, no device, no files, no GPU. What it proves:
//   1. the role table of the real config shape gives the flow its modes (2/8/14 full, 20 source, 24/28/32/36 uses, the rest none);
//   2. cand_flow.hpp's order of operations and its carry rules (level two without a source, or with a stale width, throws);
//   3. layer 20 / layer 24 / layer 28 run through cand::indexer_step with the CPU twins of the kernels give the SAME ids as the M1 reference
//      (ref::select_candidate_blocks + ref::indexer_topk) on a prefill chunk and a decode token, with the candidate set really restricting
//      the level-two layers (cap of 80 blocks (640 rows >= top-512) on 3000 rows; the production cap of 2048 blocks on 20,000 rows);
//   4. sizes: candidate rows always fit the score row; the default is OFF (XEN_DS41_CAND) and the extra scratch exists only when it is on.
// Build and run: tests/ds41_indexer_cand_build.sh build && tests/ds41_indexer_cand_build.sh run   (or ctest -R ds41-indexer-cand)
// Our port on Niluthon's Xenithium (Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "arch/ds41/runtime_plan.hpp"
#include "attn_args.hpp"
#include "cand_flow.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/arch/deepseek41/ref.hpp"

namespace A = xenithium::ds41::attn;
namespace C = xenithium::ds41::cand;
namespace R = xenithium::arch::deepseek41::ref;
namespace d = xenithium::arch::deepseek41;

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const std::string &what) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::printf("FAIL  %s\n", what.c_str());
  }
}

std::mt19937_64 rng(20261208);
float nrand(float s) { return std::normal_distribution<float>(0.f, s)(rng); }
std::vector<float> randv(size_t n, float s) {
  std::vector<float> v(n);
  for (auto &x : v) x = A::bfround(nrand(s));
  return v;
}
std::vector<uint16_t> to_bf(const std::vector<float> &v) {
  std::vector<uint16_t> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = A::f2bf(v[i]);
  return o;
}

// ---- 1. roles ---------------------------------------------------------------------------------------------------------------------------
d::Config real_shape() {
  d::Config c;
  c.layers = 40;
  c.mtp_layers = 3;
  c.compress_ratios.assign(43, 0);
  for (int l = 2; l < 20; ++l) c.compress_ratios[static_cast<size_t>(l)] = 2;
  for (int l = 20; l < 40; ++l) c.compress_ratios[static_cast<size_t>(l)] = 1;
  c.kv_sources = {2, 8, 14, 20};
  c.index_sources = {2, 8, 14, 20, 24, 28, 32, 36};
  c.candidate_source = 20;
  c.candidate_blocks = 2048;
  c.candidate_block_size = 8;
  c.index_topk = 512;
  return c;
}
void test_roles() {
  std::printf("[roles] mode of every layer of the real shape\n");
  const d::Config c = real_shape();
  const auto roles = d::role_table(c);
  int full = 0, src = 0, uses = 0, none = 0;
  bool ok = true;
  for (int l = 0; l < 40; ++l) {
    const auto &r = roles[static_cast<size_t>(l)];
    const C::Mode m = C::mode_of(r.index_source, r.candidate_source, r.uses_candidates);
    const bool is_full = l == 2 || l == 8 || l == 14;
    const bool is_use = l == 24 || l == 28 || l == 32 || l == 36;
    const C::Mode want = is_full ? C::Mode::full : l == 20 ? C::Mode::source : is_use ? C::Mode::uses : C::Mode::none;
    ok &= m == want;
    full += m == C::Mode::full, src += m == C::Mode::source, uses += m == C::Mode::uses, none += m == C::Mode::none;
  }
  check(ok, "layers 2/8/14 full, 20 source, 24/28/32/36 uses, every other trunk layer none");
  check(full == 3 && src == 1 && uses == 4 && none == 32, "3 full + 1 source + 4 uses + 32 none = 40 layers");
}

// ---- 2. order and carry -----------------------------------------------------------------------------------------------------------------
void test_order() {
  std::printf("[order] steps per mode, carry rules\n");
  std::string log;
  C::Ops ops;
  ops.score_full = [&] { log += "F"; };
  ops.block_select = [&](int b) { log += "B" + std::to_string(b) + ";"; };
  ops.score_cand = [&](int b) { log += "c" + std::to_string(b) + ";"; };
  ops.select_full = [&] { log += "S"; };
  ops.select_cand = [&](int b) { log += "s" + std::to_string(b) + ";"; };
  C::Carry carry;
  C::indexer_step(C::Mode::none, 100, 2048, carry, ops);
  check(log.empty(), "mode none does nothing");
  C::indexer_step(C::Mode::full, 100, 2048, carry, ops);
  check(log == "FS" && !carry.valid, "full = score_full, select_full; no carry made");
  log.clear();
  C::indexer_step(C::Mode::source, 100, 2048, carry, ops);
  check(log == "FB13;S" && carry.valid && carry.blocks == 13 && carry.width == 100, "source = score_full, block_select(13 of 100 rows), select_full (unmasked, last)");
  log.clear();
  C::indexer_step(C::Mode::uses, 100, 2048, carry, ops);
  C::indexer_step(C::Mode::uses, 100, 2048, carry, ops);
  check(log == "c13;s13;c13;s13;", "uses = score_cand, select_cand; the carry serves layers 24, 28, ... of the call");
  bool threw = false;
  try {
    C::indexer_step(C::Mode::uses, 101, 2048, carry, ops);
  } catch (const std::logic_error &) {
    threw = true;
  }
  check(threw, "a level-two layer scoring another width than the carry was made for throws");
  carry.clear();
  threw = false;
  try {
    C::indexer_step(C::Mode::uses, 100, 2048, carry, ops);
  } catch (const std::logic_error &) {
    threw = true;
  }
  check(threw && !carry.valid, "a level-two layer without a carry (cleared per call) throws");
  log.clear();
  C::indexer_step(C::Mode::source, 100000, 2048, carry, ops);
  check(carry.blocks == 2048, "block count caps at the configured 2048");
}

// ---- 3. against the reference ---------------------------------------------------------------------------------------------------------
// One call of `tokens` tokens at positions pos0 .. : layer 20 (source) then layers 24 and 28 (uses, own q / weights, SAME keys), ratio 1, keys = layer 20's.
// Reference: score_l = indexer_scores(q_l, keys, visible), mask = select_candidate_blocks(score_20), ids_20 = topk(score_20, no mask),
// ids_l = indexer_topk(score_l, mask).
struct Case {
  const char *name;
  int g;          // key rows written (width)
  int tokens;     // tokens in the call
  int max_blocks; // candidate_topk_blocks
};
void run_case(const Case &cs) {
  const int g = cs.g, T = cs.tokens, topk = 512;
  const std::vector<float> keys_f = randv(static_cast<size_t>(g) * 128, 1.f);
  const std::vector<uint16_t> keys = to_bf(keys_f);
  // visible rows of token t: it sees its own position and everything before it; the call ends at row g (ratio 1)
  std::vector<int32_t> vis(static_cast<size_t>(T));
  for (int t = 0; t < T; ++t) vis[static_cast<size_t>(t)] = g - (T - 1 - t);
  const int stride = static_cast<int>(C::score_stride(g));
  const int layers = 3;  // 20, 24, 28
  std::vector<std::vector<uint16_t>> qb(layers), wb(layers);
  std::vector<std::vector<float>> qf(layers), wf(layers);
  for (int l = 0; l < layers; ++l) {
    qf[static_cast<size_t>(l)] = randv(static_cast<size_t>(T) * 32 * 128, 1.f);
    wf[static_cast<size_t>(l)] = randv(static_cast<size_t>(T) * 32, 1.f);
    qb[static_cast<size_t>(l)] = to_bf(qf[static_cast<size_t>(l)]);
    wb[static_cast<size_t>(l)] = to_bf(wf[static_cast<size_t>(l)]);
  }
  const int max_blocks = cs.max_blocks;
  std::vector<float> score(static_cast<size_t>(T) * stride);
  std::vector<int32_t> cblk(static_cast<size_t>(T) * max_blocks), ncblk(static_cast<size_t>(T)), ids(static_cast<size_t>(T) * topk), nvalid(static_cast<size_t>(T));
  C::Carry carry;
  int bad_ids = 0, bad_cnt = 0, restricted = 0, rows_total = 0;
  for (int l = 0; l < layers; ++l) {
    const C::Mode mode = l == 0 ? C::Mode::source : C::Mode::uses;
    A::IdxScoreArgs sa;
    sa.tokens = T;
    sa.q = qb[static_cast<size_t>(l)].data();
    sa.w = wb[static_cast<size_t>(l)].data();
    sa.wscale = 0.015625f;
    sa.keys = keys.data();
    sa.keys_tok_stride = 0;
    sa.width = g;
    sa.visible = vis.data();
    sa.score = score.data();
    sa.stride = stride;
    A::SelectArgs se;
    se.tokens = T;
    se.score = score.data();
    se.stride = stride;
    se.width = g;
    se.visible = vis.data();
    se.topk = topk;
    se.ids = ids.data();
    se.nvalid = nvalid.data();
    C::Ops ops;
    ops.score_full = [&] { A::idx_score_cpu(sa); };
    ops.block_select = [&](int blocks) {
      A::BlockSelectArgs ba;
      ba.tokens = T;
      ba.score = score.data();
      ba.stride = stride;
      ba.width = g;
      ba.visible = vis.data();
      ba.blocks = blocks;
      ba.cblk = cblk.data();
      ba.ncblk = ncblk.data();
      A::idx_block_select_cpu(ba);
    };
    ops.score_cand = [&](int blocks) {
      A::IdxScoreArgs ca = sa;
      ca.width = blocks * C::kBlockRows;
      ca.cblk = cblk.data();
      ca.cblk_w = blocks;
      ca.ncblk = ncblk.data();
      A::idx_score_cpu(ca);
    };
    ops.select_full = [&] { A::idx_select_cpu(se); };
    ops.select_cand = [&](int blocks) {
      A::SelectArgs c2 = se;
      c2.width = blocks * C::kBlockRows;
      c2.cblk = cblk.data();
      c2.cblk_w = blocks;
      c2.ncblk = ncblk.data();
      A::idx_select_cpu(c2);
    };
    // the candidate rows of every token must fit the score row (the forward sizes it with score_stride)
    C::indexer_step(mode, g, max_blocks, carry, ops);
    if (mode == C::Mode::source) check(carry.blocks * C::kBlockRows <= stride, std::string(cs.name) + ": candidate rows fit the score row");

    // reference, per token
    std::vector<float> w(32), rs(static_cast<size_t>(g)), rs0(static_cast<size_t>(g));
    for (int t = 0; t < T; ++t) {
      const int v = vis[static_cast<size_t>(t)];
      auto ref_scores = [&](int layer, std::vector<float> &out) {
        for (int h = 0; h < 32; ++h) w[static_cast<size_t>(h)] = A::bfround(A::bf16f(wb[static_cast<size_t>(layer)][static_cast<size_t>(t) * 32 + h]) * 0.015625f);
        R::indexer_scores(qf[static_cast<size_t>(layer)].data() + static_cast<size_t>(t) * 32 * 128, keys_f.data(), g, 32, 128, w.data(), v, out.data());
      };
      ref_scores(0, rs0);  // layer 20's scores define the mask for every later layer
      std::vector<uint8_t> mask(static_cast<size_t>(g));
      R::select_candidate_blocks(rs0.data(), g, v, max_blocks, C::kBlockRows, mask.data());
      std::vector<int> want(static_cast<size_t>(std::min(topk, g)), -1);
      if (mode == C::Mode::source) {
        R::indexer_topk(rs0.data(), g, v, nullptr, topk, 0, want.data());
      } else {
        ref_scores(l, rs);
        R::indexer_topk(rs.data(), g, v, mask.data(), topk, 0, want.data());
        int masked_out = 0;
        for (int i = 0; i < v; ++i) masked_out += !mask[static_cast<size_t>(i)];
        restricted += masked_out > 0;
      }
      // ids: -1 filled to topk in the kernel, to min(topk, g) in the reference
      bool same = true;
      int cnt = 0;
      for (int j = 0; j < topk; ++j) {
        const int a = ids[static_cast<size_t>(t) * topk + j], b = j < static_cast<int>(want.size()) ? want[static_cast<size_t>(j)] : -1;
        same &= a == b;
        cnt += a >= 0;
      }
      bad_ids += !same;
      int wc = 0;
      for (int x : want) wc += x >= 0;
      bad_cnt += nvalid[static_cast<size_t>(t)] != wc || cnt != wc;
      rows_total += mode != C::Mode::source;
    }
  }
  check(bad_ids == 0, std::string(cs.name) + ": every top-" + std::to_string(topk) + " id list equals the reference (layer 20 unmasked, layers 24 / 28 masked)");
  check(bad_cnt == 0, std::string(cs.name) + ": valid counts equal the reference");
  std::printf("  %s: %d rows, %d tokens, %d blocks cap -> %d candidate blocks; %d of %d level-two rows really masked something out\n", cs.name, g, T, max_blocks, carry.blocks, restricted, rows_total);
}

// ---- 4. sizes and the default --------------------------------------------------------------------------------------------------------
void test_sizes_and_default() {
  std::printf("[sizes] score row, default off, extra scratch only when on\n");
  bool fit = true;
  for (int64_t w : {1, 7, 8, 9, 511, 512, 16383, 16384, 16385, 40000, 1000000}) {
    const int blocks = C::blocks_for(w, 2048);
    fit &= static_cast<int64_t>(blocks) * C::kBlockRows <= C::score_stride(w);
    fit &= static_cast<int64_t>(blocks) * C::kBlockRows >= std::min<int64_t>(w, 512);  // enough candidate rows for top-512
    fit &= C::score_stride(w) % C::kBlockRows == 0 && C::score_stride(w) >= w;
  }
  check(fit, "blocks * 8 <= score_stride(width), >= min(width, 512), stride multiple of 8, for widths 1 .. 1M");
  unsetenv("XEN_DS41_CAND");
  check(!C::enabled(), "XEN_DS41_CAND unset = off (default)");
  setenv("XEN_DS41_CAND", "0", 1);
  check(!C::enabled(), "XEN_DS41_CAND=0 = off");
  setenv("XEN_DS41_CAND", "1", 1);
  check(C::enabled(), "XEN_DS41_CAND=1 = on");
  unsetenv("XEN_DS41_CAND");
  d::Config c = real_shape();
  c.hidden = 5120, c.hc_mult = 4, c.q_lora = 1280, c.heads = 64, c.head_dim = 512, c.o_groups = 8, c.o_lora = 1024, c.index_heads = 32, c.index_dim = 128, c.vocab = 129280;
  c.n_routed = 384, c.topk = 6, c.moe_inter = 2304;
  const auto off = xenithium::arch::ds41::scratch_layout(c, 2048, 4096);
  const auto on = xenithium::arch::ds41::scratch_layout(c, 2048, 4096, 4, 5, c.candidate_blocks);
  auto find = [](const std::vector<xenithium::arch::ds41::ScratchBuf> &v, const std::string &n) -> int64_t {
    for (const auto &b : v)
      if (b.name == n) return b.bytes;
    return -1;
  };
  check(find(off, "idx_cblk") == -1, "default layout has no idx_cblk");
  check(find(on, "idx_cblk") >= 2048LL * 2048 * 4 && off.size() + 1 == on.size(), "with candidates: one more buffer, >= 2048 rows x 2048 blocks x 4 B (16 MiB)");
  int64_t sum_off = 0, sum_on = 0;
  for (const auto &b : off) sum_off += b.bytes;
  for (const auto &b : on) sum_on += b.bytes;
  check(sum_on - sum_off == find(on, "idx_cblk"), "nothing else in the layout moved");
}
}  // namespace

int main() {
  test_roles();
  test_order();
  std::printf("[flow] cand::indexer_step with the CPU kernels vs the M1 reference\n");
  run_case({"short 700 rows (all blocks stay)", 700, 4, 2048});
  run_case({"tiny 5 rows (< top-512, decode)", 5, 1, 2048});
  run_case({"capped 3000 rows / 80 blocks, prefill chunk", 3000, 3, 80});
  run_case({"capped 3000 rows / 80 blocks, decode", 3000, 1, 80});
  run_case({"production 20000 rows / 2048 blocks, decode", 20000, 1, 2048});
  test_sizes_and_default();
  std::printf("ds41-indexer-cand: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
// Note on the cap: the reference takes top-512 over the WHOLE row with the non-candidate rows at -inf, so a cap whose rows barely reach 512 (64 blocks x 8) and
// whose newest block is partly invisible lets -inf rows fill the list (the reference then reports masked rows as valid). The real config has 2048 x 8 = 16384 rows
// and Config::check() requires blocks * size >= index_topk; the capped cases above therefore use 80 blocks.
