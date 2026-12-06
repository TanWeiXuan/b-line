// Xenithium · exact per-card decode-step VRAM and host-staging accounting for qwen38.
//
// Pure-CPU header (no SYCL dependency): shared by qwen38 Model load stats, serve.cpp startup print / --plan estimate,
// and host unit tests. Every formula matches the exact byte allocations in head.cpp, head_cands.cpp, model.cpp,
// drafter.cpp, dflash.cpp, moe.cpp, qsa.cpp, gdn.cpp and wire.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

#include "xenithium/kernels/rows.hpp"

namespace xenithium::arch::qwen38 {

// Buffer-row tier for decode step allocations:
// default (step_rows_cap <= 64) stays at 64 rows so enabling 128-row kernel support costs zero extra VRAM on large
// per-step buffers (Head logits, QSA score/part/pair, GDN tree_S, MTP logits, HeadCands, activations) until opted in.
constexpr int step_buf_rows_for(int step_rows_cap) {
  return step_rows_cap > kernels::kStepRows64 ? kernels::kMaxRows : kernels::kStepRows64;
}

struct StepVramSpec {
  int cards = 4;
  int step_rows_cap = kernels::kStepRows64;  // 32, 64, or 128
  int64_t context = 262144;                  // rounded up to 64
  int layers = 60;                           // total decoder layers (15 QSA + 45 GDN on Qwen3.8 Flash-Next)
  int qsa_layers = 15;
  int hidden = 2560;
  int hc_streams = 4;
  int hc_lowrank = 256;
  int64_t vocab = 248320;
  int moe_experts = 512;
  int moe_inter = 1024;
  int moe_topk = 10;
  int moe_shared_inter = 1024;
  bool moe_tp = true;
  bool moe_a8 = false;
  int qsa_q_heads = 24;
  int qsa_kv_heads = 2;
  bool kv_split_tokens = false;
  int gdn_nk = 16;
  int gdn_nv = 32;
  int gdn_dk = 128;
  int gdn_dv = 128;
  int ple_dim = 2560;
  int ple_kv_n = 0;         // 0 = (hc_streams + 1) * hidden (PleShape::kv_n())
  bool has_dflash = false;
  bool dflash_tree = false;
  int dflash_vocab = 98304;  // 0 = full vocab; >0 => (dflash_vocab + 128) / cards per card
  int dflash_q_heads = 16;
  int dflash_kv_heads = 4;
  int dflash_inter = 8192;
  int dflash_target_layers = 5;
  int dflash_window = 2048;
  int dflash_sel_rank = 64;
  int dflash_conv_taps = 2;
  int dflash_conv_group = 16;
  bool has_mtp = false;
  bool host_staged = false;  // Fabric::host_staged() (XEN_P2P_MODE=host or topo without full P2P)
  bool pair_direct = false;  // Fabric::pair_direct_peer() (XEN_P2P_MODE=topo with XEN_P2P_TOPO_RC=1)
  size_t moe_route_bytes = 0;  // 0 = exact compile-time estimate; Model passes sizeof(kernels::MoeRoute)
};

struct StepVramBreakdown {
  int step_rows_cap = 0;
  int buf_rows = 0;
  size_t head_vram = 0;         // Head::Card decode buffers (res, lora, xn, s, gate, out, logits, tokens, pick scratch)
  size_t head_cands_vram = 0;   // HeadCands per-card device buffers
  size_t core_act_vram = 0;     // xa, ya, xm, ym, lp, ple_sc, gsc
  size_t moe_vram = 0;          // msc.logits, route, h, partial, xr, acc (+ a8 buffers if enabled)
  size_t qsa_vram = 0;          // qsc buffers (+ pend, pair inbox if VRAM, tree tkc if enabled)
  size_t gdn_tree_vram = 0;     // K.tree_S (if dflash_tree)
  size_t wire_vram = 0;         // decode pw/mw/owner mailboxes & copy recv in VRAM (0 in pure host mode!)
  size_t dflash_vram = 0;       // DFlash decode step buffers + wires in VRAM (excluding weights & rings)
  size_t mtp_vram = 0;          // MTP decode step buffers in VRAM (excluding weights, experts & KV)
  size_t total_vram = 0;        // exact per-card decode-step VRAM (bytes)
  size_t wire_host_total = 0;   // total host-pinned decode wire/staging RAM across all cards (bytes)
  size_t other_host_total = 0;  // total host-pinned decode buffers across all cards (ple, head_cands, lg_host, mtp, dflash)
  size_t total_host = 0;        // wire_host_total + other_host_total (bytes, system-wide)
};

namespace detail {

constexpr size_t min_bytes(size_t b, size_t floor) { return b < floor ? floor : b; }

constexpr size_t df_attn_part_floats_est(int rows, int seg_rows, int hq, int window) {
  constexpr int kDfChunk = 32;
  constexpr int kDfDim = 128;
  const int sr = seg_rows > 0 ? seg_rows : rows;
  const int segs = (rows + sr - 1) / sr;
  const int nc = (window + kDfChunk - 1) / kDfChunk + 1;
  return static_cast<size_t>(segs) * static_cast<size_t>(hq) * static_cast<size_t>(sr) * static_cast<size_t>(nc) * (kDfDim + 2);
}

// Compile-time MoeRoute size estimate when sizeof(MoeRoute) is not passed directly (matches moe.hpp layout with
// kMoeRows = kMaxShape = 128, kMoeMaxSlots = 1024, kMoeMaxTopk = 16, kMoeCpuMax = 256).
constexpr size_t moe_route_bytes_est() {
  constexpr size_t kR = kernels::kMaxShape;
  constexpr size_t kS = 1024;
  constexpr size_t kT = 16;
  constexpr size_t kCpu = 256;
  // count(4) + expert[kS](4096) + pad(4) + blob[kS](8192) + 4*mask[kS](16384) + weight[kR][kS](4*kR*kS)
  // + shared_gate[kR](4*kR) + shared_lo/hi(8) + ids[kR][kT](4*kR*kT) + topw[kR][kT](4*kR*kT)
  // + row_slot[kR][kT](2*kR*kT) + row_n[kR](4*kR) + cpu_n/req(8) + cpu_slot[256](1024) + pad(0)
  // + cpu_blob[256](2048) + cpu_mask[256](1024)
  return 4 + kS * 4 + 4 + kS * 8 + 4 * kS * 4 + kR * kS * 4 + kR * 4 + 8 + kR * kT * 4 + kR * kT * 4 + kR * kT * 2 + kR * 4 + 8 + kCpu * 4 + kCpu * 8 + kCpu * 4;
}

}  // namespace detail

inline StepVramBreakdown compute_step_vram(const StepVramSpec &sp) {
  StepVramBreakdown b;
  b.step_rows_cap = sp.step_rows_cap;
  const int C = std::max(1, sp.cards);
  const int R = step_buf_rows_for(sp.step_rows_cap);
  b.buf_rows = R;
  const size_t Ru = static_cast<size_t>(R);
  const size_t H = static_cast<size_t>(sp.hidden);
  const size_t W = static_cast<size_t>(sp.hc_streams) * H;
  const size_t LR = static_cast<size_t>(sp.hc_lowrank);
  const size_t lora_ld = std::max<size_t>(LR, static_cast<size_t>((sp.hc_lowrank + sp.hc_streams + 15) / 16 * 16));
  const size_t vpc = static_cast<size_t>(sp.vocab / C);
  const int64_t cap = std::max<int64_t>(64, (sp.context + 63) / 64 * 64);

  auto add_mailbox = [&](size_t bytes) {
    if (sp.host_staged) b.wire_host_total += bytes * static_cast<size_t>(C);
    else b.wire_vram += bytes;
  };

  // ---- 1. Head (head.cpp) ----
  {
    const size_t pick_chunks = (vpc + 4095) / 4096;
    b.head_vram += 2 * detail::min_bytes(Ru * W * 2, 4096);                 // st.res[0..1]
    b.head_vram += 2 * detail::min_bytes(Ru * lora_ld * 4, 4096);           // st.lora[0..1]
    b.head_vram += detail::min_bytes(Ru * W * 2, 4096);                     // xn
    b.head_vram += detail::min_bytes(Ru * LR * 2, 4096);                    // s
    b.head_vram += detail::min_bytes(Ru * W * 4, 4096);                     // gate
    b.head_vram += detail::min_bytes(Ru * H * 2, 4096);                     // out
    b.head_vram += detail::min_bytes(Ru * vpc * 4, 4096);                   // logits
    b.head_vram += detail::min_bytes(static_cast<size_t>(kernels::kMaxRows) * 4, 4096);  // tokens
    b.head_vram += detail::min_bytes(static_cast<size_t>(kernels::kMaxRows) * pick_chunks * 8, 4096);  // pick scratch
    if (C > 1) {
      b.head_vram += 4096 + 4096;  // wire.step + wire.error
      add_mailbox(4096);           // wire.inbox
      if (sp.pair_direct) b.wire_vram += 4096;  // wire.hop1_inbox
    }
    b.other_host_total += 4096;  // ids_host_
  }

  // ---- 2. HeadCands (head_cands.cpp) ----
  {
    const size_t nt = vpc / 16;
    const size_t ns = (nt + 15) / 16;
    const size_t parts = (ns + 511) / 512;
    const size_t T = 32 * parts;
    const size_t scratch = static_cast<size_t>(kernels::kMaxRows) * (nt + ns) * 4;
    b.head_cands_vram += scratch + Ru * T * 4 + Ru * T * 16 * 4;
    b.other_host_total += static_cast<size_t>(C) * (Ru * T * 4 + Ru * T * 16 * 4);
  }

  // ---- 3. Core decode activations, GDN scratch, PLE scratch, logprob (model.cpp) ----
  {
    b.core_act_vram += 4 * detail::min_bytes(Ru * H * 2, 64);  // xa, ya, xm, ym
    b.core_act_vram += detail::min_bytes(static_cast<size_t>(kernels::kMaxRows) * 64 * 4, 64);  // lp (kLpMaxRows * kLpRec * 4)
    const size_t gdn_nv_c = static_cast<size_t>(sp.gdn_nv / C);
    const size_t gdn_nk_c = static_cast<size_t>(sp.gdn_nk / C);
    const size_t gdn_val_w = gdn_nv_c * static_cast<size_t>(sp.gdn_dv);
    const size_t gdn_qkvz_n = 2 * gdn_nk_c * static_cast<size_t>(sp.gdn_dk) + 2 * gdn_val_w;
    b.core_act_vram += detail::min_bytes(Ru * gdn_val_w * 2, 64);   // gsc.core
    b.core_act_vram += detail::min_bytes(Ru * H * 4, 64);           // gsc.partial
    b.core_act_vram += detail::min_bytes(Ru * gdn_qkvz_n * 4, 64);  // gsc.y
    const size_t ple_emb = static_cast<size_t>(sp.ple_dim);
    const size_t ple_kv_n = sp.ple_kv_n > 0 ? static_cast<size_t>(sp.ple_kv_n) : (W + H);
    b.core_act_vram += detail::min_bytes(Ru * ple_emb * 2, 64);   // ple_sc.emb
    b.core_act_vram += detail::min_bytes(Ru * ple_kv_n * 4, 64);  // ple_sc.kv
    b.core_act_vram += detail::min_bytes(Ru * W * 2, 64);         // ple_sc.gated
    b.other_host_total += Ru * ple_emb * 2;  // ple_pinned_
  }

  // ---- 4. MoE decode scratch & route records (model.cpp + moe.cpp) ----
  {
    const size_t router_n = static_cast<size_t>((sp.moe_experts + 1 + 15) / 16 * 16);
    const size_t route_one = sp.moe_route_bytes > 0 ? sp.moe_route_bytes : detail::moe_route_bytes_est();
    const size_t sparse_rows = static_cast<size_t>(std::min(sp.step_rows_cap, kernels::kStepRows32));
    const size_t sparse = (sparse_rows * static_cast<size_t>(sp.moe_topk) + 1) * sparse_rows;
    const size_t ranked = sp.step_rows_cap > kernels::kStepRows32 ? static_cast<size_t>(sp.step_rows_cap) * static_cast<size_t>(sp.moe_topk + 1) : 0;
    const size_t entries = std::max(sparse, ranked);
    const size_t h_w = static_cast<size_t>(std::max(sp.moe_inter, sp.moe_shared_inter));
    b.moe_vram += detail::min_bytes(Ru * router_n * 4, 64);                             // msc.logits
    b.moe_vram += detail::min_bytes(route_one * static_cast<size_t>(sp.layers), 64);    // msc.route[L]
    b.moe_vram += detail::min_bytes(entries * h_w * 2, 64);                             // msc.h
    b.moe_vram += detail::min_bytes(entries * H * 4, 64);                               // msc.partial
    b.moe_vram += detail::min_bytes(Ru * H * 2, 64);                                    // msc.xr
    if (C == 4) b.moe_vram += detail::min_bytes(Ru * H * 4, 4096);                      // msc.acc (dec_owner_init)
    if (sp.moe_a8) {
      const size_t inter_loc = static_cast<size_t>(sp.moe_tp ? sp.moe_inter / C : sp.moe_inter);
      const size_t slots = static_cast<size_t>(sp.step_rows_cap) * static_cast<size_t>(sp.moe_topk);
      b.moe_vram += detail::min_bytes(Ru * H, 64);                                                    // msc.xq
      b.moe_vram += detail::min_bytes(Ru * (H / 128) * 4, 64);                                        // msc.xs
      b.moe_vram += detail::min_bytes(entries * h_w, 64);                                             // msc.hq
      b.moe_vram += detail::min_bytes(slots * static_cast<size_t>(sp.step_rows_cap) * std::max<size_t>(1, inter_loc / 64) * 4, 64);  // msc.hs
    }
  }

  // ---- 5. QSA decode scratch (+ token-split pair merge & tree tkc) ----
  {
    const size_t hq = static_cast<size_t>(sp.qsa_q_heads / C);
    const size_t hkv = static_cast<size_t>(sp.qsa_kv_heads >= C ? sp.qsa_kv_heads / C : 1);
    const size_t grp = static_cast<size_t>(sp.qsa_q_heads / sp.qsa_kv_heads);
    const size_t lgrp = hq / hkv;
    const bool kv_tok = sp.kv_split_tokens && sp.qsa_kv_heads < C;
    const size_t attn_grp = kv_tok ? grp : lgrp;
    const size_t attn_hq = hkv * attn_grp;
    const size_t qkv_n = hq * 512 + (attn_hq - hq) * 256 + 2 * hkv * 256;
    const size_t idx_n = 5 * 128;
    const size_t blocks = (static_cast<size_t>(cap) / 4 + 63) / 64 * 64;
    const size_t part_floats = Ru * hkv * 33 * attn_grp * 272;
    b.qsa_vram += detail::min_bytes(Ru * qkv_n * 4, 64);          // sc.y
    b.qsa_vram += detail::min_bytes(Ru * idx_n * 4, 64);          // sc.yi
    b.qsa_vram += detail::min_bytes(Ru * attn_hq * 256 * 2, 64);  // sc.q
    b.qsa_vram += detail::min_bytes(Ru * 4 * 128 * 2, 64);        // sc.iq
    b.qsa_vram += detail::min_bytes(Ru * 4, 64);                  // sc.nblk
    b.qsa_vram += detail::min_bytes(Ru * blocks * 4, 64);         // sc.score
    b.qsa_vram += detail::min_bytes(Ru * 16 * 512 * 4, 64);       // sc.cand_key
    b.qsa_vram += detail::min_bytes(Ru * 16 * 512 * 4, 64);       // sc.cand_id
    b.qsa_vram += detail::min_bytes(Ru * 16 * 4, 64);             // sc.cand_n
    b.qsa_vram += detail::min_bytes(Ru * 512 * 4, 64);            // sc.sel
    b.qsa_vram += detail::min_bytes(Ru * 4, 64);                  // sc.sel_n
    b.qsa_vram += detail::min_bytes(part_floats * 4, 64);         // sc.part
    b.qsa_vram += detail::min_bytes(Ru * hq * 256 * 2, 64);       // sc.attn
    b.qsa_vram += detail::min_bytes(Ru * H * 4, 64);              // sc.partial
    if (sp.dflash_tree) {
      b.qsa_vram += static_cast<size_t>(sp.qsa_layers) * detail::min_bytes(Ru * 128 * 2, 64);  // cc.tkc
    }
    if (kv_tok) {
      const size_t regions = static_cast<size_t>(sp.qsa_layers + 1);
      const size_t pair_words = 2ull * Ru * hq * 288;
      b.qsa_vram += detail::min_bytes(Ru * hq * 288 * 4, 64);  // sc.pend
      const size_t pair_mb = pair_words * regions * 4;
      if (!sp.host_staged || sp.pair_direct) b.qsa_vram += pair_mb;
      else b.wire_host_total += pair_mb * static_cast<size_t>(C);
    }
  }

  // ---- 6. GDN tree scratch ----
  if (sp.dflash_tree) {
    const size_t gdn_S = static_cast<size_t>(sp.gdn_nv / C) * static_cast<size_t>(sp.gdn_dv) * static_cast<size_t>(sp.gdn_dk);
    b.gdn_tree_vram += detail::min_bytes(Ru * gdn_S * 4, 64);
  }

  // ---- 7. Decode wires & owner mailboxes / staging (model.cpp + dec_owner_init) ----
  if (C > 1) {
    constexpr size_t kPairRows = kernels::kMaxRows;
    constexpr size_t kOwnerRowsMax = (kPairRows + 3) / 4;
    const size_t hops = (C == 4) ? 2 : 1;
    // pw.inbox & mw.inbox
    add_mailbox(2ull * kPairRows * H * hops * 4);
    add_mailbox(2ull * kPairRows * H * hops * 4);
    if (C == 4) {
      if (sp.pair_direct) {
        b.wire_vram += 2ull * kPairRows * H * 4;  // dq.hop1_inbox
        b.wire_vram += 2ull * kPairRows * H * 4;  // mq.hop1_inbox
      }
      // Owner sum mailboxes: attn_sum + moe_sum
      const size_t osum_b = 2ull * 4 * kOwnerRowsMax * H * 4;
      const size_t osum_pair_b = 2ull * kOwnerRowsMax * H * 4;
      add_mailbox(2 * osum_b);
      if (sp.pair_direct) b.wire_vram += 2 * osum_pair_b;
      // Owner share mailboxes: xa(H), xm(H), out(H), feat(H), res(W), sel(1024)
      const size_t sel_n = 2 * 512;
      auto oshare_b = [](size_t n) { return 2ull * kPairRows * (n / 2) * 4; };
      auto oshare_pair_b = [](size_t n) { return 2ull * kOwnerRowsMax * (n / 2) * 4; };
      add_mailbox(4 * oshare_b(H) + oshare_b(W) + oshare_b(sel_n));
      if (sp.pair_direct) b.wire_vram += 4 * oshare_pair_b(H) + oshare_pair_b(W) + oshare_pair_b(sel_n);
      // Owner copy flags (counts are always device 4096 B per use; lines are 4096 B mailbox per use)
      const int share_uses = sp.host_staged ? 6 : 5;
      const int total_uses = share_uses + 2;  // + attn_sum + moe_sum
      b.wire_vram += static_cast<size_t>(total_uses) * 4096;  // fl.count
      if (sp.host_staged) b.wire_host_total += static_cast<size_t>(total_uses) * 4096;  // shared lines
      else b.wire_vram += static_cast<size_t>(total_uses) * 4096;
      // Owner share host_stage (shared across all 4 cards when host_staged)
      if (sp.host_staged) {
        const size_t share_cols = 4 * H + W + sel_n;
        b.wire_host_total += 2ull * kPairRows * share_cols * 2;
      }
      // Owner sum copy recv (attn_copy + moe_copy)
      const size_t recv_b = 2ull * 4 * kOwnerRowsMax * H * 4;
      add_mailbox(2 * recv_b);  // alloc_stage: host-pinned when host_staged, else device VRAM
      if (sp.pair_direct) b.wire_vram += 2 * (2ull * kOwnerRowsMax * H * 4);
    }
  }

  // ---- 8. DFlash decode step buffers + wires (dflash.cpp) ----
  if (sp.has_dflash) {
    const size_t Rd = static_cast<size_t>(sp.step_rows_cap);
    const size_t fcols = static_cast<size_t>(sp.dflash_target_layers) * H / static_cast<size_t>(C);
    const size_t hq = static_cast<size_t>(sp.dflash_q_heads / C);
    const size_t hkv = static_cast<size_t>(sp.dflash_kv_heads / C);
    const size_t ipc = static_cast<size_t>(sp.dflash_inter / C);
    const size_t D = 128;
    const size_t kvn = 2 * hkv * D;
    const size_t proj_n = static_cast<size_t>(2 * sp.dflash_conv_taps * (sp.hidden / sp.dflash_conv_group));
    const size_t df_vpc = sp.dflash_vocab > 0 ? static_cast<size_t>((sp.dflash_vocab + 128) / C) : vpc;
    auto df_dev = [&](size_t bytes) { b.dflash_vram += detail::min_bytes(bytes, 4096); };
    df_dev(Rd * fcols * 2);                          // feat_step
    df_dev(Rd * fcols * 2);                          // feat_save
    for (int i = 0; i < 8; ++i) df_dev(Rd * H * 2);  // t, tn, res, xn, xc, mix, mlp, hout
    df_dev(Rd * H * 4);                              // part
    df_dev(Rd * std::max<size_t>(proj_n, 16) * 4);   // dyn
    df_dev(Rd * hq * D * 4);                         // yq
    df_dev(Rd * kvn * 4);                            // ykv_b
    df_dev(Rd * kvn * 4);                            // ykv_c
    df_dev(Rd * hq * D * 2);                         // qb
    df_dev(Rd * hkv * D * 2);                        // kb
    df_dev(Rd * hkv * D * 2);                        // vb
    df_dev(detail::df_attn_part_floats_est(sp.step_rows_cap, 1, static_cast<int>(hq), sp.dflash_window) * 4);  // apart
    df_dev(Rd * hq * D * 2);                         // attn
    df_dev(Rd * 2 * ipc * 4);                        // gu
    df_dev(Rd * ipc * 2);                            // h
    df_dev(Rd * df_vpc * 4);                         // logits
    df_dev(Rd * std::max<size_t>(sp.dflash_sel_rank, 16) * 4);  // hp
    const size_t tk_chunks = (df_vpc + 4095) / 4096;
    df_dev((static_cast<size_t>(kernels::kMaxRows) * tk_chunks * 16 + 3 * static_cast<size_t>(kernels::kMaxRows) * 16) * 8);  // topk_scratch
    df_dev(Rd * 16 * 8);                                                               // keys
    df_dev(static_cast<size_t>(kernels::kMaxSegs) * static_cast<size_t>(kernels::kMaxRows) * 4);  // drafts
    if (C > 1) {
      constexpr size_t kPairRows = kernels::kMaxRows;
      constexpr size_t kOwnerRowsMax = (kPairRows + 3) / 4;
      const size_t hops = (C == 4) ? 2 : 1;
      const size_t tw_b = 2ull * kPairRows * 16 * 2 * hops * 4;
      auto add_df_mb = [&](size_t bytes) {
        if (sp.host_staged) b.wire_host_total += bytes * static_cast<size_t>(C);
        else b.dflash_vram += bytes;
      };
      add_df_mb(2ull * kPairRows * H * hops * 4);  // wire.inbox
      add_df_mb(tw_b);                              // tw.inbox
      if (C == 4) {
        if (sp.pair_direct) {
          b.dflash_vram += 2ull * kPairRows * H * 4;         // dq.hop1_inbox
          b.dflash_vram += 2ull * kPairRows * 16 * 2 * 4;    // tw.hop1_inbox
        }
        add_df_mb(2ull * 4 * kOwnerRowsMax * H * 4);         // sum_mail
        add_df_mb(2ull * kPairRows * (H / 2) * 4);           // share_mail
        add_df_mb(2ull * 4 * kOwnerRowsMax * H * 4);         // recv
        if (sp.pair_direct) {
          b.dflash_vram += 2ull * kOwnerRowsMax * H * 4;        // sum_mail.pair_inbox
          b.dflash_vram += 2ull * kOwnerRowsMax * (H / 2) * 4;  // share_mail.pair_inbox
          b.dflash_vram += 2ull * kOwnerRowsMax * H * 4;        // pair_recv
        }
        b.dflash_vram += 2 * 4096;  // own_wire + own_share count
        if (sp.host_staged) {
          b.wire_host_total += 2 * 4096;                  // sum_lines + share_lines
          b.wire_host_total += 2ull * kPairRows * H * 2;  // share_stage
        } else {
          b.dflash_vram += 2 * 4096;
        }
      }
    }
  }

  // ---- 9. MTP drafter decode step buffers (drafter.cpp) ----
  if (sp.has_mtp) {
    const size_t route_one = sp.moe_route_bytes > 0 ? sp.moe_route_bytes : detail::moe_route_bytes_est();
    b.mtp_vram += 2 * detail::min_bytes(Ru * W * 2, 64);        // st.res[0..1]
    b.mtp_vram += 2 * detail::min_bytes(Ru * lora_ld * 4, 64);  // st.lora[0..1]
    b.mtp_vram += detail::min_bytes(Ru * H * 2, 64);            // e
    b.mtp_vram += detail::min_bytes(Ru * H * 2, 64);            // en
    b.mtp_vram += detail::min_bytes(Ru * W * 2, 64);            // hn
    b.mtp_vram += detail::min_bytes(Ru * H * 4, 64);            // fe_y
    b.mtp_vram += detail::min_bytes(Ru * W * 4, 64);            // fh_y
    b.mtp_vram += detail::min_bytes(Ru * H * 2, 64);            // out
    b.mtp_vram += detail::min_bytes(Ru * 4, 64);                // ids
    b.mtp_vram += detail::min_bytes(Ru * W * 2, 64);            // gh
    b.mtp_vram += detail::min_bytes(Ru * 4, 64);                // gid
    b.mtp_vram += detail::min_bytes(3 * static_cast<size_t>(kernels::kMaxRows) * 4, 64);  // tok
    b.mtp_vram += detail::min_bytes(Ru * vpc * 4, 64);          // logits
    b.mtp_vram += detail::min_bytes(route_one, 64);             // route
    b.other_host_total += detail::min_bytes(Ru * 4, 4096);      // ids_host
  }

  b.total_vram = b.head_vram + b.head_cands_vram + b.core_act_vram + b.moe_vram + b.qsa_vram + b.gdn_tree_vram + b.wire_vram + b.dflash_vram + b.mtp_vram;
  b.total_host = b.wire_host_total + b.other_host_total;
  return b;
}

// Compute the exact per-card decode-step VRAM delta between `spec` and the 64-row baseline on the same configuration.
inline int64_t step_vram_delta_vs64(const StepVramSpec &spec) {
  StepVramSpec base = spec;
  base.step_rows_cap = kernels::kStepRows64;
  return static_cast<int64_t>(compute_step_vram(spec).total_vram) - static_cast<int64_t>(compute_step_vram(base).total_vram);
}

inline std::string format_step_vram_line(const StepVramBreakdown &cur, const StepVramBreakdown &base64, bool host_staged, bool pair_direct) {
  constexpr double kMiB = 1048576.0;
  const int64_t dvram = static_cast<int64_t>(cur.total_vram) - static_cast<int64_t>(base64.total_vram);
  const int64_t dhost = static_cast<int64_t>(cur.total_host) - static_cast<int64_t>(base64.total_host);
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "step VRAM per card: %.2f MiB (%+.2f MiB vs 64 rows; head %.2f, qsa %.2f, moe %.2f, act %.2f, tree %.2f, wire %.2f, dflash %.2f, mtp %.2f); host staging: %.2f MiB total (%+.2f MiB vs 64 rows, mode %s)",
                cur.total_vram / kMiB, dvram / kMiB, (cur.head_vram + cur.head_cands_vram) / kMiB, cur.qsa_vram / kMiB, cur.moe_vram / kMiB,
                cur.core_act_vram / kMiB, cur.gdn_tree_vram / kMiB, cur.wire_vram / kMiB, cur.dflash_vram / kMiB, cur.mtp_vram / kMiB,
                cur.total_host / kMiB, dhost / kMiB, host_staged ? (pair_direct ? "topo(rc)" : "host") : "peer");
  return std::string(buf);
}

}  // namespace xenithium::arch::qwen38
