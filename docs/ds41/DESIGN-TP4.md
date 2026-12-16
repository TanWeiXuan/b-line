# DESIGN: TP4 dense trunk for DeepSeek-V4.1-Flash-1214 (all cards on every layer)

Status: implemented on branch `c693-tp4-dense`, default OFF (`XEN_DS41_TP4=1` turns it on). Host tests pass; the first
card test is the c693 octo window on cards 4-7 (PCI 0000:83,87,8b,8f, one root complex). This document replaces the earlier
c686 draft, which was design-only and had two wrong choices: it proposed replicating `wo_b` and owner-row sharing for the
hc mixer, router and indexer. The implemented layout row-slices **every** dense Linear, including `wo_b`, and needs no
per-layer stream exchange.

Credit: Xenithium is Niluthon's engine (Apache-2.0); this is our port.

## 1. Numerics rule (why output-row slices are bit-identical)

- Every dense Linear (`gemv_bf16` / `gemv_fp8`, default) computes one output row as one dot over the **whole k** in a
  fixed lane order (16 lanes, xor butterfly 8,4,2,1; `gemv_twin.hpp`, `kernels/ds41/gemv.cpp`), and the fp8 form has the
  same addends in the same order as bf16. A card that owns output rows `[r*n/4, (r+1)*n/4)` and reads all k columns
  computes exactly the one-card values of those rows. A k split would change the summation order and is never used.
- `wo_a` is block-diagonal (8 groups x 1024). A card takes whole groups (`o_groups/4 = 2`), so group outputs are exact;
  the full 8192-wide `wo_a` output is gathered, fp8-rounded, and `wo_b` is row-sliced over its 5120 output rows over the
  whole k=8192, then its 1280-row slice is gathered.
- Attention heads are independent; each card owns 16 of 64 heads (head h on rank h/16), keeps its local q for the core,
  and reads the whole gathered 512-wide KV (one KV head, cannot be split). Head outputs are gathered for `wo_a`.
- The hc mixer has 24 independent mix rows; each card computes 6 of them with the same split-order fp32 reduction as the
  one-card kernel. The 24 finished mixes are gathered (96 B/row) and the Sinkhorn/scale finish runs on every card with
  the same full mixes and the same local `ss` (the RMS sum is identical on every card, so it is not exchanged). This is
  bit-identical to `hc_mix`, with no 40 KB residual-stream message: the 4-stream state is replicated on every card and
  each card writes the same values after `hc_post`.
- `wo_a` groups, indexer q heads, router rows, shared-expert columns/rows, expert columns/rows and vocab rows are all
  byte copies across cards; no partial sums are added across cards anywhere in TP4.

## 2. Per-card slices (ranks = 4)

| op | full shape (out x in) | per-card slice | exchange |
|---|---|---|---|
| embedding table | 129280 x 5120 bf16 | 32320 vocab rows | each card stages the tokens it owns; gather [R][5120] bf16 to every card; local `embed_expand_rows` fans out 4 streams |
| `attn.wq_a` | 1280 x 5120 | 320 output rows | gather full 1280 bf16 q_lora row; local q_norm/fq |
| `attn.wq_b` | 32768 x 1280 (64 heads x 512) | 8192 rows = 16 heads | none: q stays local for the core |
| q rope / attention core | 64 heads | 16 heads/card | none (KV is full on every card) |
| `attn.wkv` | 512 x 5120 | 128 rows | gather full 512 bf16 KV row |
| compressor `wkv`/`wgate` (layers 2,8,14,20) | 512 x 5120 | 128 rows each | gather full 512 f32 rows |
| indexer `wq_b` (8 index layers) | 4096 x 1280 (32 heads x 128) | 1024 rows = 8 heads | gather full 32-head indexer q (8 KB/row) to owner rank 0 |
| indexer weights_proj/score/select | 32 x 5120, 128 topk | replicated small weights; owner rank 0 scores/selects | broadcast selected ids [R][512] i32 + nvalid [R] i32 to all cards |
| `attn.wo_a` | 8192 x 4096 grouped (8 groups x 1024) | 2 groups = 2048 rows | gather full 8192 bf16, fp8 round on every card |
| `attn.wo_b` | 5120 x 8192 | 1280 output rows over full k=8192 | gather full 5120 f32 y row |
| hc attn/ffn mixers | 24 x 20480 f32 | 6 mix rows each | gather 24 finished mixes (96 B/row) into the router_score buffer; `ss` local identical; finish on every card |
| router gate | 384 x 5120 | 96 rows | gather full 384 scores; full select on every card with full bias -> identical ids/weights |
| shared expert up | 2304 x 5120 (fp8) | 576 columns (`c0=0, nc=576`) | gather full 2304 f32 act, fq on every card |
| shared expert down | 5120 x 2304 | 1280 output rows (`c0=0, nc=2304`) | added locally into the card's routed-down slice, then one gather of full 5120 f32 y |
| routed experts (all 40 layers, EP4-style slices) | 384 experts x (2304 gate/up, 5120 down) | 576 gate/up columns and 1280 down rows per expert | local gate/up slice -> gather full 2304 act per (row, pick), fq -> local down 1280 adds per ranked expert -> shared down adds -> gather full 5120 y |
| head | 129280 x 5120 bf16 | 32320 vocab rows | each card returns its 32320 logits; the server concatenates the 4 slices into the full vocab vector |
| vectors | norms, hc bases/scales, gate bias, idx weights_proj, idx_wk, engram wkv | replicated on every card | none |

`tp4::Geom` in `src/arch/ds41/tp4_dense.hpp` checks all divisibility and 32-row fp8 scale-block alignment rules; the
fp8 scale slice is rebased (`Fp8RowSlice`, `fp8_row_slice`) when weights are uploaded.

## 3. Weight loading (`device_weights.hpp/.cpp`)

`upload_layer_tp4(L, rank, ranks)` and `upload_top_tp4(embed, head, rank, ranks)` slice every linear output-row matrix
(fp8 and bf16), the hc fn rows (6/card), hc sink (16 floats/card), vocab (32320 rows/card), and keep the small replicated
vectors (norms, hc bases, gate bias, indexer `weights_proj`/`idx_wk`, engram `wkv`) whole. The IQ server's layer loads
pass `(rank = s.index, ranks = stages)` for all layers; routed-expert IQ slices are loaded by the same EP4/IQ slice
machinery (576 gate/up columns, 1280 down rows per card), and `s.iq.act` is full-width while `s.iq.part` is local
`hidden/stages`.

## 4. Exchanges and transport

- `src/arch/ds41/tp4_dense.hpp` owns the pure-host geometry, `host_gather_rows` / `host_gather_rows_to` / 
  `host_gather_embed_rows`, `ExchangeLayout`, the `XEN_P2P_MODE` parser, `all_same_root_complex` and `check_peer_allowed`.
- `src/arch/ds41/tp4_sycl.hpp` owns `Card`, the pinned-host `Exchange` block (slice area + full area, 256-byte aligned,
  `ExchangeLayout::check` rejects oversized messages), collective `gather_rows` / `broadcast` / `gather_embed_rows` /
  `barrier`, and an abort flag: if one stage throws, it sets the abort flag and wakes the other stages' barrier so they
  throw instead of hanging; the server clears the flag after joining. In-order per-card queues make the next d2h wait
  until the previous h2d has finished reading the block.
- Transport is host-staged by default. `XEN_P2P_MODE` unset / `host` / `topo` selects host (`topo` is accepted as host); `peer` is accepted only when all
  cards share one PCIe root complex (the server builds a `Fabric` over the cards and opens every `Device` on `Fabric::card_context(r)`); on any other
  card set it is refused before a card is opened. The server prints the chosen transport (`tp4: ...`).
- PEER PROTOCOL (c721, `Exchange::enable_peer`, `src/arch/ds41/peer_flags.hpp`; measured bit-identical to the host exchange and to PP4): every card owns one
  peer mailbox from `Fabric::alloc_mailbox` (DevicePeer, resident on every rank and IPC-exported, 128-byte aligned, asserted): 16 flag slots of 128 bytes, then two
  parities x `ranks` regions of `region_bytes_` (the largest message for `XEN_DS41_TP4_PEER_MAXR` rows, default 4). A collective, on every rank in the same order:
  (1) `want = ++seq`, `par = want & 1`; (2) the rank copies its slice with `q.memcpy` into region `[par][rank]` of every receiver (the dst mask) of the peer mailboxes;
  (3) kernel `pub4` raises flag slot `rank` of EVERY rank's mailbox to `want` (uncached 64-byte stores + system fence; the flags are in their own kernel: a fence inside the
  data kernel did not order the data before the flag); (4) kernel `wait4` spins on the rank's OWN four flags (uncached loads, bounded: `spin_limit_` = 3 s of reads; on
  timeout it sets the card's status word and later waits of that card return at once); (5) receivers assemble `[row][full]` from the regions with an uncached gather kernel
  (the mailbox data are written by other cards and a plain load can return a stale cached line). Every rank waits for all four flags in every collective whatever the
  mask, which bounds how far a sender can run ahead, so two alternating buffers are enough (host model: `tests/ds41_tp4_peer_model_test.cpp`). Calls with more than
  `peer_rows_` rows (prefill chunks) and tiny/odd sizes stay on the host exchange. `check_peer()` (after every step) turns a timeout into a failed request and
  `begin_request()` clears flags / sequence / status after one. Do not enqueue host-side data from a local std::vector into an async copy (the visible-width upload bug).
- Per-layer row bytes (approx): hc mixes 96 B, wq_a 2.5 KB, wkv 1 KB, compressor 2 KB x2, indexer q 8 KB to rank 0 plus
  2 KB ids, wo_a 16 KB, wo_b 20 KB, router scores 1.5 KB, per-pick routed act 8*2304*4 = 72 KB, shared act 9 KB,
  routed+shared y 20 KB. All are gathers/broadcasts/copies, never partial sums.

## 5. Candidate-block flow and control

`XEN_DS41_CAND=1` is required with TP4. Layer 20 is the candidate source; layers 24, 28, 32 and 36 are owner-only uses
on rank 0. The owner's `cand_carry_` is metadata that persists across layers inside one `run_stage_tp4` call (so layer
20's blocks reach layers 24..36) and is cleared at the start of every call; the persistent indexer scratch `cblk`
survives across layers in a call. Non-owner cards skip the owner-only indexer stages and receive the selected ids plus
`nvalid` by broadcast. The Engram history invariant is enforced (`eg_ids_->size() == pos0 + n`), and the server pushes
each token chunk into the history.

## 6. Server integration

`tools/ds41_serve/iq/ds41_1214_iq_server.cpp` turns TP4 on only with `XEN_DS41_TP4=1` (default off). It requires
`XEN_DS41_CAND=1`, `XEN_DS41_ENGRAM=1`, exactly 4 stages, refuses `XEN_DS41_EP4=1`, checks transport/topology and prints
the `tp4:` attach line. All 40 layers are loaded on every stage with `upload_layer_tp4` / `upload_top_tp4`; each stage
gets `Geom`, `ExchangeLayout`, a pinned host block and an `Exchange`. `Forward::set_tp4` / `set_tp4_moe` wire the local
routed-expert callbacks (`iq_gate_up` local 576 columns, `iq_down` local 1280 rows). Requests run `layer_tp4` on every
card with one thread per stage; the server joins the stages, concatenates the four 32320-wide head slices into the full
vocab logits, and samples on the owner. `run_single_tp4` implements chunked prefill (`cur_prefill=false` on TP4; IQ
per-row prefill) plus decode; `run_batch_tp4` serializes requests through it. Profile/tap/engram pointers are set per
stage; exception in a stage aborts the collective as described above.

## 7. Verification

- Host test `tests/ds41_tp4_test.cpp` (wired as `xenithium_test(ds41-tp4 ...)`, `-ffp-contract=off -fno-fast-math`, 30
  checks, PASS): geometry/slice rules, fp8 slice/scale rebasing, transport/topology rules, bit-identical row-sliced bf16
  and fp8 GEMV vs whole matrix, wo_a group slicing, router score/select, shared-expert slices, embedding row gather,
  hc-mix partial/finish bit identity.
- Full PC host gate on the worktree: `RESULT: 83 passed, 0 failed, 0 not built, of 83 host gates` (see job folder
  `gate_tp4.log`), including `ds41-tp4` and `ds41-launch-sizes` (the four new TP4 kernels have size functions in
  `src/arch/ds41/launch_sizes.hpp`).
- Octo build of `xenithium-ds41-1214-iq`: `ninja rc=0`, binary sha256[0:12] `9a5b5b06883c`, 11,591,896 bytes (job folder
  `octo_build3.log`).
- Card test: `20261215T064924Z`, cards L0 4-7 only (PCI 83/87/8b/8f). See `CARD-RESULT.md`, `PROGRESS.md` and
  `RESULT.md` for identity vs PP4, 1-user decode tok/s and profile. Unverified after the single-user identity/speed
  window: multi-user/batch TP4, long-context needles, MTP, peer transport, and XMX prefill inside TP4 (TP4 forces the
  per-row IQ prefill path).

## 8. Review by c702 (15 Dec) - identity verified on the card, speed open

- Identity: c702 window on octo L0 0-3 (host transport, two root complexes), same binary, PP4 (A) vs `XEN_DS41_TP4=1` (B), 3 public text
  prompts, 16 greedy ids + first-token top-5: all 3 prompts give identical ids and **bitwise identical top-5 logits** (max abs diff 0.0,
  KL 0). The c693 card diff (ids equal, top-5 logits different) was the hc mixer: the first TP4 hc row kernel used `reduce_over_group`
  (the compiler chose 32-lane sub-groups for its 7 accumulators), a different fp32 add tree than the one-card kernel (16-lane xor
  butterfly then a halving tree over 16 sub-group sums). `hc_mix_partial_rows` now uses the explicit tree (`reqd_sub_group_size(16)`),
  which is the tree of the fused production path (`hc_partial_t`, `XEN_DS41_HC_FAST` default on) and of the as-coded kernel. The
  host test cannot see this (host emulation has one fixed order): it needs a card run, so any change to the hc kernels needs the identity window again.
- Divisions: `hc_finish_mixes` runs the as-coded `hc_split` (IEEE division) while PP4 production uses the fused finish (Markstein
  division, proven equal on the card in c510); the A/B identity above covers the pair.
- Design corrections: none to the slicing rules (checked against `qwen38`: Qwen also splits whole rows/heads and uses the Fabric
  peer all-reduce; DeepSeek TP4 needs no reduction at all because every Linear is row-sliced over the whole k). One wrong claim:
  "Peer transport ... only when one root complex" is right, but the exchange itself is host-staged only in this build; the Fabric
  (one L0 context over the cards, mailboxes, peer copy) is not wired to the ds41 stages, so there is no peer path yet.
- Cost of the current exchange: 13 collective gathers per layer (hc mixes x2, wq_a, wkv, wo_a, wo_b, router, shared act x2, shared y,
  routed y, plus compressor/indexer ones on those layers), each = d2h wait + 2 host barriers + h2d. On octo c693 measured 295 ms/token
  busy for TP4 vs 125 ms for PP4 (1 user decode), so the host-staged TP4 is slower than PP4 for decode even though prefill is ~5x faster
  per row (2.5 s vs 13 s for ~150 tokens). The peer exchange and fewer, fused exchanges are the work still needed to make TP4 pay.
