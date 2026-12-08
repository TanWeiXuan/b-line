# CHANGES (B-Line)

This branch (`q38-release`) is an unofficial, modified copy of [Xenithium](https://github.com/Niluthon/Xenithium) by
Niluthon (Apache-2.0), rebased onto upstream commit `ab8e45b8573b8d1155edec48ec83b89f03974639` (3 December 2026). It
adds B-Line's Qwen3.8-Flash-Next serving features, host-staged inter-card transport, safety guards, opt-in TP4 decode
and prefill optimizations, one-command installer with PCIe root-complex checks, and documentation.
`git diff ab8e45b8573b8d1155edec48ec83b89f03974639` shows every change; each modified upstream file retains upstream
notices and notes our changes (Apache-2.0, section 4(b)). Nothing here has been contributed upstream or is endorsed by
Niluthon.

Every new engine optimization flag is off or unchanged by default unless explicitly stated below. What applies by
default in the engine: uncompressed peer-accessible VRAM mailboxes (`XEN_UNCOMPRESSED=peer`, fixing kernel >= 7.2.7 /
7.3.7 driver compression faults while keeping weights compressed), reasoning-field handling (`"off"` and JSON `false`
mean thinking off), and bug fixes in the server, batch engine, and Tier-2 KV spill store.

---

## `q38-release`: B-Line Qwen3.8-Flash-Next public release prep (docs, installer, PCIe safety checks)

- **Documentation:**
  - `README.md`: added B-Line header, Apache-2.0 §4(b) unofficial-copy notice, and Qwen3.8-Flash-Next section
    (crediting Niluthon's Xenithium, Qwen, Intel AutoRound, and Inco AI's DFlash 2 drafter (Apache-2.0) without
    re-hosting, Qwen community licence for the Intel checkpoint; community ~85 / <150 tok/s context vs B-Line ~300
    (quiet box) / 746 / 935 tok/s on 4x B70 in one PCIe root complex; 4/2/1-card and host-staged summary; quick start).
  - `docs/qwen38.md`: complete Qwen3.8-Flash-Next guide covering 4-card VRAM math (all 58.03 GiB experts in VRAM),
    2-card and 1-card modes with cold experts in host RAM, why one PCIe root complex matters vs host-staged mode across
    root complexes, expected speeds, core and opt-in settings, manual setup, card clocks, and two-phase model-download
    plan (Phase 1: public `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` + third-party DFlash 2 drafter; Phase 2: B-Line's
    own int4 later after quality checks, generic calibration only).
  - `docs/install.md`: one-command installer documentation updated for `--model qwen38`, PCIe root-complex checks,
    `--p2p`, `--unsafe-cross-rc`, `--slots`, `--no-drafter`, `--copies-of 4`, `bline-router.py`, and `bline-ctl.sh`.
  - `NOTICE`: updated Apache-2.0 §4(b) modification statement for the `ab8e45b` base and Qwen3.8 release.
- **Installer, topology checker, and serve helpers:**
  - `scripts/b70/check-pcie-topo.py`: read-only PCIe root-complex and switch topology checker matching
    `src/util/transport.cpp` sysfs `pciDDDD:BB` rules with `lspci -Dtv` fallback (exit codes: 0 same-RC, 3 cross-RC, 4
    unknown, 2 bad args; JSON output + `--pci` quad suggestion).
  - `scripts/b70/serve-qwen38.sh`: B-Line Qwen3.8 launcher supporting 4-card TP4 preset (`XEN_SLOTS=64`, `XEN_KV=int8-v4`,
    `XEN_KV_SPLIT=heads`, `XEN_MOE_CPU=off`, `XEN_P2P_MODE=peer`), 2-card TP2 (`XEN_SLOTS=16`, `XEN_KV=int8-v4`,
    `XEN_MOE_CPU=auto`), and 1-card TP1 (`XEN_SLOTS=4`, `XEN_KV=int8-v4`, `XEN_MOE_CPU=auto`), plus B-Line defaults
    (`XEN_UNCOMPRESSED=peer`, `XEN_MARKUP_GUARD=1`, `XEN_REPETITION_DETECTION`, `XEN_PC_MARK_LAST=1`,
    `XEN_PC_SLOT_RESERVE=1`, async batched Tier-2 KV spill when `--kv-spill-dir` is passed).
  - `scripts/install.sh` (`--model qwen38`): one-command install for 1–8 Arc Pro B70 / B65 cards with 4-card default
    preset, automatic PCIe root-complex safety checks via `check-pcie-topo.py` (auto-switching to `XEN_P2P_MODE=host`
    across root complexes or unknown topology; refusing `--p2p peer` across root complexes unless `--unsafe-cross-rc`;
    auto-enabling `XEN_PLE_RESIDENT=1` in host-staged mode when >= 96 GiB RAM/copy is free), content-based `--model-dir`
    detection (distinguishing Qwen3.8 2560-hidden vs Qwen4 2048-hidden drafters), atomic `.part` download + sha256
    verification, and `--uninstall` / `--purge-models`.
  - `scripts/bline-ctl.sh` & `scripts/bline-router.py`: added `qwen38` copy dispatch, `p2p_mode`/`slots`/`ple_resident`
    layout fields, `--max-inflight $SLOTS` forwarding, and zombie-safe `pid_live` handling in `stop_pid`.
  - `scripts/b70/{get-neo-26.44.sh,build-ze-loader.sh,env-neo.sh,build.sh,bench.sh,injection-check.py}`,
    `scripts/container-check.sh`, `scripts/oneapi-env.sh`, and `scripts/start-server.sh` (`XEN_UNCOMPRESSED`
    validation, `XEN_OTHER_SERVER_OK`, container-check guard).
- **Tests (host, no GPU / no network / no sudo):**
  - `tests/install/test-install.sh` (306 checks; a few timing checks can fail on a heavily loaded host, a different few each run, and pass on rerun): full fake-machine installer suite covering Qwen3.8 4-card
    same-RC, cross-RC `host`/`topo`/`peer` refusal + `--unsafe-cross-rc`, `lspci -Dtv` fallback, unknown topology,
    8-card `2 x 4` + interleaved `--pci` tips, 5-card leftover warning, 2-card/1-card RAM modes, `--no-drafter`,
    `--model-dir`, end-to-end download/serve/smoke/401/rerun/uninstall/purge, and Qwen4 regression compatibility.
  - `tests/install/test-router.py` (36 checks, 0 failed).

---

## `q38-final`: hardening across runtime, batch engine, spill store, server, CLI, and tests

- **Batch engine & thinking budget:** fixed zero-sentinel, constrained `think_cut` local guard, logprobs, headroom,
  and candidate admission checks before merged-prefill group-cap accounting.
- **Server & text:** truncated multi-token final events at repetition-detection trigger; fixed `reasoning` null / auto
  / overflow, repetition-ring wrap, trailing `0xEF` escape, and markup-guard edge cases.
- **Tier-2 KV spill store:** fixed `pc_count_` underflow, `holds()` dedup and tier requirement, metrics, inode-guarded
  orphan cleanup, `finish()` on snapshot short read, transient open-error file preservation, anchored `parse_name`, and
  I/O hardening.
- **Runtime, CLI, tools, and tests:** hardened `Fabric`, UTF-8 BOM handling in `--api-key-file`, explicit-0 CLI
  overrides, `xenithium-render-tokens` I/O, defensive guards and log accuracy with zero ESIMD payload change, fixed
  test data race and coverage bugs, and tightened `scripts/esimd-payload-check.py` (<= 512 B payload invariant).

---

## `q38-wins`: opt-in TP4 decode bandwidth and kernel switches (all default-off)

- **TP4 bf16 decode wires:** added TP4 bf16 `owner_reduce`, `owner_reduce_copy`, and `MoeCombine` bf16 wire kernels
  wired via `--decode-wire bf16`, `--decode-moe-wire bf16`, and `XEN_DFLASH_WIRE_BF16=1`.
- **TP4 pair-norm & owner thresholds:** generalized opt-in `XEN_HC_PAIR_NORM=1` to TP4 `H=2560` and TP2 `H=2048/2560`;
  added `XEN_DEC_OWNER_MIN_ROWS` and `XEN_DEC_SKIP_FINAL_RES_SHARE`.
- **4-bit DFlash 2 drafter weights:** wired opt-in `--q38-drafter-int4` / `XEN_Q38_DRAFTER_INT4=1`.
- **Verification:** added `q38-wins` host tests, TP4 bf16/pair-norm GPU tests, and `scripts/gate-q38-wins.sh`.

---

## `q38-q4rows` (`q38-rows128`): opt-in 128-row decode steps (default unchanged)

- Raised decode step capacity to 128 rows across MoE, dense/W4 GEMMs, hyper-connections, GDN, DFlash, and wire paths,
  gated behind opt-in `--step-rows 128` / `XEN_STEP_ROWS=128`, with exact startup step-VRAM accounting and `BatchEngine`
  `kHetRows`.
- Capped `PickMerge` and `topk_exchange` ESIMD workgroups at 64 and kept gather/logprob payloads compact (`<= 512 B`).
- Added 128-row host tests, TP4 GPU bit-exact gates, and `scripts/gate-rows128.sh`.

---

## `q38-q4fix` & `q38-q4`: backports and prefill/serving optimizations

- **Comm & wire fixes:** replaced `OwnerBoxes` pointer array with flat host-resolved scalars and restored the tight
  `adb0d86` spin loop (`mail_take`); added `OwnerBoxes` XOR routing and `host_tuning` wire tests.
- **Prefill & serving switches (opt-in):**
  - `XEN_QWEN38_PF_FUSED_OWNER=1`: enables MoE/GDN owner routing on fused merged prefill lanes.
  - `XEN_PF_COALESCE_MS` / `XEN_PF_COALESCE_MIN`: short-prompt prefill coalescing.
  - `XEN_PF_LANES_MAX`: TP4 prefill owner-lane cap.
  - `XEN_PF_DFLASH_CTX=0..3`: defers / trims DFlash context prefill with host-split and merged-call defer support.
  - `XEN_VERIFY_FETCH=1` and `XEN_STEP_TIMERS=1`: overlapped verify fetch and per-step timing telemetry.
  - `XEN_PLE_RESIDENT=1` and non-fatal `XEN_PLE_MLOCK=1`: keeps the ~47.7 GiB PLE table resident in host RAM.
  - `reasoning.effort="off"` and JSON `false` accepted as thinking-off; env fallbacks for `XEN_DRAFTER_CUT`,
    `XEN_SAMPLE_THREADS`, `XEN_KV_SPLIT`, `XEN_PREFIX_LIVE`, and `XEN_PREFILL_GRAPHS`.

---

## `q38-rebase`: rebase onto upstream `ab8e45b` (3 December 2026)

Rebased all B-Line serving features onto upstream Xenithium commit `ab8e45b`:

- **Host-staged inter-card transport (`docs/transport.md`):** `XEN_P2P_MODE=peer|host|topo`, `XEN_SPIN_BACKOFF`,
  `XEN_P2P_TOPO_RC`, and opt-in `XEN_HOST_{SMALL_MAIL,PLE_OVERLAP,FLAG_WAIT,BATCH_COPY}` host-cost gates. Eliminates
  cross-root-complex GPU peer BAR writes by double-buffering inter-card transfers and 64 B-per-sender readiness flags
  through host-pinned RAM (`sycl::malloc_host`) while preserving Command Graph replay. Host unit test
  `test_transport_host` + GPU peer-vs-host gate sections in `tests/test_wire.cpp` and `tests/test_moe.cpp` + optional
  `tools/peer-off` shim.
- **Uncompressed peer mailboxes (`XEN_UNCOMPRESSED`):** allocates peer-accessible device USM mailboxes with
  `ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED` (`peer`, default) to avoid driver-compression faults on Linux
  kernel >= 7.2.7 / 7.3.7 while keeping compression on weights (`all` and `none` available for testing).
- **Tier-2 NVMe / RAM KV spill (`--kv-spill-dir`, `--kv-spill-gib`, `--kv-spill-min-tokens`, `--kv-spill-records`):**
  batched (`XEN_SPILL_BATCH=1`), two-thread asynchronous (`XEN_SPILL_ASYNC=1`) spill writer with slice-by-8 CRC32,
  paired snapshot+KV eviction, monotonic persistent keys, and cancellation/reopen/full-disk hardening
  (`test_kv_spill_host`, `test_kv_spill_async_host`).
- **Thinking budgets and reasoning controls:** `--thinking-budget N`, `--thinking-end-str S`,
  `--thinking-budget-table "minimal=512,...,default=8192"`, per-request `thinking_token_budget`, and
  `{"reasoning":{"effort":X}}` alias (`test_thinking_budget_host`, `test_thinking_effort_host`).
- **Security, safety, and diagnostics:**
  - `XEN_MARKUP_GUARD=1`: re-expressed on upstream `Tokenizer::encode(text, as_text)` so literal chat markup in user
    or tool messages cannot inject control tokens.
  - `XEN_REPETITION_DETECTION`: stops degenerate repeating loops cleanly.
  - `--api-key-file FILE` (Bearer authentication on `/v1/*`, `/health` and `/metrics` open; key never in argv or logs)
    and `--model-alias A,B`.
  - `xenithium-render-tokens` offline template/token parity CLI; `XEN_WARM_SWEEP=1` boot graph warmup; `XEN_PF_LOG`
    speculative step and graph eviction logging.
- **Multimodal & merged prefill (opt-in):** `XEN_QWEN38_MROPE=1` 3-axis M-RoPE for images (`test_qwen38_mrope_host`),
  `XEN_QWEN38_PF_MERGE=1`, `XEN_QWEN38_PF_FUSED=1`, `--prefill-burst-min`, and `--prefill-group-ms`
  (`test_pf_merge_host`).
