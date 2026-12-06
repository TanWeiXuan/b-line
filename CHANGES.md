# CHANGES (xenithium-nxt)

Modified copy of Niluthon/Xenithium (Apache-2.0), base commit `ac916e7f2cb1738537c28b5e98ac20fe223c6582`.
Branch `upstream-1203`: the same rounds merged onto upstream master `8cabdb1e` (last section).
One commit and one tag per round, in order: `round-c94`, `round-c107`, `round-c108x`, `round-c109x`, `round-c110x`.
Use `git diff round-c107 round-c108x` etc. for the exact change of a round. Every new feature is default-off or
default-unchanged unless stated. Test numbers are from our own CPU host builds and GPU windows on a 6x Arc Pro B70 box
(Qwen3.8 Flash-Next W4A16, TP4 on 4 cards, 64 slots). They are our measurements, not upstream claims.

Where "evidence" paths are given they are on our servers (octoserver `~/octoserver-tests/...`, omarchy `~/claude-jobs/...`);
those files are not part of this repository.

## round-c94: thinking budget + NVMe/RAM KV spill tier
- Changed: engine thinking-budget forced close (think_due / think_cut), server option plumbing, a KV spill tier
  (`src/model/kv_spill.cpp`, `src/arch/qwen38/kv_spill.cpp`, `include/xenithium/model/kv_spill.hpp`), prefix-cache hooks,
  batch engine, qwen38 serve, tools/server options. New tests: `tests/test_thinking_budget_host.cpp`, `tests/test_kv_spill_host.cpp`.
- Flags: `--thinking-budget N`, `--thinking-end-str S` (env `XEN_THINKING_BUDGET`; N < 0 exits 2), `--kv-spill-dir`,
  `--kv-spill-gib`, `--kv-spill-min-tokens`, `--kv-spill-records`.
- Default: both off (no budget, no spill dir).
- Evidence: GPU window win-20261202-052225 (octoserver `~/octoserver-tests/c96-window-1201/RESULT.md`, "Window 3"): decode C=64 1133/1135 tok/s
  (vLLM 1616/1609), needles 8/8, 16/16, 8/8; image_v02 and spill resume still empty answers (budget not yet armed over HTTP).
  Notes: omarchy `~/claude-jobs/c94-xenithium-thinking-budget-and-spill/`.
- Known limits: the forced close on a speculative batch with a vision request was untested on GPU at this point; host tests
  `launch` and `thinking-budget-host` have pre-existing failures in later rounds (4 + 2 checks, not investigated).

## round-c107: thinking budget armed over HTTP, VRAM headroom, burst admission
- Changed: `src/server/server.cpp` (`reasoning_open` set after `parse_sampling()`, it was being wiped), graph floor/room envs
  (`src/arch/qwen38/serve.cpp`, `model.cpp`), burst admission in `src/core/batch_engine.cpp`, options plumbing, `tests/test_server.cpp`
  (`test_reasoning_wiring`, burst test).
- Flags: `--prefill-burst-min N` (0 = off, env `XEN_PREFILL_BURST_MIN`), `--prefill-burst-ms MS` (default 300),
  env `XEN_GRAPH_FLOOR_GIB` (default 0.125), `XEN_GRAPH_ROOM_MIB` (default 64).
- Default-off behaviour: burst off; graph envs keep the old constants when unset.
- Evidence: host `server` test 373 checks, 0 failed; the reasoning-wiring checks fail without the fix (3 of 5). GPU window
  win-20261202-124248: image_v02 now answers (was empty; value still Alpha 95 instead of 85), free VRAM about 1.0 GiB/card vs 0.05,
  C=32 1243/1268 (c94 1073/1203), C=64 1322/1314 (c94 1133/1135), max stall C=64 4.4-4.8 s (c94 8 s). RESULT-sonnet.md (omarchy c107 job).
- Known limits: burst only partly addresses the C=32/64 admission ramp; spill resume still gave cached_tokens=0.

## round-c108x: spill-restore fixes + merged prefill
- Changed: four spill bugs (KV record card-count word `kAuxCards`; `pc_tier2_in` start = r and spill_drop on failure; `pc_free_one` writes the last
  snapshot before freeing; `pc_tier2_write` drops the record if the KV image did not commit), spill counters in the engine line and /metrics
  (`xenithium:kv_spill_saves_total`, `_restores_total`, `_skipped_tokens_total`, `kv_spill_bytes`); merged prefill planner
  `include/xenithium/arch/qwen38/pf_merge.hpp` with lane edits in `src/arch/qwen38/{model,prefill,step_model}.cpp`.
  New: `tests/test_pf_merge_host.cpp`, `test_spill_engine` and `test_prefill_merge_qwen38` in `tests/test_server.cpp`, `scripts/build_c108x_cpu.sh`
  (local CPU-build helper with our own paths; not needed elsewhere).
- Flags: env `XEN_QWEN38_PF_MERGE=1` (TP4 only; used with `--prefill-merge 16`).
- Default: merge off (`prefill_merge_max()` = 1).
- Evidence: `pf-merge-host` 38 checks; `test_spill_engine` 9 checks (4 fail without the `start = r` fix); ctest -L host 20/22 (known `launch`,
  `thinking-budget-host`). GPU window win-20261202-144423: spill resume PROVEN (cached_tokens 49216 of 49297, TTFT 4.31 s vs 12.95 s cold);
  C=64 1321/1365 (= c107 within noise); C=8/C=16 lower than c107 (771-870, 1008-1021).
- Known limits: merging engaged on long prompts but not on the ~80-token bursts; prompts 129-511 rows do not merge; orphan spill files not cleaned;
  image Alpha 95 vs 85 unchanged.

## round-c109x: --prefill-group-ms stall cap + M-RoPE for images
- Changed: group cap and burst budget in `src/core/batch_engine.cpp`; M-RoPE (`include/xenithium/arch/qwen38/mrope.hpp`, `QsaShape::rope_rows`,
  `qsa_prep_rope_row()` / `qsa_key_rope_row()`, prep kernel in `src/kernels/attention/qsa.cpp`, prefill/decode/drafter rope segments, snapshot and
  spill aux word carries the M-RoPE delta). New: `tests/test_qwen38_mrope_host.cpp`, golden data `tests/data/qwen38_mrope/` (made by `gen.py` from the
  reference Qwen implementation; tiny files).
- Flags: `--prefill-group-ms MS` (0 = off), env `XEN_QWEN38_MROPE=1` (needs `--vision 1`; refused with YaRN tiers).
- Default: both off; with M-RoPE off the kernel computes the old address (bit identity not diffed on a card).
- Evidence: `qwen38-mrope-host` 52 checks (positions equal HF get_rope_index for 97 rows x 3 axes, 6208/6208 table values bit-equal); ctest -L host 21/23.
  GPU window win-20261202-155847: image_v02 "Alpha 85, Gamma 20" with M-RoPE (545 tokens) vs "Alpha 95" without; text C=8/C=32 unchanged by M-RoPE.
  The merge/burst-600 arm was BELOW c107 (C=16 963-1026 vs 1178-1203; C=64 1248 vs 1292-1328) and stalls did not improve (C=64 4.4-5.4 s).
- Known limits: image_two_turn failed in that window (later shown to be a wrong test expectation, see c110x); drafters rope image rows 1-D;
  unaligned image chunks warn; GPU parity test for `rope_rows` not added.

## round-c110x: fused multi-lane prefill + M-RoPE resume test
- Changed: `pfm::fuse` / `pfm::fusable` in `pf_merge.hpp`; `Model::pf_group_attention`; `gdn_rows_qkvz` / `gdn_rows_out` split in
  `src/kernels/linear_attention/gdn_rows.cpp` (+ header); `qsa_rows` takes an optional member span; predictor in `batch_engine.cpp`.
  Tests: `test_fuse` in `tests/test_pf_merge_host.cpp` (600 layouts), M-RoPE resume-from-every-cut check (section 5b) in `tests/test_qwen38_mrope_host.cpp`.
- Flags: env `XEN_QWEN38_PF_FUSED=1`, `XEN_QWEN38_PF_FUSED_LANES` (1..4, default 1), `XEN_PF_FUSED_SCALE` (default 1.0, scales the
  `--prefill-group-ms` predictor). Fusion only for merged calls with all members ending below 2048 tokens; otherwise the old lanes run.
- Default: off; flag-off launches are the c109x launches.
- Evidence: ctest -L host 21/23 (same 2 pre-existing failures; `server` flaky once). GPU parity probes: fused x2/x4/x8/x16 text identical to solo
  (x16 top-5 drift 0.05-0.13 nats on one 128-row prompt; the unfused merge shows up to 0.6). Fused call 0.32-0.33 ms/row (x13 1027 rows = 336 ms) vs lone 0.56.
  Main window win-20261202-193420 (aggregate tok/s, rep1/rep2; vLLM in brackets): c110f250 C=16 1229/1324 (961/967), C=32 1348/1396 (1318/1287),
  C=64 1370/1448 (1616/1609); max stall C=64 2.5-2.8 s (c107 control 5.1 s, vLLM 1.5 s). c107 control same window: 1074/1123, 1170/1229, 1251/1302.
  Needles 8/8, 16/16, 8/8; image_v02 85/20; image_two_turn 70/90 with cached 576, repeat equal; spill resume cached 49216. 0 xe faults.
  Notes: octoserver `~/octoserver-tests/c96-window-1201/RESULT.md` ("c110x build"), omarchy `~/claude-jobs/c107-xenithium-port-our-tricks/RESULT-sonnet-r4.md`.
- Known limits: C=64 still 9-15% under vLLM (decode step ~37.8 ms is the ceiling); members still run serially per card (no lane axis in the state kernels);
  fused fallback for members at or past 2048 tokens is host-tested only. The image_two_turn harness script (expects 70/90) and the prefix floor
  `--prefix-mark-min 256` used in the window are launch-side and not in this tree.

## Not included in this repository
Build directories, binaries, model files, logs, run outputs, editor backups (`*.bak-*`), harness/window scripts, and the round-by-round
result files. Nothing was pushed upstream.
## Host-staged inter-card transport (qwen38)

Details, design rationale, and status (**NOT MEASURED** on GPUs yet): `docs/transport.md`.

- `XEN_P2P_MODE` = `peer` (default, unchanged) / `host` / `topo`, validated by `scripts/start-server.sh` and `Fabric`.
  In `host` mode, every inter-card payload, mailbox, and readiness flag stages through double-buffered host-pinned RAM
  with L1+L2 bypass loads and system fences — zero peer device reads/writes and zero uncached peer BAR mailbox writes.
  In `topo` mode, Linux sysfs PCIe topology detection (`util/transport.cpp`) enables direct P2P only for card pairs that
  share a downstream PCIe switch below their CPU root port; switchless hosts fall back to host-staged transport.
- `XEN_SPIN_BACKOFF`: bounded exponential backoff in GPU GT cycles (`mail::spin_pause`, default `0` in `peer`, `1024`
  when host-staged) across all GPU spin-wait loops.
- `qwen38` / `DFlash` / `PLE`: decode owner-copy batching lowered to 4 rows when host-staged (`wire.cpp`, `moe.cpp`,
  `DFlash::submit`); prefill double-buffered host staging (`SplitHost`, `HcSumNorm`); `DFlash::prefill_ctx` routed
  through `pair_split_rows`; `Fabric::ready_for_peer_copies` skipped and load-time GDN owner weight copies bounced
  through host RAM for non-direct pairs; QSA `XEN_KV_SPLIT=tokens` pair-aware mailboxes; `verify_batch` reads and
  publishes PLE rows before step submit when `XEN_P2P_MODE != peer` so `ple_wait_rows` avoids PCIe spin loops (with a
  load-time note recommending `XEN_PLE_RESIDENT=1`).
- Tests: host unit test `test_transport_host` (`ctest -L host`, passed) for mode/backoff parsing and fake-sysfs PCIe
  topology trees; bit-exact `peer` vs `host` GPU gate sections in `tests/test_wire.cpp` and `tests/test_moe.cpp` (TP2
  and TP4, decode and prefill, SYCL Command Graphs OFF and ON — written, not yet run on GPUs).
- Optional third-party test shim: `tools/peer-off/peer_off.c` + `README.md` (`LD_PRELOAD` forcing
  `zeDeviceCanAccessPeer()` to report `ZE_FALSE`, with documented risks).

## Thinking budgets and reasoning fields

## round-c113x (c111x + c112x + c113x): diagnostics, warm-up sweep, API key, model alias, per-effort thinking budgets
- Changed: `XEN_PF_LOG` also logs each speculative step (`src/core/batch_engine.cpp`) and each graph recording / eviction
  (`src/arch/qwen38/model.cpp`) (c111x); `XEN_WARM_SWEEP=1` adds one warm-up wave of staggered short prompts so the decode
  graphs of every row count are recorded at boot (`src/serve/backend.cpp`, c111x); `--api-key-file FILE` (the key is read from
  a file, never from argv; `/v1/*` then needs `Authorization: Bearer <key>`, 401 otherwise; `/health`, `/ping`, `/version`,
  `/metrics` stay open) and `--model-alias A,B` (extra accepted model names) (c112x); per-effort thinking budgets
  `--thinking-budget-table "minimal=512,...,default=8192"` / `XEN_THINKING_BUDGET_TABLE`, the `{"reasoning":{"effort":X}}`
  alias and a request's own `thinking_token_budget` (`include/xenithium/server/thinking_budget.hpp`,
  `include/xenithium/server/chat_request.hpp`, `SamplingParams::thinking_budget`), and the offline tool
  `xenithium-render-tokens` (a chat request -> the prompt text and token ids the server builds; template parity vs vLLM) (c113x).
  Tests: `tests/test_thinking_effort_host.cpp`, a per-request case in `tests/test_thinking_budget_host.cpp`, the straight-burst
  case in `tests/test_server.cpp`.
- Default: all off / unchanged (no key file = no auth; no alias; no table = the old single budget).
- Evidence: host build ctest -L host 22/24 (the known `launch` and `thinking-budget-host` failures). GPU round 5 on kernel 7.0
  (c111s vs vLLM, same window): C8 1009/1079 vs 586/625, C16 1249/1206 vs 930/941, C64 1518/1524 vs 1588/1595; it failed only
  the 1.0 GiB free-VRAM floor (0.8).

## branch upstream-1203: our rounds on upstream master 8cabdb1e, uncompressed mailboxes
- Base: upstream master `8cabdb1e278e73b4b810a7d1b480d49462a5cb46` (2 Dec 2026, 114 upstream commits after ac916e7f: the
  mailbox export (#38), `--kv int8-v4h` (#41), the faster drafter pass (#19), DICE tree scores (#32), the kv-lend park
  default 3600 s (#46), LoRA adapters (#17), `--conf-rows`, qwen38 owner-row prefill (PLE, GDN and MoE inputs by
  owner), the cold-expert stage, copy targets readied on the peers at load, the run report in GET /v1/models, ...).
  Commit `sync:` is upstream's tree alone, on our re-rooted base.
- Commit `fabric: allocate the mailboxes uncompressed, keep compression for the rest` (the upstream PR draft, not
  posted): on Linux 7.3 the compute runtime compresses device USM of cards with peer access, and the mailboxes the
  other cards store into through zeContextMakeMemoryResident read back wrong (our 7.3.7 crash, c132). The mailboxes
  are allocated with ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED (`l0::MemKind::DevicePeer`); everything else
  keeps the driver's choice. Env `XEN_UNCOMPRESSED`: empty / `peer` (default) = that, `all` = every Device / Shared
  allocation uncompressed (what c132f did), `none` = no hint (upstream master as is: the export's decompress alone).
- Merge of rounds c94 ... c113x (every feature kept, all off by default as before). Conflicts resolved:
  * qwen38 prefill: upstream makes a call's PLE rows in `pf_ple_rows` (when the PLE layer is next) and runs the PLE
    block, the GDN inputs and the MoE routing on each row's owner. A merged call (`XEN_QWEN38_PF_MERGE`, c108x) and
    its fused groups (`XEN_QWEN38_PF_FUSED`, c110x) keep the c110x paths: `pf_ple_rows` reads each member's own
    slot's n-gram context, `pf_owner_ple` runs the every-card PLE block per member after `pf_owner_state`, and
    `PfRun::gdn_owner` / `moe_routed` stay off (the bf16 xa / xm shares). One-sequence calls take upstream's paths.
  * `src/arch/qwen38/serve.cpp`: `XEN_GRAPH_FLOOR_GIB` now sets the floor of upstream's `record_buckets_ahead`;
    `--conf-rows`' layout floor follows `XEN_GRAPH_ROOM_MIB` (+ 32 MiB) when that is set, like the graph eviction.
  * `src/core/batch_engine.cpp`: the thinking budget's draft drop runs before upstream's `--conf-rows` probabilities
    are taken, and `think_cut` clears them with the drafts.
  * `src/CMakeLists.txt` (kv_spill.cpp beside upstream's adapter.cpp), `tools/server/main.cpp` (`--conf-rows` beside
    the thinking budget), `include/xenithium/core/batch_engine.hpp` (both request fields).
- Not ported: c114x's two host-copy lifetime waits (never built or run; not part of c113x); the `g16` branch (a
  separate experiment); c132f's l0.cpp (replaced by `XEN_UNCOMPRESSED=all`).
- Evidence: CPU build on octoserver (icpx 2026.2, Release, Ninja, -j8, nice 19): 0 errors, 0 warnings; ctest -L host
  24/26, the two failures are the known ones (`thinking-budget-host`: the same 4 checks as c113x; `launch`: two MoE
  ranking card checks that fail on this host with pristine upstream master too); `xenithium-server --help` lists
  every flag; a negative `--thinking-budget` exits 2. The fix alone on upstream master builds and passes the launcher's
  catalog check. NO GPU run yet on this branch: the merged / fused prefill on the new base and the mailbox fix need
  a window (probe_c111x-style parity, then the full-context battery) before any switch.

## branch freeze-1203 (round c137x): the all-user freeze when the KV pool sheds long sessions
- Why: in the c135 UF soak (16 users, 3 Dec) every user got no token for 30.8 s at 16:07:22, then 30.2 + 34.9 + 29.7 s
  between 16:10:08 and 16:11:46 UTC. Each was one Tier-2 save of a parked ~258K-token battery session, run on the
  engine's only thread: a new request found no empty slot, `place()` took the least recently used parked slot and
  `pc_evict` -> `pc_tier2_write` -> `Model::spill_snapshot` + `Model::spill_kv` wrote it to NVMe. `spill_kv` copied the
  image one page and one buffer at a time with a queue wait after each (4,029 pages x ~65 buffers x 4 cards, ~1.05 M
  waits), folded a bytewise CRC (~0.5 GB/s) and fsynced the 5.8 GB file before returning. Spill-file timestamps of
  save 27: snapshot 0.47 s, KV image 27.6 s, fsync + commit ~6.7 s = the 34.9 s every client saw. Smaller parked
  sessions cost the same per token (an 8K-token session: ~1.6-2.0 s of all-user stall; 160 of them in the soak's last
  22 minutes). Not upstream code: the tier is ours (round c94); upstream's kv-lend park default and cold-expert stage
  were not involved (KV lending off, all experts in VRAM).
- Changed:
  * `include/xenithium/model/kv_spill.hpp`, `src/model/kv_spill.cpp`: `kv_spill_runs` / `kv_spill_walk` (an image as
    runs of consecutive physical pages through a large bounce; the record's byte order is unchanged), a slice-by-8 CRC
    (the same value; `crc32_bytewise` kept as the reference), the store's catalog and counters behind a mutex
    (`stats()` returns a copy; cap victims are unlinked outside the lock), and `KvSpillWriter` (a background thread
    that writes, folds the CRC, fsyncs, renames and applies the cap; pinned staging chunks; backpressure; pending keys).
  * `src/arch/qwen38/kv_spill.cpp`: save and reload batched (one queue wait per bounce, ~22 per card for 258K tokens);
    with the writer the engine thread only stages the bytes; a reload or a drop waits for a record still being written;
    a stderr line for every save / reload over 1 s on the engine thread (all of them with `XEN_SPILL_LOG`).
  * `src/core/batch_engine.cpp`: `engine: Tier-2 save of slot N (T tokens) held the scheduler X ms` and the reload's
    `(the scheduler held X ms)` (over 1 s, or every one with `XEN_SPILL_LOG`). No scheduling change.
  * `src/arch/qwen38/model.cpp` / `model.hpp`: the writer stops before the destructor frees pinned memory.
  * `tests/test_kv_spill_async_host.cpp` (ctest `kv-spill-async-host`, label host).
- Switches: `XEN_SPILL_BATCH` (default on; `0` = the c135x page-by-page path), `XEN_SPILL_BOUNCE_MIB` (64),
  `XEN_SPILL_ASYNC=1` (default off: the background writer), `XEN_SPILL_STAGE_MIB` (6144 MiB of pinned staging).
- Evidence (CPU only): build 0 errors 0 warnings; ctest -L host 25/27, the two failures are the known ones (identical
  [FAIL] lines to c135x); `kv-spill-async-host`: walked image == page-by-page image in 1,344 random cases, reload exact,
  258K-token card image = 86 copies and 22 waits (was 261,885 each), CRC 2.9-3.3 GB/s vs 0.5-0.6 GB/s, the writer
  byte-identical with 2 chunks, abort / stop / drop-while-pending leave no file, cap from the writer thread with a
  concurrent reader; clean under ThreadSanitizer (gcc build on omarchy). NO GPU run yet: test plan in omarchy
  `~/claude-jobs/c135-xen-upstream/TESTPLAN-c137x.md` (deterministic trigger `c137_freeze.py`, arms FX0/FX1/FX2/FXR).

## branch freeze-1203 (round c138x): the c138 review of c137x's spill code
- Why: an outside review of c137x (omarchy `~/claude-jobs/c138-gemini-review/REVIEW.md`, 9 findings + test gaps) and
  our own reading. Not upstream code (the tier is ours since c94).
- Changed (`include/xenithium/model/kv_spill.hpp`, `src/model/kv_spill.cpp`, `src/arch/qwen38/kv_spill.cpp`,
  `include/xenithium/arch/qwen38/{model,step_model}.hpp`, `include/xenithium/core/batch_engine.hpp`, `src/core/batch_engine.cpp`):
  * Keys: `KvSpill::next_key()` hands out keys above every key written or found by `sweep()`; `Model::spill_seq_` is
    gone (it restarted at 1 over a directory that still held the last run's records, so a failed async write under a
    reused key left the OLD record readable and a resume could restore another session's KV). A record that does not
    commit is erased from the catalog; a record rewritten under the other kind unlinks the old file; a sweep over two
    files of one key keeps the newer (mtime in ns, key as tie-break). Finding 1.
  * `spill_init` twice: writer stopped, staging and bounce released, store closed first (c137x freed staging under a
    running writer and kept a too-small bounce). `KvSpill::close()`; `open_` atomic. Finding 2.
  * Drops: `KvSpillWriter::drop()` cancels a pending record (its chunks handed back unwritten, never committed, no cap
    eviction for it) instead of waiting for its write + fsync on the scheduler; a committed record leaves the catalog
    at once and is unlinked on the writer's commit thread. The qwen38 adapter now forwards `spill_drop` at all (it
    never did: the engine's drops stopped at the interface's no-op default, so consumed records stayed on disk until the
    cap evicted them). Finding 3.
  * Two writer threads: data (write + CRC, a chunk back after each write) and commit (fsync, rename, dir fsync, cap,
    unlinks), so a 5.8 GB record's fsync no longer holds the next record's staging. `put_bytes` packs pieces into one
    rolling chunk (a snapshot: ceil(total / 64 MiB) chunks instead of 5). The `.tmp` name carries a per-write sequence
    (two writes of one key can now be in flight). Finding 4.
  * `fab_.alloc_host` throws on failure, so a short staging allocation threw out of `spill_init` (server boot) and a
    failed bounce / reload buffer out of the engine loop; now a failure is a smaller staging or a missed save, and a
    short staging keeps 3/4 (at least 8 chunks back as headroom). Finding 5.
  * A KV image carries its snapshot's key (`Meta::companion`, catalog only, file format unchanged): the cap keeps or
    evicts the pair together, an image whose snapshot is already gone is not committed, and `pc_tier2_in` checks the
    snapshot (`StepModel::spill_has`) before reading a multi-GiB image. `StepModel::kv_spill_for` passes the pairing
    (default: `kv_spill`). Finding 6.
  * `XEN_SPILL_BATCH=0` refuses `XEN_SPILL_ASYNC=1` with a line saying so (c137x ran batched copies anyway, through
    1,536 4 MiB staging chunks); settings parsed by `kv_spill_config_from_env()`. Finding 7.
  * A save stops copying off the cards at the next chunk once the writer failed on it (`KvSpillWriter::failed`, a full
    disk) or its snapshot record is gone. Finding 8 (first half; a snapshot-only resume without the image is not
    added: with a shared pool the image is what a resume needs).
  * RAII: the staging chunk and the open writer record are released on every way out of a save (exceptions from a
    copy or a wait included); `Out` / `In` close on destruction; key 0 refused; pending keys counted, not a set;
    `running_` atomic. Finding 9.
- Test: `kv-spill-async-host` adds config, keys after a restart, kind mismatch, duplicate files, failed writes
  (RLIMIT_FSIZE as a full disk, a read-only dir), cancel vs a held commit, 200 random drops, reads beside commits /
  evictions / drops, reload onto another table and bounce on 4 cards, packing, pairs, reopen. The wall-clock CRC
  assertion is now information only.
- Not changed: the cap still applies at commit, so the filesystem needs room for the cap plus the largest record in
  flight (documented in kv_spill.hpp); records found after a restart are unreachable (the engine's index is RAM only)
  and are the cap's first victims; Model::spill_* still has no host test (it needs the cards: FX arms).
- Review 2 (omarchy `~/claude-jobs/c138-gemini-review/rereview/REVIEW2.md`: "nothing serious left", the 9 findings
  fixed, 5 low ones), all five done: an `abort()` that answers no write failure cancels the record (its queued chunks
  are handed back unwritten, counted as cancelled); cancellation is per `begin()` (a drop no longer cancels a later
  record of the same key); `start()` stops cleanly when a thread cannot be created; the save and the reload wait the
  card's queue on any way out before the bounce can be freed; a record dropped during its fsync does not enter the
  catalog (so the cap evicts nothing for it), and a KV image that fails on its own takes its snapshot record with it.
  Also: the index's record bound (`--kv-spill-records`, 128 in production) hands its victims back and the engine drops
  their files (before, each trim left a snapshot + image pair on disk until the byte cap evicted it). Tests for each.
- Review 3 (omarchy `~/claude-jobs/c138-gemini-review/rereview2/REVIEW3.md`: "nothing affects production", the 5
  review-2 findings fixed, concurrency invariants hold; 2 low ones on key reuse outside `next_key()`), both done: the
  writer's failure flag is per `begin()` (a key written again after a failure is not taken for failed, and its abort is
  a cancel); `KvSpillIndex` hands back a replaced entry's snapshot key, trims at once on a smaller bound and forgets
  pending hand-backs on `clear()`.
