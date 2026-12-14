# The gates: xenithium_test(NAME [GPU] [TIMEOUT s] LIBS ...) builds build/xenithium-test-NAME from test_NAME.cpp and
# registers it with ctest under the label host or gpu. scripts/test.sh runs `ctest -L host`, then `-L gpu` when no
# other process holds the cards. A new gate = one line here.
# Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).

# ---- host --------------------------------------------------------------------------------------------------------------
xenithium_test(model LIBS xenithium_model)  # checkpoint parsing (synthetic shards + the real model when present)
xenithium_test(adapter LIBS xenithium_model)  # a PEFT LoRA directory: refusals by name, the qwen35 placement on one and two cards
xenithium_test(qsa-host LIBS xenithium_pack)
xenithium_test(ple-host LIBS xenithium_model)
xenithium_test(row-reader-host LIBS xenithium_model)  # q38-q4 (B4): RowReader::make_resident / lock_resident byte-identical to pread()
xenithium_test(eval LIBS xenithium_eval Threads::Threads)
xenithium_test(tokenizer LIBS xenithium_text)
xenithium_test(chat LIBS xenithium_text)
xenithium_test(toolcall-set LIBS xenithium_text)  # the six agent tasks of a tester (read, search, tests, weather, ticket, no tool) as raw Qwen3.8 outputs through the chat parser
xenithium_test(jinja LIBS xenithium_text)
target_compile_definitions(xenithium-test-jinja PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(server LIBS xenithium_serve)
target_compile_definitions(xenithium-test-server PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data/vision
xenithium_test(launch TIMEOUT 120 LIBS xenithium_launch)
target_compile_definitions(xenithium-test-launch PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(models-script TIMEOUT 120 LIBS xenithium_launch)  # scripts/download-model.sh: the rejections, the folder it picks, the git-LFS refusal (a stub git, no network)
target_compile_definitions(xenithium-test-models-script PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(bench LIBS xenithium_bench)  # the benchmark tool: decoders, corpus pin, suites, run file, a local endpoint end to end
xenithium_test(quant-host LIBS xenithium_quant xenithium_model)  # + the int8-row expert bake (rtn --bits 8): quantize_i8_rows per row, the export read back
xenithium_test(route-record LIBS xenithium_model)  # the hot-expert ranking recorded while serving
xenithium_test(placement LIBS xenithium_model)  # the live expert exchange's policy
xenithium_test(kv-spill-host LIBS xenithium_model)  # Tier-2 KV spill: save -> the RAM tier gives it up -> byte-identical reload, the --kv-spill-gib cap, the atomic (.tmp + fsync + rename) write, a restart over the directory
xenithium_test(kv-spill-async-host LIBS xenithium_model Threads::Threads)  # the batched KV-image copy plan (byte order = page by page), the slice-by-8 CRC, the background record writer (XEN_SPILL_ASYNC)
xenithium_test(thinking-budget-host TIMEOUT 120 LIBS xenithium_serve)  # --thinking-budget: the cutoff closes a runaway reasoning block with the encoded --thinking-end-str, drops its pending drafts, keeps the KV state consistent and leaves a non-empty answer; budget 0 and a self-closed block are untouched; the flag / XEN_THINKING_BUDGET parse and the negative-budget exit 2
target_sources(xenithium-test-thinking-budget-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)  # the gate drives the server's own command line (server_cli::parse)
xenithium_test(kv-outgrew-host TIMEOUT 120 LIBS xenithium_serve)  # a request whose prefill the model refuses (position + rows past its slot's KV: "the prompt outgrew the KV capacity") or whose prompt fills the slot fails alone with a 400 naming the counts; neighbours decode on unchanged, the slots are freed, the engine keeps serving; a full shared pool only waits
xenithium_test(spill-reload-host TIMEOUT 180 LIBS xenithium_serve)  # a Tier-2 (NVMe) reload restores the record that was chosen, found by its id after place()'s own evictions wrote and trimmed records (the index's places move): never another sequence's state, never a position past the prompt (the prefill read past its prompt: c558); a soak with preemptions, the RAM prefix cache and 3 records gives every answer the reference answer
xenithium_test(thinking-effort-host TIMEOUT 120 LIBS xenithium_serve)  # the per-effort thinking budget table, reasoning.effort alias, own thinking_token_budget, --thinking-budget-table
target_sources(xenithium-test-thinking-effort-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(fast-preset-host TIMEOUT 120 LIBS xenithium_serve)  # the opt-in "fast" preset: request field + XEN_PRESET_DEFAULT, never on tool turns / own system prompts, the voice prefix (byte-equal to tests/data/fast_preset_voice.txt, credit in NOTICE), the halved thinking budget
target_sources(xenithium-test-fast-preset-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
target_compile_definitions(xenithium-test-fast-preset-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(metrics-hist-host TIMEOUT 120 LIBS xenithium_serve Threads::Threads)  # c590: the /metrics latency and length histograms: bucket layouts (every vLLM le present), observe edges, merge, the stub engine's inter-token and per-request samples, observe() cost on the step thread
xenithium_test(itl-parallel-host TIMEOUT 120 LIBS xenithium_serve Threads::Threads)  # c636: ITL histogram counted once under parallel speculative sampling (no bucket/+Inf vs count race)
xenithium_test(kernel-guard-host LIBS xenithium_util)  # bodogfoo's kernel < 7.2 guard for XEN_UNCOMPRESSED=all (issue #15): the release parse, the threshold, the override
xenithium_test(bind-host TIMEOUT 120 LIBS xenithium_serve)  # issue #9's bind guard: the loopback default, the refusal of a non-loopback bind without an API key, --allow-insecure-bind / XEN_ALLOW_INSECURE_BIND acceptance, one loopback socket on the spare test port
target_sources(xenithium-test-bind-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)  # the gate drives the server's own command line (server_cli::parse)

# --max-body-bytes / XEN_MAX_BODY_BYTES: -1 is the "no limit" sentinel, 0 and below -1 are refused, the flag wins
# over the env.
xenithium_test(max-body-host TIMEOUT 120 LIBS xenithium_serve)
target_sources(xenithium-test-max-body-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(pf-merge-host LIBS xenithium_util)  # qwen38 merged prefill call: the lane planner, its refusals, and a toy hybrid model run merged vs solo bit for bit
xenithium_test(pf-exact-host LIBS xenithium_util)  # the exact two-card prompt-read switches' host decisions (pf_exact.hpp: env parse, what applies, lane counts / cuts as before when off, MoE calls, gates); the bits: probe model --pf-exact-gate
xenithium_test(pf-dfctx-host LIBS xenithium_util)  # the DFlash context pass switches' host decisions (pf_exact.hpp PfDfCtx: XEN_PF_DFLASH_CTX parse, what applies, which passes are kept, the ring rule and a ring simulation); the bits: probe model --pf-dfctx-gate
xenithium_test(repetition-host LIBS xenithium_serve)  # c171: the n-gram repetition stop (vLLM B70-0010): spec, request field, exact trigger point, --repetition-detection / XEN_REPETITION_DETECTION
target_sources(xenithium-test-repetition-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(drafter-tap-env-host LIBS xenithium_serve)  # q38-tap: --drafter-feat-tap / --drafter-feat-shift and their XEN_DRAFTER_FEAT_TAP / _SHIFT fallbacks (the flag wins, a bad value exits 2)
target_sources(xenithium-test-drafter-tap-env-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(moe-topk-env-host LIBS xenithium_serve)  # c587: --moe-topk / --moe-topk-norm and XEN_MOE_TOPK / XEN_MOE_TOPK_NORM (defaults off, the flag wins, bad values and token_alpha without a count exit 2)
target_sources(xenithium-test-moe-topk-env-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(cli-env-host LIBS xenithium_serve)  # q38-q4 (B1): XEN_DRAFTER_CUT / XEN_SAMPLE_THREADS / XEN_KV_SPLIT / XEN_PREFIX_LIVE / XEN_PREFILL_GRAPHS env fallbacks (CLI > env > default, bad values exit 2)
target_sources(xenithium-test-cli-env-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(markup-guard-host LIBS xenithium_serve)  # q38-sec: request text such as <|im_end|> / <think> never becomes a control token (encode_guarded, Jinja + built-in spans, production template, 17 c178 cases, --markup-guard / XEN_MARKUP_GUARD)
target_sources(xenithium-test-markup-guard-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(wsl-host TIMEOUT 120 LIBS xenithium_serve)  # WSL2 mode (docs/wsl.md): detection over fake trees, the free-VRAM estimate (Level Zero total, card-table cap, margin), --wsl / --wsl-keepalive-s + env, the idle keep-alive and its answer check end to end over a scripted engine, the garbage-reply guard
target_sources(xenithium-test-wsl-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)  # the gate drives the server's own command line (server_cli::parse)
xenithium_test(transport-host LIBS xenithium_util)  # inter-card transport policy (XEN_P2P_MODE, XEN_SPIN_BACKOFF) and Linux sysfs PCIe switch/root-port topology detection (fake sysfs trees)
xenithium_test(rows128-host LIBS xenithium_serve)  # qwen38 TP4 128-row decode steps: row/segment/wire bounds, 4-word MoE mask packing, exact per-card VRAM accounting, --step-rows / XEN_STEP_ROWS CLI+env parse, tiering
xenithium_test(decode-profile-host LIBS xenithium_util)  # XEN_DEC_PROFILE server output for one, two and four cards
xenithium_test(conf-rows-host LIBS xenithium_util)  # rows by the drafts' confidence at 9-16 streams on 32 rows (XEN_CONF_ROWS_WIDE) and the logit(q) bins (XEN_CONF_LOGIT_BINS): bins math, layout tables and the pick vs a host replay simulator's policy (golden), row-budget invariants, the default path == the old loop
target_sources(xenithium-test-rows128-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(q38-wins-host LIBS xenithium_serve xenithium_model)  # q38-wins: TP4 bf16 wire math, decode_tuning parsers/policies, DFlash2 int4 plan, CLI/env defaults unchanged, start-server.sh dry-run validation
target_sources(xenithium-test-q38-wins-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
target_compile_definitions(xenithium-test-q38-wins-host PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(moe-cpu-host LIBS xenithium_pack)  # the decode MoE's CPU path (ISAs bit-equal, reference, pool)
xenithium_test(moe-w8-host LIBS xenithium_pack)  # the int8-row expert blobs (w8r1): layout sizes, moe_w8_pack == pack_dense_i8, the TP 1 / 2 / 4 splits == each card's code slice, every byte written
xenithium_test(route-flip-host LIBS xenithium_util)  # c593: moe_rows vs decode routing: two router summation orders + bf16 route keys flip a logit near a rounding midpoint; route_tol::judge accepts exactly those rows and refuses real differences
xenithium_test(cards LIBS xenithium_util)  # the Battlemage card table (B70 / B65 / B60 / B50), identification, XEN_EMU_CARD
xenithium_test(launch-shapes LIBS xenithium_util)  # the launch-shape choices by launch profile; which shipped W4 launches a B70 packs
xenithium_test(smallcard LIBS xenithium_util)  # 12 / 16 GB cards: the two opt-in presets, the budget script's numbers, SMALLCARD.md (no GPU)
target_compile_definitions(xenithium-test-smallcard PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(image LIBS xenithium_util)  # data URLs, the PNG / JPEG decoders vs the reference's pixels
target_compile_definitions(xenithium-test-image PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(fetch LIBS xenithium_util Threads::Threads)  # media URLs (http, https via dlopen'd OpenSSL)
target_compile_definitions(xenithium-test-fetch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(video-host LIBS xenithium_model xenithium_text)  # video sampling / sizing / pixels / tokens vs the reference, the ffmpeg frame source
target_compile_definitions(xenithium-test-video-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(qwen38-mrope-host LIBS xenithium_model xenithium_pack)  # qwen38 M-RoPE: the reference's positions / cos / sin / rotations, the prep kernel's row choice, the chunk state
target_compile_definitions(xenithium-test-qwen38-mrope-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(moe-topk-host LIBS xenithium_model xenithium_pack)  # c587: opt-in test-time MoE top-k + token_alpha (Eq. 4): the routing math vs a full-softmax reference, the lane algorithm, default identity, bounds / refusals, Config
target_compile_definitions(xenithium-test-moe-topk-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(vision-host LIBS xenithium_model)  # the image processor (resize, patches, tables) vs the reference
target_compile_definitions(xenithium-test-vision-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# Qwen4-35B-A3B (qwen4_moe under arch qwen38) without weights: its config, the official checkpoint's tensors as sparse
# headers (validate, the RTN bake's layout, the TP2 plan / budget), the PLE layout, the QAT NVFP4 quantiser, resident PLE rows
xenithium_test(qwen4-host LIBS xenithium_model xenithium_serve)
target_compile_definitions(xenithium-test-qwen4-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
# Qwen4 prompts tokenized span by span = the reference encoder (encoding_qwen4.py + tiktoken) id for id, every
# renderer (built-in, checkpoint Jinja, a Jinja with an operator system note); --effort-raise (high / unset -> xhigh)
xenithium_test(qwen4-segments-host LIBS xenithium_model xenithium_serve xenithium_text)
target_compile_definitions(xenithium-test-qwen4-segments-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# ---- gpu ---------------------------------------------------------------------------------------------------------------
xenithium_test(l0 GPU TIMEOUT 120 LIBS xenithium_rt)
xenithium_test(kernels GPU LIBS xenithium_kernels)
xenithium_test(w4kn GPU LIBS xenithium_kernels)  # onednn-refactor: the kn-layout decode GEMM vs w4a16_gemm_rows
xenithium_test(head GPU LIBS xenithium_kernels)
xenithium_test(moe GPU LIBS xenithium_kernels)
xenithium_test(gdn GPU LIBS xenithium_kernels)
xenithium_test(qsa GPU LIBS xenithium_kernels)
# Real trained weights and both reserved B60s are required; not a default ctest.
add_executable(xenithium-check-trained-qsa-storage check_trained_qsa_storage.cpp)
xenithium_sycl(xenithium-check-trained-qsa-storage)
target_link_libraries(xenithium-check-trained-qsa-storage PRIVATE xenithium_arch)
# XRV replay of the trained QSA decode score stage: the FMA reference vs the XMX scorer (XEN_QSA_XMX_SCORE) on fixed inputs,
# timing + top-512 identity against an fp64 CPU reference (exit 1 on a selection mismatch beyond near ties). Not a default ctest.
add_executable(xenithium-xrv-qsa-trained-score xrv_qsa_trained_score.cpp)
xenithium_sycl(xenithium-xrv-qsa-trained-score)
target_link_libraries(xenithium-xrv-qsa-trained-score PRIVATE xenithium_kernels)
xenithium_test(gqa GPU LIBS xenithium_kernels)
xenithium_test(tqsa-accept GPU LIBS xenithium_kernels)  # XEN_ACCEPT_BATCH: batched == per-segment accept, byte for byte
xenithium_test(gqa128 GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(gqa-flint GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(moe-aff GPU TIMEOUT 600 LIBS xenithium_kernels)
xenithium_test(dflash GPU LIBS xenithium_kernels xenithium_arch)  # + DFlashConfig::load on tests/data/qwen4/dflash2
target_compile_definitions(xenithium-test-dflash PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(ple GPU LIBS xenithium_kernels)
xenithium_test(lora GPU LIBS xenithium_arch)  # LoRA deltas: lora_apply vs the host reference through the loaded adapter, zero-adapter invariance, the guards
xenithium_test(wire GPU LIBS xenithium_kernels)  # the two-card sums' bits for every row count and slot width
xenithium_test(rows16 GPU LIBS xenithium_kernels)  # the 16-row kernel shape keeps every row's bits
xenithium_test(vision GPU TIMEOUT 900 LIBS xenithium_arch)  # the encoder kernels + the vision tower vs the reference
target_compile_definitions(xenithium-test-vision PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(vision-model GPU TIMEOUT 900 LIBS xenithium_arch xenithium_text)  # the 27B's M-RoPE (decode == prefill after images, snapshots)
target_compile_definitions(xenithium-test-vision-model PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(autoround GPU LIBS xenithium_quant_gpu xenithium_quant)
