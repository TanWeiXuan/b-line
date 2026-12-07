# The gates: xenithium_test(NAME [GPU] [TIMEOUT s] LIBS ...) builds build/xenithium-test-NAME from test_NAME.cpp and
# registers it with ctest under the label host or gpu. scripts/test.sh runs `ctest -L host`, then `-L gpu` when no
# other process holds the cards. A new gate = one line here.

# ---- host --------------------------------------------------------------------------------------------------------------
xenithium_test(model LIBS xenithium_model)  # checkpoint parsing (synthetic shards + the real model when present)
xenithium_test(adapter LIBS xenithium_model)  # a PEFT LoRA directory: refusals by name, the qwen35 placement on one and two cards
xenithium_test(qsa-host LIBS xenithium_pack)
xenithium_test(ple-host LIBS xenithium_model)
xenithium_test(row-reader-host LIBS xenithium_model)  # q38-q4 (B4): RowReader::make_resident / lock_resident byte-identical to pread()
xenithium_test(eval LIBS xenithium_eval Threads::Threads)
xenithium_test(tokenizer LIBS xenithium_text)
xenithium_test(chat LIBS xenithium_text)
xenithium_test(jinja LIBS xenithium_text)
target_compile_definitions(xenithium-test-jinja PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(server LIBS xenithium_serve)
target_compile_definitions(xenithium-test-server PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")  # tests/data/vision
xenithium_test(launch TIMEOUT 120 LIBS xenithium_launch)
target_compile_definitions(xenithium-test-launch PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(models-script TIMEOUT 120 LIBS xenithium_launch)  # scripts/download-model.sh: the rejections, the folder it picks, the git-LFS refusal (a stub git, no network)
target_compile_definitions(xenithium-test-models-script PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(bench LIBS xenithium_bench)  # the benchmark tool: decoders, corpus pin, suites, run file, a local endpoint end to end
xenithium_test(quant-host LIBS xenithium_quant)
xenithium_test(route-record LIBS xenithium_model)  # the hot-expert ranking recorded while serving
xenithium_test(placement LIBS xenithium_model)  # the live expert exchange's policy
xenithium_test(kv-spill-host LIBS xenithium_model)  # Tier-2 KV spill: save -> the RAM tier gives it up -> byte-identical reload, the --kv-spill-gib cap, the atomic (.tmp + fsync + rename) write, a restart over the directory
xenithium_test(kv-spill-async-host LIBS xenithium_model Threads::Threads)  # c137x: the batched KV-image copy plan (byte order = c135x page by page), the slice-by-8 CRC, the background record writer (XEN_SPILL_ASYNC)
xenithium_test(thinking-budget-host TIMEOUT 120 LIBS xenithium_serve)  # --thinking-budget: the cutoff closes a runaway reasoning block with the encoded --thinking-end-str, drops its pending drafts, keeps the KV state consistent and leaves a non-empty answer; budget 0 and a self-closed block are untouched; the flag / XEN_THINKING_BUDGET parse and the negative-budget exit 2
target_sources(xenithium-test-thinking-budget-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)  # the gate drives the server's own command line (server_cli::parse)
xenithium_test(thinking-effort-host TIMEOUT 120 LIBS xenithium_serve)  # c113x: the per-effort thinking budget table (vLLM B70_THINKING_BUDGET), reasoning.effort alias, own thinking_token_budget, --thinking-budget-table
target_sources(xenithium-test-thinking-effort-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(repetition-host LIBS xenithium_serve)  # c171: the n-gram repetition stop (vLLM B70-0010): spec, request field, exact trigger point, --repetition-detection / XEN_REPETITION_DETECTION
target_sources(xenithium-test-repetition-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(drafter-tap-env-host LIBS xenithium_serve)  # q38-tap: --drafter-feat-tap / --drafter-feat-shift and their XEN_DRAFTER_FEAT_TAP / _SHIFT fallbacks (the flag wins, a bad value exits 2)
target_sources(xenithium-test-drafter-tap-env-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(cli-env-host LIBS xenithium_serve)  # q38-q4 (B1): XEN_DRAFTER_CUT / XEN_SAMPLE_THREADS / XEN_KV_SPLIT / XEN_PREFIX_LIVE / XEN_PREFILL_GRAPHS env fallbacks (CLI > env > default, bad values exit 2)
target_sources(xenithium-test-cli-env-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(markup-guard-host LIBS xenithium_serve)  # q38-sec: request text such as <|im_end|> / <think> never becomes a control token (encode_guarded, Jinja + built-in spans, production template, 17 c178 cases, --markup-guard / XEN_MARKUP_GUARD)
target_sources(xenithium-test-markup-guard-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(pf-merge-host LIBS xenithium_util)  # qwen38 merged prefill call (c108x): the lane planner, its refusals, and a toy hybrid model run merged vs solo bit for bit
xenithium_test(pf-dfctx-host LIBS xenithium_util)  # q38-q4 (B3): XEN_PF_DFLASH_CTX parse, effective, keep (single+merged), ring-skip simulation
xenithium_test(transport-host LIBS xenithium_util)  # inter-card transport policy (XEN_P2P_MODE, XEN_SPIN_BACKOFF) and Linux sysfs PCIe switch/root-port topology detection (fake sysfs trees)
xenithium_test(rows128-host LIBS xenithium_serve)  # qwen38 TP4 128-row decode steps: row/segment/wire bounds, 4-word MoE mask packing, exact per-card VRAM accounting, --step-rows / XEN_STEP_ROWS CLI+env parse, tiering
target_sources(xenithium-test-rows128-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
xenithium_test(q38-wins-host LIBS xenithium_serve xenithium_model)  # q38-wins: TP4 bf16 wire math, decode_tuning parsers/policies, DFlash2 int4 plan, CLI/env defaults unchanged, start-server.sh dry-run validation
target_sources(xenithium-test-q38-wins-host PRIVATE ${PROJECT_SOURCE_DIR}/tools/server/options.cpp)
target_compile_definitions(xenithium-test-q38-wins-host PRIVATE XEN_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(moe-cpu-host LIBS xenithium_pack)  # the decode MoE's CPU path (ISAs bit-equal, reference, pool)
xenithium_test(cards LIBS xenithium_util)  # B60 / B65 support: the card table, identification, XEN_EMU_CARD
xenithium_test(image LIBS xenithium_util)  # data URLs, the PNG / JPEG decoders vs the reference's pixels
target_compile_definitions(xenithium-test-image PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(fetch LIBS xenithium_util Threads::Threads)  # media URLs (http, https via dlopen'd OpenSSL)
target_compile_definitions(xenithium-test-fetch PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(video-host LIBS xenithium_model xenithium_text)  # video sampling / sizing / pixels / tokens vs the reference, the ffmpeg frame source
target_compile_definitions(xenithium-test-video-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(qwen38-mrope-host LIBS xenithium_model xenithium_pack)  # qwen38 M-RoPE (c109x): the reference's positions / cos / sin / rotations, the prep kernel's row choice, the chunk state
target_compile_definitions(xenithium-test-qwen38-mrope-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(vision-host LIBS xenithium_model)  # the image processor (resize, patches, tables) vs the reference
target_compile_definitions(xenithium-test-vision-host PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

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
xenithium_test(dflash GPU LIBS xenithium_kernels)
xenithium_test(ple GPU LIBS xenithium_kernels)
xenithium_test(lora GPU LIBS xenithium_arch)  # LoRA deltas: lora_apply vs the host reference through the loaded adapter, zero-adapter invariance, the guards
xenithium_test(wire GPU LIBS xenithium_kernels)  # the two-card sums' bits for every row count and slot width
xenithium_test(rows16 GPU LIBS xenithium_kernels)  # the 16-row kernel shape keeps every row's bits
xenithium_test(vision GPU TIMEOUT 900 LIBS xenithium_arch)  # the encoder kernels + the vision tower vs the reference
target_compile_definitions(xenithium-test-vision PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(vision-model GPU TIMEOUT 900 LIBS xenithium_arch xenithium_text)  # the 27B's M-RoPE (decode == prefill after images, snapshots)
target_compile_definitions(xenithium-test-vision-model PRIVATE XENITHIUM_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
xenithium_test(autoround GPU LIBS xenithium_quant_gpu xenithium_quant)
