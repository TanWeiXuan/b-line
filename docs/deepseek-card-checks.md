# DeepSeek-V4.1-Flash-1214: what to check on the 4 cards before the release

Run on octo (or any box with 4 Arc Pro B70 and 206+ GiB RAM). Every card action needs `~/bin/qwen-audit --kind other ... -e <evidence>` APPROVE first. Cards are taken one
group at a time with the usual locks; `ZE_AFFINITY_MASK` set; 60 s gap between engines; SEL / errsrc / xe / AER read before and after. Results go to a file (a RESULT.md table row), and
`scripts/ds41-release-doc.py collect` copies them into `docs/deepseek.md` (rows named in `docs/ds41/release.json`); nothing is typed into the page by hand. The release kit's own
card check is `scripts/ds41-smoke.sh` (the installer's last step).

## A. B-Line 1.0 must still work (the regression gates, 4 cards or fewer, nothing DeepSeek)
1. Qwen4-35B-A3B on 2 cards: start, 5 chat requests, one tool call, one 128K prompt; decode tok/s equal to the 1.0.0 table within noise.
2. Qwen3.8 Flash-Next on 4 cards: same, plus the `tests/install` router / connect suites against the live server.
3. `ctest -L gpu` (the GPU gates of `tests/CMakeLists.txt`) on 2 free cards: the same pass list as 1.0.0.
4. The default start path with the two new env switches unset: `src/rt/device.cpp` queues unchanged (`XEN_DS41_QUEUE_NOPROF` / `XEN_DS41_QUEUE_DISCARD` are read only when set).

## B. New DeepSeek gates (card, 4 cards L0 4-7 or 0-3)
1. **Engine boots**: `scripts/start-server.sh` with `XEN_MODEL_ENV=deepseek41-flash-1214-iq`; READY line, load time, per-card VRAM from `/health` (`stage_info`), RAM (`free -g`) after load. Fills `XEN_DS41_RAM_GIB` (the 16 GiB margin is an assumption).
2. **Engine-built-in checks on the IQ kernels**: `ds41-iq-host` (needs numpy + the ggml fork library: SKIPs on the PC, runs on octo), `ds41-iq-experts`; then one real-file bit check of 64 rows per format (c677 harness).
3. **First text**: the 10 golden prompts, then a chat prompt, a code prompt, a maths prompt; greedy answers sane; `nonfinite` 0 in every reply.
4. **API end to end** on the real server: `/v1/chat/completions` plain + stream; a request with 3 parallel tools; a second turn with the three results sent in reverse order; `tool_choice: "none"`; `reasoning_effort` low / high / `none`; a 2,000-token prompt; a 2,100-token prompt (must be a 400 naming the limit).
5. **Streaming** (new, never run on a card): tokens must arrive one by one in /ui and in a streamed API call (engine `"stream": true`); a client disconnect ends the request at once for the client; one non-streamed request still returns the single JSON document.
6. **/ui**: chat page and the agent tab against the DeepSeek model: one chat, one agent run with two parallel tool calls (read two files).
7. **Speed** (fills the table in `docs/deepseek.md`): 1 user short prompt; 1 user 2K prompt (time to first token); the engine's own 4-user batch benchmark (`/v1/generate_batch`, 4 users).
8. **Quality**: KL on the 200-prompt public set against the exact copy (quant helper's harness), tools battery 20/20 incl. parallel calls, uncensored probe if that bar applies to this build.
9. **Soak**: 2 h of mixed requests: 0 errors, 0 SEL growth, 0 xe / AER lines, `/health` 200, clean restart (`POST /v1/shutdown` then start again).
10. **Stop is clean**: stopping `xenithium-server` takes the engine down within 2 minutes (the launcher's watcher posts `/v1/shutdown`, then SIGTERM on the engine's pid; never `kill -9`); the cards are free after.
11. **Lower bound checks**: 3 cards -> the launcher refuses with the plain message; RAM 128 GiB -> refused with the number; wrong `XEN_DS41_PCI` -> the engine's own error.

## B2. Chunked prefill and the XMX prefill kernel (new, never run on a card)
1. **xf4 engine, bit identity** (`xenithium-ds41-1214`, exact copy): `python3 -I tests/ds41_chunk_identity.py PORT --len 700 --chunks 256,129,300`: first-token top-5 logits, first token and 8 greedy tokens IDENTICAL for one pass and every chunking. Repeat at `--len 2047` (prompt up to `--ctx`) and with `--ctx 8192` for a 6000-token prompt.
2. **IQ engine, tolerance and identity** (`xenithium-ds41-1214-iq`): `python3 -I tests/ds41_chunk_identity.py PORT --iq-tolerance --len 2000`: XMX prefill vs per-row prefill (`iq_prefill:false`): same first token, top-5 within 2%, report how many greedy tokens agree; chunked XMX vs one-pass XMX must be IDENTICAL.
3. `tests/ds41_iq_xmx_test.cpp` (device test of the XMX GEMM / grouped MoE, one free card, needs an audit APPROVE): prints rel L2 vs the host reference (<= 2e-3) and tok/s per layer; scratch of the prefill kernel (about 0.7 GiB per card at 2048 rows) must still fit the 30 GiB per-card plan.
4. Prefill speed at 2K / 16K / 128K prompts (time to first token) for the speed table.

## C. Not in this release (do not claim)
Long context (8 x 1M), more than one request at a time through the API, drafting through the OpenAI API (the engine's own API has it), structured output / logprobs for DeepSeek.
