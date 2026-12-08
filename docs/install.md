# One-command install

<sub>Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).</sub>

`scripts/install.sh` takes an Ubuntu 26.04 machine with 1 or more Intel Arc Pro B70 / B65 cards (32 GB) to a served **Qwen3.8-Flash-Next** (`--model qwen38`, 4-card preset with PCIe root-complex safety checks) or **Qwen4-35B-A3B** (`--model qwen4`, on B-Line branches that include `qwen4_moe`) behind an OpenAI API, in one command. It calls the scripts in `scripts/b70/` and adds nothing of its own to the engine.

**Credit:** B-Line is an unofficial modified copy of Niluthon's Xenithium (Apache-2.0). Qwen3.8-Flash-Next and Qwen4-35B-A3B are Qwen's. Intel's W4A16 checkpoint is [Intel/Qwen3.8-Flash-Next-W4A16-AutoRound](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) (181.2 GB, Qwen community licence `qwen-community-1.0`). Speculative decoding uses third-party DFlash 2 drafters (Qwen3.8: by Inco AI, Apache-2.0; never re-hosted by B-Line — the installer downloads directly from Hugging Face to your disk).

**Status:**
- **`--model qwen38`:** Verified on host with 306 fake-machine installer tests (`tests/install/test-install.sh`, including 4-card same-RC, cross-RC `host`/`topo`/`peer` refusal, `lspci -Dtv` fallback, unknown topology, 8-card 2x4 & interleaved `--pci` tips, 2-card/1-card RAM modes, and end-to-end download/serve/uninstall flows) plus 36 router tests (`tests/install/test-router.py`). Checkpoint and drafter are pinned to 40-hex commits with sha256 lists; the real-card release gate (8 Dec 2026, 4 cards, one root complex) passed output-exactness, 16 and 64 users, and the install check (see docs/qwen38.md).
- **`--model qwen4`:** Run end-to-end on two Arc Pro B70 cards (5 Dec 2026) on the Qwen4 branch; note that the `q38-release` branch serves Qwen3.8-Flash-Next (`qwen4_exp`) only and reminds you to pass `--model qwen38` if `--model` is omitted.

```bash
git clone https://github.com/nxtlvlyt/b-line && cd b-line
scripts/install.sh --model qwen38 --dry-run     # shows every step and PCIe topology; changes nothing
scripts/install.sh --model qwen38               # asks before each download and each sudo step
```

Run it as your own user, not with `sudo`: it asks for `sudo` itself for the few steps that need root, and refuses to run as root.

## Qwen3.8-Flash-Next (`--model qwen38`)

Full hardware, PCIe topology, expected speeds, settings, and model-download plan: [docs/qwen38.md](qwen38.md).

- **Default layout:** 4 cards per copy (`--copies-of 4`, `XEN_SLOTS=64`, all 58.03 GiB of experts in VRAM) whenever 4 or more 32 GB cards are selected; automatically chooses 2-card (`--copies-of 2`, 16 slots, cold experts in RAM) on 2–3 cards or 1-card (`--copies-of 1`, 4 slots, cold experts in RAM) on 1 card. On 5–7 cards with `--copies-of 4`, leftover cards stay unused rather than mixing a full-VRAM 4-card copy with slower RAM-expert copies behind one router.
- **PCIe root-complex safety check:** Before installing or serving any multi-card Qwen3.8 copy, the installer runs `scripts/b70/check-pcie-topo.py` (Linux sysfs `pciDDDD:BB` matching `src/util/transport.cpp`, with `lspci -Dtv` fallback):
  - **All cards in one root complex:** selects direct P2P (`XEN_P2P_MODE=peer`) for full ~250 (1 user, busy box) / 746 / 935 tok/s speed.
  - **Cards split across multiple root complexes (or unknown topology):** with default `--p2p auto`, prints a clear warning and **automatically switches to host-staged mode (`XEN_P2P_MODE=host`)** so cards never issue cross-RC peer BAR writes that can trigger AMD EPYC Data Fabric sync floods / hard resets. If 4 cards on a larger machine share one root complex, it prints the exact `--pci ...` command to select them.
  - **Explicit `--p2p peer` across root complexes:** refused (STOP) unless you also pass `--unsafe-cross-rc`.
  - **Resident PLE in host-staged mode:** when `XEN_P2P_MODE != peer` and at least 96 GiB free RAM per copy is available, the installer automatically enables `XEN_PLE_RESIDENT=1` (as recommended by [docs/transport.md](transport.md)).
- **Model-download plan:**
  - **Phase 1 (now):** Downloads `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (181.2 GB) into `<target>.part`, validates its structure and checks every large file against the pinned sha256 list `scripts/data/qwen38-model.sha256`, and renames atomically into place. No local bake needed (step 5 skips straight to optional card clocks). Downloads the third-party DFlash 2 drafter directly from Hugging Face (never re-hosted; `--no-drafter` skips it).
  - **Phase 2 (later):** B-Line's own symmetric int4 checkpoint (generic calibration data only) after quality checks pass.
- **RAM and disk:** Minimum free host RAM per copy: **32 GiB** (TP4, or >= 96 GiB for `XEN_PLE_RESIDENT=1` in host-staged mode), **48 GiB** (TP2), **64 GiB** (TP1). Disk: ~169 GiB (181.2 GB) for the Intel AutoRound checkpoint + ~1 GiB for the drafter + 5 GiB margin.

## The steps

Each step prints one status line, is safe to run again, and is remembered in `~/.local/share/bline/state`. If a step fails, fix the line marked `STOP` and run the same command again: finished steps are skipped.

| # | Step | What it does | Needs |
|---|---|---|---|
| 1 | checks | OS, kernel (7.0 or newer, `xe` driver), cards (by PCI id: B70 `e223`, B65 `e222`; a 24 GB B60 is named and not used; `--pci` picks exact ones), slot link at the root port, access to `/dev/dri/renderD*`, RAM, disk, Docker/host check, free cards (render-node holder check), other GPU programs (`--share-host`), free ports, and (for `--model qwen38`) **PCIe root-complex topology** via `check-pcie-topo.py`. | nothing changed |
| 2 | runtime | Intel compute-runtime `26.44.40734.8` + IGC `2.43.9` + gmmlib `22.10.2` unpacked into `~/neo-26.44.40734.8` by `scripts/b70/get-neo-26.44.sh` (sha256 checked, not installed system-wide). Compile tools (`git`, `cmake`, `ninja`, `g++`). Level Zero loader: system `libze1` + `libze-dev`, else built from source into `~/ze-loader-1.34.0` (`build-ze-loader.sh`). Intel oneAPI 2026.2 + oneDNN 3.13 (found automatically, via `XEN_ONEAPI` / `ONEAPI_ROOT`, or `XEN_DNNL_ROOT`; if missing, explains Intel's official apt route and offers `scripts/install-deps.sh`). | downloads (asked); sudo only for oneAPI or build tools (asked) |
| 3 | build | `scripts/b70/build.sh --test`: compiles with oneAPI 2026.2 and runs CPU host tests (`ctest -L host`). Log in `~/.local/share/bline/logs/build.log`. | 10–20 minutes |
| 4 | model | Finds model and drafter files by content (`--model-dir`), else downloads via `hf` (resumable, sha256 verified against the pinned list in `scripts/data/`, atomic `.part` rename). For `--model qwen38`: `Intel/Qwen3.8-Flash-Next-W4A16-AutoRound` (181.2 GB) + third-party DFlash 2 drafter (~1 GB, skipped with `--no-drafter`). | downloads (asked); `hf` (`pipx install huggingface_hub`, no sudo) |
| 5 | bake / clocks | Skipped for `--model qwen38` (Intel AutoRound int4 runs directly without local baking). Offers to apply the optional card clock (`min_freq = rp0_freq`) and PCIe ASPM `performance` settings only to the cards in use (root, non-permanent; old values saved once for `--uninstall`). | sudo only for clocks (asked) |
| 6 | serve | Creates API key file (`~/.local/share/bline/api-key`, mode 600, never printed), matches PCI cards to Level Zero indices via `xenithium-probe devices` (checking direct peer access when `XEN_P2P_MODE != host`), writes `$BLINE_HOME/layout`, starts copies via `scripts/bline-ctl.sh`, and waits for `/health`. Idempotent if already serving the same healthy layout. | |
| 7 | router + smoke test | With more than one copy, starts `scripts/bline-router.py` (with `--max-inflight $SLOTS`). Sends one test completion using the key file, verifies a keyless `/v1/models` call gets `401`, and prints URL, key path, and `bline-ctl.sh` commands. | |

## Flags

| Flag | Meaning |
|---|---|
| `--model qwen4\|qwen38` | Model to install: `qwen38` (Qwen3.8-Flash-Next, 4-card preset) or `qwen4` (Qwen4-35B-A3B, default on branches with `qwen4_moe`). |
| `--dry-run` | Print every action and PCIe topology check; change nothing. |
| `--yes` | Answer yes to downloads and disk prompts; never covers `sudo`. |
| `--sudo` | Allow root steps (build tools, oneAPI via `install-deps.sh`, card clocks) without asking each time. |
| `--cards N` | Use the first `N` cards found (default all, at most 8; up to 16 if requested, unmeasured). |
| `--pci LIST` | Use exactly these cards by PCI address, in this order (`--pci 83:00.0,84:00.0,85:00.0,86:00.0`). Instead of `--cards`. |
| `--copies-of 1\|2\|4` | Cards per server copy. `qwen38`: `4` (default with >= 4 cards), `2` (cold experts in RAM), or `1` (cold experts in RAM). `qwen4`: `2` or `1`. |
| `--p2p MODE` | (`qwen38`) Inter-card transport: `auto` (default: `peer` on one root complex, `host` across root complexes or unknown), `peer`, `host`, or `topo`. |
| `--unsafe-cross-rc` | (`qwen38`) Override the refusal of `--p2p peer` across multiple PCIe root complexes (reset risk). |
| `--slots N` | (`qwen38`) Concurrent request slots per copy (default `64` on 4 cards, `16` on 2, `4` on 1; capped at 16 on < 4 cards). |
| `--no-drafter` | (`qwen38`) Skip downloading the third-party DFlash 2 drafter and serve the main checkpoint alone. |
| `--bits 4\|8` | (`qwen4` only) 4-bit or 8-bit experts. Refused for `--model qwen38`. |
| `--from-source` | (`qwen4` only) Download Qwen4 BF16 and bake locally instead of pre-baked download. |
| `--model-dir PATH` | Reuse model / drafter files already on disk (repeatable; scanned by `config.json` + shard content; strictly read-only, never modified or deleted). Rejects a 2048-hidden Qwen4 drafter when installing `qwen38` and vice versa. |
| `--models-dir PATH` | Where downloads go (`qwen38`: `PATH/qwen38-w4a16-intel` and `PATH/qwen38-flash-next-dflash2`; default under `~/models/`). |
| `--port N` | Public port (default `8000`; with multiple copies, backends use `N+1`, `N+2`, ...). |
| `--host ADDR` | IPv4 listen address (default `127.0.0.1`; `0.0.0.0` exposes on network with API key required). |
| `--share-host` | Run alongside other GPU programs using *other* cards on the same host (`XEN_OTHER_SERVER_OK=1` + render-node guard). |
| `--no-serve` | Stop after step 5 (checks, driver, build, model); starts nothing. |
| `--force` | Re-run driver and build steps. |
| `--uninstall` | Stop servers and remove only what this installer added; model files stay unless `--purge-models`. |
| `--purge-models` | With `--uninstall`: also delete model files downloaded or baked by this installer (never touches `--model-dir` files). |

Environment variables: `BLINE_HOME` (state, key, logs, spill; default `~/.local/share/bline`), `NEO_DIR`, `ZE_LOADER_DIR`, `XEN_ONEAPI` / `ONEAPI_ROOT`, `XEN_DNNL_ROOT` (saved in `layout` so `bline-ctl.sh` keeps them across shells), `JOBS` (parallel build jobs), `BLINE_SPILL_GIB` (KV spill cap per copy in GiB, or `off`).

## Card layouts (`--model qwen38`)

| Cards | Default (`--copies-of 4` on >= 4) | 1 user (tok/s) | 16 users/copy (tok/s) | 64 users/copy (tok/s) | Notes |
|---:|---|---:|---:|---:|---|
| 1 | 1 x TP1 (4 slots) | ~88.4 *(community ref)* | — | — | ~40 GiB experts in RAM (`XEN_MOE_CPU=auto`), >= 64 GiB RAM |
| 2 | 1 x TP2 (16 slots) | ~145 *(upstream easy ref)* | ~214 *(upstream easy ref)* | — | ~15–16 GiB experts in RAM (`XEN_MOE_CPU=auto`), >= 48 GiB RAM |
| 4 (one RC) | 1 x TP4 (64 slots, `peer`) | **~250** *(1 user, normal answers, busy box, 8 Dec; 298 quiet, earlier build, 7 Dec)* | **746** *(16 users, 8 Dec)* | **935** *(64 users, 8 Dec)* | All 58 GiB experts in VRAM; no router |
| 4 (cross RC) | 1 x TP4 (64 slots, `host`) | *pending card run* | *pending card run* | *pending card run* | Auto-selected by PCIe check; zero peer BAR writes; `XEN_PLE_RESIDENT=1` if >= 96 GiB RAM |
| 8 (two RCs, 4 per RC) | 2 x TP4 behind router (`--max-inflight 64`) | ~250/copy (1 user, busy box) | ~1,492 *(ESTIMATE ONLY)* | ~1,870 *(ESTIMATE ONLY)* | Multi-copy throughput is **ESTIMATE ONLY, not measured** |

## Beside other servers (`--pci`, `--share-host`, `--no-serve`)

By default the installer expects the machine to itself. On a shared multi-GPU box:

```bash
scripts/install.sh --model qwen38 --pci 83:00.0,84:00.0,85:00.0,86:00.0 --share-host --no-serve
scripts/install.sh --model qwen38 --pci 83:00.0,84:00.0,85:00.0,86:00.0 --share-host
```

- `--pci` picks those exact cards in that order, probes them with `ZE_AFFINITY_MASK` first so other programs' cards are not opened, and refuses to guess Level Zero indices if `xenithium-probe` cannot report PCI addresses.
- A card whose `/dev/dri/renderD*` node is held open by another process stops the install (warned under `--no-serve`).
- With `--share-host`, `bline-ctl.sh` refuses to start or restart any copy while another program holds one of its render nodes open.

## Router (`scripts/bline-router.py`) and `bline-ctl.sh`

With a single copy (such as one 4-card Qwen3.8 server), there is no router: `xenithium-server` listens directly on `--host:--port` with `--api-key-file`. With multiple copies (e.g. 8 cards as `2 x 4`), `scripts/bline-router.py` (stdlib-only Python 3) fronts them with:

- OpenAI `/v1/*` and SSE streaming passthrough, checking the API key before reading the request body.
- Least-busy scheduling with conversation stickiness (reuses each copy's prefix cache), `--max-inflight` matched to the copy's slot count (`64` for 4-card Qwen3.8), health checks every 5 s, and automatic failover/recovery without double-sending an in-flight request.
- Logs one line per request (method, path, status, copy port, seconds) and never logs request bodies, headers, or API keys.

Manage running copies with:

```bash
scripts/bline-ctl.sh status        # supervisor, copies, router health
scripts/bline-ctl.sh stop          # SIGTERM (waits BLINE_STOP_WAIT, default 30 s)
scripts/bline-ctl.sh start
scripts/bline-ctl.sh logs [copy1|router|supervisor]
scripts/bline-ctl.sh unit          # prints an optional systemd --user unit
```

Use the API (reading the key from the file so it never appears in `ps` or shell history):

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H @<(printf 'Authorization: Bearer %s\n' "$(cat ~/.local/share/bline/api-key)") \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-flash-next-w4a16-intel","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

Overrides for all copies go in `~/.local/share/bline/copies.env` (the copies intentionally ignore the repo's `server.env`).

## What it writes, what needs root, and uninstall

- **Under `~/.local/share/bline` (`BLINE_HOME`, mode 700):** `state`, `added.list`, `paths.conf`, `layout`, `api-key` (mode 600, random, never printed), `copies.env`, `run/`, `logs/`, `spill/copyN/`, `experts/` (multi-copy), `clocks.saved`, `aspm.saved`.
- **Outside `BLINE_HOME`:** `~/neo-26.44.40734.8`, `~/ze-loader-1.34.0` (if built), the repo's `build/`, downloaded model folders, and `models/qwen38-w4a16-intel.env` (any pre-existing user copy is backed up as `.before-bline` and restored on `--uninstall`).
- **Root (`sudo`):** Only for apt build tools, oneAPI if missing (`scripts/install-deps.sh`), and optional card clocks / PCIe ASPM. Never runs as root; asks with reason each time unless `--sudo` is passed.
- **Uninstall:** `scripts/install.sh --uninstall` stops servers, removes only entries recorded in `added.list`, restores your backed-up `models/*.env` and saved card clocks/ASPM, and **keeps** downloaded models unless `--purge-models` is also passed. Never deletes `--model-dir` files or apt packages.

## Tests

```bash
tests/install/test-install.sh /tmp/bline-inst-test   # 306 checks on fake machines (no GPU, no network, no sudo)
python3 -I tests/install/test-router.py              # 36 router checks against fake backends
```
