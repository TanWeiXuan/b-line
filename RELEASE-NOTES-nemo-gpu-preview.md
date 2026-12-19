# B-Line GPU preview — NemoChonk on 2 × Arc Pro B70/B60

B-Line is our modified fork of Niluthon's Xenithium. This is the **GPU preview** for the new MoE model, so nobody has to run it on a CPU: **NemoChonk-Nano-95B-A7B-Preview on a pair of Intel Arc Pro B70 (32 GB) or B60 (24 GB) cards**, served through the B-Line engine with the XMX/DPAS kernels. Muse-Glimmer is CPU-only in this preview and follows soon; DeepSeek-V4.1-Flash-1214 is unchanged.

## What runs

- All **28 expert blocks on the two cards** (14 per B70), or the 20-block mixed layout (8 blocks on the CPU).
- MXFP4 experts via DPAS int8, Gated Delta Net and MQA attention on the XMX path, router top-10, wide residual, head; **native MTP** (sidecar from the same checkpoint) and **prefix cache**.
- **Measured on our 2 × B70 pair** (one sequence; shared host): **999 tok/s prefill / 66 tok/s decode at 512 tokens** (all 28 blocks on the cards, INT8 dense); 838 / 62 at 4K; 811 / 62 at 7.7K; 762 / 59 at 32K; BF16 dense 905 / 46 at 512. Three-key lookups correct (3/3 at 7.7K and 32K).

## Try it

```bash
export MODEL="$HOME/models/nemo-b60-v1"
python3 scripts/nemochonk/download.py "$MODEL"          # pinned INT4-g128 checkpoint, 53.13 GiB
python3 scripts/nemochonk/bake_b70.py "$MODEL" "$HOME/models/nemo-b70-int4"   # all 28 blocks on 2 B70s, +12.4 GiB
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx -DXENITHIUM_NEMOCHONK=ON
cmake --build build --target xenithium-server xenithium-nemochonk -j4
export ONEAPI_DEVICE_SELECTOR=level_zero:0,1 OMP_NUM_THREADS=8
build/xenithium-server --host 127.0.0.1 --port 19184 --served-model-name nemochonk-native \
  --model "$HOME/models/nemo-b70-int4" --slots 1 --context 32768 --kv fp16 --drafter 0 --graphs 0 --temperature 0
```
Full steps, flags, tests, limits and licence notes: `docs/nemo-gpu-preview.md` and `scripts/nemochonk/README.md`. Add `--plan` for a host-only memory estimate (27.3 GiB of 31.85 GiB used at 32K, all-28).

## Not in this preview, and next steps

- **Muse-Glimmer** on the GPUs (its engine path is in progress; it is CPU-only in this preview).
- **4-card / EP4** for NemoChonk, our own 1.75-bit pack on the GPU (built and validated; 25.2 GB, one card), 1-card layouts, vision, tool parser, chat template.
- The **MTP + `XEN_NEMO_TP_HEAD`** combination was ~200x slow on our pair — leave `XEN_NEMO_TP_HEAD` unset (MTP with `int8-v4` passed the prefix test).
- Requires compute-runtime 26.44.40734.8 (the system NEO 1.14 fails allocations past ~21 GiB).
- No quality claims beyond the parity/perplexity numbers in `scripts/nemochonk/RESULTS.md` and `docs/nemo-gpu-preview.md`.

## Credits and licences

- **NemoChonk GPU implementation: TanWeiXuan's community port** (`TanWeiXuan/b-line`, branch `nemochonk-b60`, 88 commits on v1.1.3), merged with his permission. **2 × B70 measurements: deriknel** (issue #45) and our own on the octo pair. The model is **Mistral AI's** NemoChonk-Nano-95B-A7B-Preview under the **Mistral 5 Ecosystem Open-Weight License** — the licence file travels with the checkpoint; no weights are hosted here.
- **B-Line is our modified fork of Niluthon's Xenithium.** See `NOTICE`, `CHANGES.md` and `docs/nemo-gpu-preview.md`.
