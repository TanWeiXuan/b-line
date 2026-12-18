# Experimental NemoChonk Nano 95B A7B Preview

This build serves one text sequence on two Arc Pro B60 GPUs. It requires Linux, the Intel SYCL toolchain with OpenMP, OpenSSL development headers and a host with room for mapped weights. The mixed checkpoint is specific to Mistral revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`. The server uses the B-Line model interface, scheduler, sampler and HTTP implementation. GGUF is only a tensor container here.

## Download the mixed checkpoint

The [experimental prerelease](https://github.com/TanWeiXuan/b-line/releases/tag/nemo-nano-b60-int4-v1) includes the tokenizer, model metadata, all 40 signed INT4 stacks, the other text weights and the license. Review the [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/LICENSE.md), including section 2, before downloading or using the model. Keep LICENSE.md with copies.

**Attribution notice: 2026 - Mistral**

From the branch root, use Python 3.11+ on Linux with at least 55 GiB free on a filesystem supporting sparse files. Use a fresh directory outside the repository.

```bash
export MODEL="$HOME/models/nemo-b60-v1"
python3 scripts/nemochonk/download.py "$MODEL"
# Optional offline recheck
python3 scripts/nemochonk/download.py "$MODEL" --verify-only
```

The 53.13 GiB transfer omits 31.875 GiB of superseded expert tensors. The installer verifies each asset against a pinned SHA-256 manifest. Run the same command to resume at the last complete asset. The last step installs a sparse `base.gguf` at the offsets expected by this loader. It has holes at the omitted tensors. Use it only with this branch and the accompanying `int4/` directory. A generic GGUF loader would see zeros for those weights. Preserve sparse files when copying (for example, `cp -a --sparse=always`). The `base_sha256` config field identifies the complete source GGUF. Use the manifest for checking the installed files.

## Optional preparation from existing inputs

Skip this section when using the download.

Use a local text GGUF of exactly 58,024,733,888 bytes with the SHA-256 in `prepare.py`, the release's `tekken.json`, and the signed INT4 overlays from the mixed experiment. The preparation script needs Python 3.11+ with gguf-py. It creates symlinks, a config and an offset index. Keep the inputs in place. Re-run preparation after moving or changing an input. The loader checks the index digest plus the overlay hashes. The base content and tokenizer hashes are checked at preparation time.

* The 40-block tensor order has 32 GDP blocks and eight indexed attention blocks. Blocks 0–19 live on device 0, the rest and output head on device 1. Host expert blocks are 3, 4, 5, 7, 20, 22, 23 and 24. The embedding is host mapped.
* The remaining 20 routed blocks each have `blk.N.ffn_{up,down}_exps.weight.i4`. Each file contains 512 expert matrices in row order. Each group along the input axis contains a little-endian FP16 scale and 64 bytes of signed, two's-complement nibble pairs, low nibble first. Each file is 792 MiB. The hash list contains one tensor name without the .i4 extension followed by its SHA-256 per line. Only the exact mixed bake is accepted.
* A stock GGUF, SafeTensors directory, or Qwen bake alone cannot be used. This patch contains neither weights nor the original conversion pipeline.

```bash
python scripts/nemochonk/prepare.py --base "$BASE" --int4 "$OVERLAYS" \
  --hashes "$HASHES" --tekken "$TEKKEN" --output "$MODEL"
```

## Build and run

Run from the source root in an initialized Intel environment. Set MODEL to the directory installed above.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
  -DXENITHIUM_NEMOCHONK=ON -DXENITHIUM_BUILD_TESTS=ON
cmake --build build --target xenithium-server xenithium-nemochonk xenithium-test-nemochonk-host -j4
ctest --test-dir build -R '^nemochonk-host$' --output-on-failure
export ONEAPI_DEVICE_SELECTOR=level_zero:0,1 OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
build/xenithium-server --host 127.0.0.1 --port 19184 --served-model-name nemochonk-native \
  --model "$MODEL" --slots 1 --context 32768 --kv fp16 --drafter 0 --graphs 0 \
  --prefix-cache 0 --prefill-chunk 128 --warmup 1 --threads 8 --temperature 0
```

Add `--plan` for a host-only estimate. The device selector must expose exactly the two B60s. The runtime uses a layer split with a host copy at the boundary. Prefill pipelines chunks of up to 128 tokens through the split. Within each stage, each layer processes up to 32 prompt tokens with batched projections, ordered GDP updates and causal attention. GPU expert tiles group up to four routes to the same expert. CPU projections sort routes by expert with eight threads per active stage. Greedy selection runs on GPU 1. Sampling and explicit logit requests can still fetch the whole row. Multiple simultaneous requests, TP sharding, speculative decoding and vision remain unsupported.

* `XEN_NEMO_BATCH=1` forces one-row projections. `XEN_NEMO_SERIAL=1` disables overlap. `XEN_NEMO_HOST_PICK=1` restores host greedy selection.
* `--prefix-cache 1` enables reuse of the current slot’s common token prefix. K/V and index keys stay in place. Host snapshots save GDP state and convolution history. The smaller of 32 snapshots or the amount allowed by `--prefix-cache-gib` is used, at 30.19 MiB per snapshot. This cache is volatile.
* `XEN_NEMO_PROFILE=1` prints aggregate host wall times and CPU route counts by layer on exit. Stage times include submission and blocking. Readback includes waiting on earlier queue work. The stages overlap and the second stage can leave queued work, so these times do not add up to end-to-end latency. Treat the rankings as workload-specific.

Use `/v1/chat/completions` with `reasoning_effort` set to `low` for the diagnostics. The default is high. Allow enough output tokens for reasoning. Calls are returned to the client and are never executed by this backend.

For offline scoring, invoke `build/xenithium-nemochonk "$MODEL" 32768 JOBS OUT_DIRECTORY`. The job format is documented in `tools/nemochonk.cpp`. Use a fresh output directory. Mode 1 continues through EOS for capacity testing. Mode 2 outputs one FP32 vocabulary row per prompt token, so use short inputs. Mode 3 checks the full logit vector against single-token execution at every prompt chunk boundary, then verifies the device pick against the CPU argmax.

To check parity offline with synthetic token IDs, run the following commands.

```bash
mkdir -p results-nemo
python3 - <<'PYTHON' > results-nemo/check.jobs
for n in (2, 5, 9, 17, 28, 31, 32, 33, 63, 127, 128, 129, 2077):
    print('check' + str(n), n, 1, 3, 1, *(1000 + i % 64 for i in range(n - 1)))
PYTHON
build/xenithium-nemochonk "$MODEL" 32768 results-nemo/check.jobs results-nemo
```

## Reproduce the timing jobs

The optional fixture generator uses synthetic Python files and `mistral-common==1.13.1`. Run it with the downloaded Tekken tokenizer in a separate Python environment. The downloaded weights are sufficient for inference. The fixture generator needs no network once the dependency is installed.

```bash
mkdir -p results-timing
python3 scripts/nemochonk/bench_jobs.py "$MODEL" --long > results-timing/jobs
build/xenithium-nemochonk "$MODEL" 32768 results-timing/jobs results-timing
```

Omit `--long` to skip both lookups. The job file contains one warm-up, three 512+64 runs and one 4,096+128 run, each with fresh model state. The optional 7,680-token lookup stops at EOS. The 32,256-token lookup forces 512 output tokens to stress capacity. Grade its answer through the first EOS only. The generator contains both answer keys. Report median throughput over the three 512-token jobs, and label the longer jobs as single observations. Prefill here includes prediction of the first token. Decode counts the remaining output tokens.

For GPU diagnostics use `--graphs 1` on the server or `XEN_NEMO_GRAPHS=1` on the offline runner. The graph covers contiguous GPU-only GDP runs during decode. Host expert blocks and position-dependent indexed attention stay eager. The example uses eager execution. The graphs added no consistent throughput benefit in the initial dual-B60 test.

`XEN_NEMO_INT8=1` is a separate, quality-changing experiment. It compresses aligned BF16 projections including the output head at load time, except indexer and shared expert projections. It uses the engine's symmetric per-output-row INT8 packing with FP32 scales, BF16 activations and FP32 accumulation. The underlying model files stay unchanged. Leave it unset for the reference mixed configuration and published parity checks. The memory planner remains conservative and budgets the BF16 version.

See [dual B60 measurements, limitations and contribution ideas](RESULTS.md).
