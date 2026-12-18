# Experimental NemoChonk Nano 95B A7B Preview

This build serves one text sequence on two Arc Pro B60 GPUs. It requires Linux, the Intel SYCL toolchain with OpenMP, OpenSSL development headers and a host with room for mapped weights. The mixed checkpoint is specific to Mistral revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`. The server uses the B-Line model interface, scheduler, sampler and HTTP implementation. GGUF is only a tensor container here.

## Inputs

Use a local text GGUF of exactly 58,024,733,888 bytes with the SHA-256 in `prepare.py`, the release's `tekken.json`, and the signed INT4 overlays from the mixed experiment. The preparation script needs Python 3.11+ with gguf-py. It creates symlinks, a config and an offset index. Keep the inputs in place. Re-run preparation after moving or changing an input. The loader checks the index digest plus the overlay hashes. The base content and tokenizer hashes are checked at preparation time.

* The 40-block tensor order has 32 GDP blocks and eight indexed attention blocks. Blocks 0–19 live on device 0, the rest and output head on device 1. Host expert blocks are 3, 4, 5, 7, 20, 22, 23 and 24. The embedding is host mapped.
* The remaining 20 routed blocks each have `blk.N.ffn_{up,down}_exps.weight.i4`. Each file contains 512 expert matrices in row order. Each group along the input axis contains a little-endian FP16 scale and 64 bytes of signed, two's-complement nibble pairs, low nibble first. Each file is 792 MiB. The hash list contains one tensor name without the .i4 extension followed by its SHA-256 per line. Only the exact mixed bake is accepted.
* A stock GGUF, SafeTensors directory, or Qwen bake alone cannot be used. This patch contains neither weights nor the original conversion pipeline.

## Build and run

From the source root in an initialized Intel environment, point the four input variables at the local files and directory described above.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
  -DXENITHIUM_NEMOCHONK=ON -DXENITHIUM_BUILD_TESTS=ON
cmake --build build --target xenithium-server xenithium-nemochonk xenithium-test-nemochonk-host -j4
ctest --test-dir build -R '^nemochonk-host$' --output-on-failure
python scripts/nemochonk/prepare.py --base "$BASE" --int4 "$OVERLAYS" \
  --hashes "$HASHES" --tekken "$TEKKEN" --output model
export ONEAPI_DEVICE_SELECTOR=level_zero:0,1 OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=1
build/xenithium-server --host 127.0.0.1 --port 19184 --served-model-name nemochonk-native \
  --model model --slots 1 --context 32768 --kv fp16 --drafter 0 --graphs 0 \
  --prefix-cache 0 --prefill-chunk 128 --warmup 1 --threads 8 --temperature 0
```

Add `--plan` for a host-only estimate. The device selector must expose exactly the two B60s. The runtime uses a layer split with a host copy at the boundary. Multi-token prefill overlaps adjacent tokens across the two cards. Set `XEN_NEMO_SERIAL=1` to serialize this path for comparison. Each card processes one row at a time. CPU experts use eight threads per active stage. Partial decoding, prefix snapshots, multiple requests in one batch, MTP and vision are outside this implementation.

Use `/v1/chat/completions` with `reasoning_effort` set to `low` for the diagnostics. The default is high. Allow enough output tokens for reasoning. Calls are returned to the client and are never executed by this backend.

For offline scoring, invoke `build/xenithium-nemochonk model 32768 JOBS OUT_DIRECTORY`. The job format is documented in `tools/nemochonk.cpp`. Use a fresh output directory. Mode 1 continues through EOS for capacity testing. Mode 2 outputs one FP32 vocabulary row per prompt token, so use short inputs.
