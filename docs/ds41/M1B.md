# ds41 M1 part B: arch module skeleton, config, host reference ops

Our port on Xenithium (Niluthon, Apache-2.0). DeepSeek reference formulas (MIT) ported by hand; nothing copied from Larry-DS / Strata or xe-serve.
Host only: no device code, no Level Zero, no SYCL queue is created by anything in this part.

## What is here
| Path | What |
|---|---|
| `include/xenithium/arch/deepseek41/{config,names,layout,ref,arch}.hpp`, `src/arch/deepseek41/*.cpp` | the module: typed config + invariants, per-layer role table, expected-tensor plan, KV / expert byte math, the `Arch` (classify, validate, budget for 6 cards, dense_plan), CPU reference ops |
| `src/model/registry.cpp` | +1 entry (`deepseek41`; matches root `model_type` deepseek_v41, `text_config.model_type` deepseek_v41_text, or arch `DeepseekV41ForCausalLM`) |
| `include/xenithium/model/dtype.hpp`, `src/model/checkpoint.cpp` | `DType::f8_e8m0` ("F8_E8M0"), appended last so no value moves |
| `src/CMakeLists.txt`, `tests/CMakeLists.txt`, `tools/CMakeLists.txt` | `deepseek41` in `XENITHIUM_ARCHS`; tests `ds41-config`, `ds41-ref`; tool `xenithium-ds41-probe` |
| `tests/host/ds41_*.cpp`, `tests/data/ds41/{config.json,golden.txt,gen_golden.py}` | the gates |
| `tools/probe/ds41.cpp` | host-only probe: `xenithium-ds41-probe MODEL_DIR [--roles 0\|1]` |

## Reference ops (`ref.hpp`, fp32 in/out, double accumulation inside)
number formats (e4m3fn, e8m0, e2m1; fp4 and fp8 row dequant), mHC (flat RMS, 24-wide mix, sigmoid pre/post, 4x4 Sinkhorn x20, hc_pre, hc_post),
rope (interleaved pairs on the last 64, both thetas, YaRN, inverse), Compressor (ratio 2 gated pooling with state, ratio 1), indexer (key, query, weights,
scores, two-level top-k: candidate blocks then top-512, ties lowest index), window rings (prefill and decode), sink attention on the shared K = V head,
grouped wo_a / wo_b, a whole attention layer (`attention_prefill`: window + compressed + indexer + candidates + shared state), router (sqrtsoftplus, bias picks,
scores weigh, normalise, x1.5), SwiGLU experts with the clamp, shared expert, Engram (primes, offsets, hash ids, gate).
Not modelled on purpose: the reference's fake-quantisation round trips (act_quant, fp4 on K/V / indexer / o). These are the fp32 targets.

## Deviations from DESIGN.md (and why)
1. `xenithium-probe ds41` is not a subcommand: `xenithium-probe` is a SYCL tool and its `main` is another worker's file. The probe is a separate host-only
   executable `xenithium-ds41-probe` (links `xenithium_model` only). It reads headers and the index; it never opens a device.
2. `gen_golden.py` is a numpy port, not a run of `ref/model.py`: torch (and tilelang) are not installed here and nothing may be installed. Written in the reference's
   tensor style (batch ops, float64) so it shares no code with the C++ loops. When torch exists, swap the bodies for calls into `ref/`.
3. Engram multipliers are an input (`engram.json`, Part A): they come from numpy's PCG64 `default_rng(10007 * layer)`, which the C++ does not reproduce.
   Primes and offsets ARE computed in C++ and checked against the config (the 24 primes per layer sum to 384006168 / 384016682).

## Not verified (open)
- numpy goldens are my reading of the reference; a real torch run is still owed. The two places most likely to differ: tie-breaking in top-k
  (torch's `topk` is unspecified on ties; ours is lowest index) and the YaRN attention factor (not in model.py, not applied here).
- Nibble order of fp4 (low first) is from the notes, not re-proved on real bytes (Part A's gate 4).
- Budget numbers are arithmetic from the design (TP4 attention / TP6 MoE), not measured; `dense_plan` is a plan for a loader that does not exist (no fp8 / e8m0 loader yet).
- Compared with Qwen4's `qsa_select`: not done (that is device code, not run). The indexer here is written from the reference.
