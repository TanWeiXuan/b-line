# ds41 M2-prep fixes (branch xen-ds41-m2-fixes, from xen-ds41-m1)

Host only, no GPU. Closes M1 findings 2, 3, 4, 6, 11 and the part A hygiene item.

| Finding | Fix | Where |
|---|---|---|
| 2 gate_temp | `Config::gate_temp` read (default 1.0); any other value is refused at validate (the router has no temperature) | config.hpp/.cpp |
| 3 rope | float32 end to end like `precompute_freqs_cis` / `apply_rotary_emb`: f32 frequencies, f32 YaRN ramp, angle = f32(pos) * f32 freq, no FMA / reassociation (pragma). **No double path kept**: at position 1,048,575 the exact-double angle is off from torch by 1.5e-2 in cos, the f32 angle by 3e-8, so torch parity needs f32 | ref_hc.cpp |
| 4 top-k ties | `topk_torch_cpu` mirrors PyTorch's CPU kernel (libstdc++ partial_sort when k*64 <= n, else nth_element + sort of first k-1). Used by router, indexer top-k, candidate blocks | topk.hpp, ref_topk.cpp, ref_moe.cpp, ref_attn.cpp |
| 6 Engram hash | products wrap as unsigned (no UB, torch int64 semantics), floor modulo; `engram_check_multipliers` (odd, > 0, max_token * mult fits int64) for load time | ref_engram.cpp, ref.hpp |
| 11 NOTICE | DeepSeek MIT notice + our-port wording appended to NOTICE | NOTICE |
| part A | converter + docs committed (they were untracked) | tools/ds41, docs/ds41 |

## Measured against real torch 2.15 CPU (tests/data/ds41/golden_torch.txt, made by gen_torch_golden.py from ref/model.py functions)
- inverse frequencies: 32 of 32 bit-identical, both variants (plain 10000, YaRN 160000).
- cos/sin of the table: max diff 3.2e-8; rotated x forward <= 2.4e-7, inverse <= 1.2e-7, 15 positions up to 1,048,575.
- top-k: 104 of 104 tied cases give torch's exact index list (sorted and unsorted, n up to 40000, k up to 512, -inf masks, all-equal rows); 64 of 64 router rows (256 experts, top 6).
- Engram hash equals torch int64 arithmetic including overflowing multipliers; guard refuses them.

## Golden change
gen_golden.py (numpy) now calls torch.topk for the three selections; only 11 arrays changed (attn A..E out/topk/cand), all else byte-identical.
The old "lowest id wins" was not what the reference does; zero-score ties are common in the indexer (relu).

## Run
    cd xen-ds41-m2-fixes-build   (cmake -G Ninja, Release, icpx; see M1B.md)
    ninja xenithium-test-ds41-fixes xenithium-test-ds41-ref xenithium-test-ds41-config
    nice -n 19 taskset -c 49-63,113-127 ./xenithium-test-ds41-{fixes,ref,config}
Regenerate goldens: ~/qwen4-ref/venv/bin/python tests/data/ds41/gen_golden.py OUT ; gen_torch_golden.py REF_DIR OUT (REF_DIR has model.py).

## Left
- Libm vs torch vector sin/cos can differ by 1 ulp on other machines; tolerances 3e-7 / 2e-6 allow it. Device kernels must use f32 angle too (same recipe).
- GPU kernels must build the rope table as f32 pos*freq (not double) to match the reference.
- Top-k tie order is only guaranteed for torch CPU + libstdc++; the GPU reference kernels (if ever compared) may order ties differently.
- Fake-quant (finding 1), FP4 nibble order, YaRN mscale, gate_temp implementation (only refused), converter tests not re-run here.
