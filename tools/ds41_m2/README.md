# xenithium-ds41-m2: the M2 window runner (c220, branch xen-ds41-m4-m2runner)

One card, layers 0 and 2 + head of the converted DeepSeek-V4.1-Flash (xen-ds41-data m1+m2), golden prompts p0..p5, pL.
Runs Forward::run, compares every tap with the torch golden (max/mean abs, rel_l2, cosine; logits: top-1 per position, top-5 set,
greedy next token), prints a PASS/FAIL table and writes m2-report.tsv. Exit 0 only if all gated rows and all greedy tokens pass.

Files: m2_main.cpp (entry), m2_host.cpp (args, --dry-run, --selftest), m2_judge.hpp (compare + table), m2_device.cpp (the only code
that opens a Device), m2_nodevice.cpp (stub for the host-only build), build.sh.

    tools/ds41_m2/build.sh selftest     host-only build (no SYCL, no Level Zero in the binary) + synthetic self-test
    tools/ds41_m2/build.sh dry          host-only build + --dry-run --preset window
    tools/ds41_m2/build.sh sycl         compile + link the device runner (never run by the script)

GPU mode (owner OK + window only, see m2prep/WINDOW.md): export ONEAPI_DEVICE_SELECTOR=level_zero:N ZE_AFFINITY_MASK=N for the ONE card,
touch ~/octo-watch/PAUSE-DS, then  xenithium-ds41-m2 --pci 0000:8b:00.0 --jobs p0:prefill  (or --preset window; one job per process is fine).
It refuses (exit 3, no device opened) without the two env vars, without PAUSE-DS, with more than one visible device, or when the visible
device is not --pci. S0 checks local_mem_size against the attention core SLM before allocating (exit 4 if too small).
--host-tsv e2e-report.tsv adds the host run's error per op and flags ops above 3x (window rule).

Taps compared per call (16 for 2 layers): embed, per layer in_h, attn_norm, attn/out, ffn_norm, ffn/out, out_h, final hc_pre, norm, logits.
The other ~190 golden intermediates need more tap() calls in forward.cpp (not owned here).

## --experts xf4 (c220 m6, branch xen-ds41-m6-xf4)
`--experts xf4` runs DeepSeek's own fp4 experts (E2M1 + e8m0 per 32, lossless, no int4 re-round) instead of the converted w4g128 files. Needs the add-on
directory from `tools/ds41/convert.py --experts-format xf4 --only-experts --layers 0,2` (default location
`~/octoserver-tests/xenithium-upgrades/xen-ds41-data-xf4`, `--xf4-dir` to change). The Store reads m1 + m2 + that directory; the loader repacks the byte copy into the
XF4 tiles on upload, `ForwardOptions::experts` selects `MoeShape::fmt = kMoeFmtXF4` (a mismatch with the uploaded set throws). The host tag for `--host-tsv`
becomes `/C/g1/fp4/mref` (override with `--host-tag`). `--preset window3` = window2's jobs + p4:decode@fq0 with `--experts xf4`. Default stays int4.
## --fine (m6): per-op taps inside layers 0 and 2
`--fine` sets ForwardOptions::fine_taps: about 14 (layer 0) + 24 (layer 2) more taps per prefill call, each named after a golden tensor
(map: tools/ds41_golden/fine_taps.tsv, checked against the golden files by tools/ds41_golden/fine_taps_check.py). Off by default: without it the
forward copies nothing extra and launches nothing extra. Fine rows are information (ok / WARN when above host-factor x the host run of the same op,
or above --warn with no host row), never FAIL, and a tap whose golden tensor is absent or not derivable is a visible `n/a` row.
Report: m2-report.tsv gets layer, group (attn / moe / hc / head), op, seq (execution order), fine, note; the summary names `first bad op` as
"L2 attn: indexer select (top-k ids)"; the run ends with a per-op table in execution order (`== ops of <call> ==`).
The dry run with --fine adds [5b], a golden loopback: every fine tap is built from the golden tensors and judged, all rows must be exact.
Derived goldens: rope slices (rope.out, rope.out#1/#2, rope_inv.out; the kv / compressor / core ones are taken before the fp8 / fp4 round trip, so they
are n/a under fq1 and exact under fq0: window2's p0:prefill@fq0 job covers them), router score (from router_logits), routed sum (per-expert outputs
in ascending id; n/a for pL, whose golden keeps no experts), indexer ids (set compare, golden minus the window offset), router weights (by id).
