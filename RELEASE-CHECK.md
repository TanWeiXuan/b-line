# RELEASE-CHECK: every number in README / docs, with its source

Parity (PASSED 8 Dec 2026): `internal job c324 (not published)`, run 20261208T231755Z (called PARITY).
Model upload: B-Line's own checkpoint nxtlvltech/Qwen3.8-Flash-Next-B-Line-int4 is still uploading; the installer default is Intel's pinned checkpoint, which every speed here was measured with.

Measured by us (card gate run 20261208T193623Z, 4x B70, one root complex, branch q38-release at 6fa70e0):
source `internal job c288 (not published)` (called GATE below).
Production build, quiet vs busy: c281 `RESULTS.tsv` rows `final2_exact_quiet` / `final2_exact_r2` (called C281).
HF data: `hf/Intel_Qwen3.8-Flash-Next-W4A16-AutoRound.json`, `hf/incoai_Qwen3.8-Flash-Next-DFlash2.json` (called HF-INTEL, HF-INCO), taken at the pinned revisions.

| Number / claim | Where used | Source | Status |
|---|---|---|---|
| parity: greedy 8/8 identical to production; speed within 0.5% | README, docs/qwen38.md | PARITY `internal job c324 (not published)`, run 20261208T231755Z (release sha 801e85c1b5a6 vs production q38final2 c1830b6a, ABBA, same cards) | PASSED (8 Dec 2026) |
| ~250 tok/s, 1 user, normal answers (median 250.8; production 249.7) | README, docs/qwen38.md, docs/install.md, install.sh banner, CHANGES | PARITY, 3 repeats x 12 requests, release build, 2 runs pooled; box busy (load 5-23) | measured |
| 311 tok/s, 1 user, pure writing (median 311.3; production 309.6) | README, docs/qwen38.md | PARITY, same runs | measured (box busy) |
| 288.55 tok/s default / 304.5 with bf16 wires, 1 user, quiet box, 7 Dec | README, docs/qwen38.md | C281 `RESULTS.tsv` (see also c310 HF README) | measured (production build, quiet box, earlier day) |
| 242 tok/s, 1 user, release gate (busy box) | docs/qwen38.md | GATE item 3 | measured; superseded by the parity run |
| 746 tok/s, 16 users | README, docs/qwen38.md, docs/install.md, install.sh, CHANGES | GATE item 3 | measured |
| 935 tok/s, 64 users | same | GATE item 3 | measured |
| 306 tok/s, pure writing, 1 user, release gate | docs/qwen38.md | GATE item 3 | measured; superseded by the parity run (311.3) |
| greedy output identical, 8/8 one at a time, 8/8 at once | docs/qwen38.md | GATE item 4 | measured |
| load 70 s | docs/qwen38.md | GATE items 2 and 5 | measured |
| KV pool 1,259,968 tokens at 64 slots, context 262,144 | docs/qwen38.md | GATE bench header | measured |
| ~85 tok/s (1x B70), under 150 tok/s (4 cards) other engines | README, docs/qwen38.md | community reports (upstream/Reddit), not ours | reference only |
| 353 / 757 (upstream easy bench, 4 cards, 16 slots) | docs/qwen38.md | upstream Xenithium README | reference only |
| ~145 / ~214 (2 cards), ~88.4 at 262K (1 card, 9950X) | README, docs/qwen38.md, docs/install.md | upstream easy bench and a Reddit tester | reference only, labelled "not our measurement" |
| 8-card ~1,492 / ~1,870 | docs/install.md, install.sh | 2 x 746 and 2 x 935 | ESTIMATE ONLY, labelled |
| 181.2 GB, 29 files (168.8 GiB on disk) | README, docs/qwen38.md, docs/install.md, install.sh | HF-INTEL: sum of siblings sizes 181,240,433,939 bytes | from HF API; GATE item 5 also read 181,240,433,934 bytes on disk (model files only, 5 bytes less than the API sum because the API list includes .gitattributes) |
| drafter 1.2 GB, 6 files | docs/qwen38.md, install.sh | HF-INCO: sum of siblings 1,206,437,758 bytes | from HF API |
| revisions 4c67bf68... (Intel), a22a1744... (Inco AI) | all | HF-INTEL `sha`, HF-INCO `sha` | from HF API |
| licences: qwen-community-1.0 (Intel), apache-2.0 (Inco AI) | README, docs/qwen38.md, NOTICE | HF-INTEL cardData.license_name, HF-INCO cardData.license | from HF API |
| sha256 lists: 19 + 2 entries | scripts/data/qwen38-*.sha256 | HF-INTEL / HF-INCO `lfs.sha256` | from HF API; drafter model.safetensors also matched on disk (GATE item 5) |
| model-00002 absent | scripts/data/qwen38-model.sha256 | HF-INTEL siblings; octo `model.safetensors.index.json` (read-only) names shards 00001, 00003..00017 + model_extra_tensors | not missing; no hash invented |
| 10 + 4 small files without sha256 | same | no `lfs` entry in HF JSON | marked "verify after download"; git blob ids (sha1) listed, `--revision` pin is the check |
| 14.51 GiB experts per card, 58.03 GiB experts, 24,576 experts | docs/qwen38.md | upstream docs/model math | not re-measured in this gate |
| ~6.75-9.27 GiB/card left, ~7.5-10 GiB dense+runtime | docs/qwen38.md | upstream docs | not re-measured (KV pool above is measured) |
| 2-card / 1-card VRAM, RAM, slot figures (29.02 GiB, ~73%, ~31%, 524K, 16/4 slots, 48/64 GiB) | docs/qwen38.md | `scripts/b70/serve-qwen38.sh`, upstream docs | settings = script; sizes not measured here |
| table of defaults (slots 64/16/4, context 262144, prefix cache 24/8/8, reserve 1.6/0.25, kv int8-v4 heads, vision 1/0) | docs/qwen38.md | `scripts/b70/serve-qwen38.sh` lines 84-130 | checked against the script |
| 4-card production 298 / 760 / 936 | scripts/b70/serve-qwen38.sh comment | build q38final2, 7 Dec quiet-box run | historic production figures, comment only |
| 306 installer checks, 36 router checks | docs/install.md, CHANGES.md | `tests/install/test-install.sh` (run 8 Dec 2026; timing checks flake under load, 2-5 per run on a host at load 10, a different set each time, also on HEAD) | measured |
| ESTIMATE / "not yet measured": host-staged and 2-/1-card hard bench, gate-rows128, gate-q38-wins | docs/qwen38.md, README | no measurement exists | stated as pending |
| kernel 7.0+, 26.44.40734.8, loader 1.34.0, oneAPI 2026.2, oneDNN 3.13 | docs/qwen38.md | scripts/b70/get-neo-26.44.sh, build scripts | not re-checked here |
