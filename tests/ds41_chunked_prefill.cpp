// Xenithium · ds41 chunked prefill on the host path (job 45-ds41-host-layers, sub-6).
// One and the same 1,724-token prompt (golden pL embed/ids), layers {0,2}, layers + head, driven three ways:
//   A one pass; B the same prompt "read in 2,048-row chunks" (n < 2,048 => one 1,724-row chunk);
//   C read in 512-row chunks (512 + 512 + 512 + 188, every chunk continuing the sequence at pos0 > 0 after the first).
// PASS = every compared buffer (both layers' hc_post h and pre_mix over all 1,724 rows, the last-position logits, and
// both layers' LState ring / pool / idxk / st_kv / st_sc) is BIT-IDENTICAL between A and B/C — memcmp of the raw
// elements, no tolerance. CPU only: no SYCL, no device, same host kernels as tests/ds41_e2e.cpp.
// The chunked runs pin Opts::nsplit to the one-pass value (10 = A::kMaxSplit) so the reduction order is held fixed
// across A/B/C. The split count is per-call (nsplit = o.nsplit > 0 ? o.nsplit : min(max_t, kMaxSplit), ds41_e2e.cpp:704)
// and it is load-bearing for bit identity: measured on this prompt, one pass with nsplit=3 instead of 10 changes
// layer2 hc_post_out (18,344,318 of 35,307,520 values), pre_mix (6,378 of 6,896) and all 129,280 last-position logits;
// 512-row chunks with nsplit=3 change them the same way (evidence/nsplit_probe_run1.log). On THIS prompt nsplit=auto
// happened to land on the same grouping as 10 for every chunk, so scenario D is bit-identical too — that is an
// observation about this prompt, not a guarantee, which is why D is informational and never gates.
// Build: tests/ds41_chunked_prefill_build.sh build ; run: ... run [--data DIR] [--full]. Plain g++, never opens a device.
#define XEN_DS41_E2E_LIB 1  // ds41_e2e.cpp as a library: all host structs/kernels/driver functions, its main() compiled out
#include "ds41_e2e.cpp"

#include <filesystem>
#include <chrono>

namespace {

struct StateSnap {
  std::vector<uint16_t> ring, pool, idxk;
  std::vector<float> st_kv, st_sc;
};

struct Res {
  double secs = 0;
  std::vector<float> h[2], pre[2];  // per layer: h/pre AFTER layer_forward, concatenated over chunks (all n rows)
  std::vector<float> logits;        // last position of the prompt, 1 x kV, fp32
  StateSnap st[2];
};

StateSnap snap_state(const LState &S) {
  StateSnap s;
  s.ring = S.ring; s.pool = S.pool; s.idxk = S.idxk; s.st_kv = S.st_kv; s.st_sc = S.st_sc;
  return s;
}

// chunk plan for an n-token prompt read in chunks of at most cs rows: (tokens, pos0)
std::vector<std::pair<int, int64_t>> split_at(int n, int64_t cs) {
  std::vector<std::pair<int, int64_t>> p;
  for (int64_t pos = 0; pos < n; pos += cs) p.push_back({static_cast<int>(std::min<int64_t>(cs, n - pos)), pos});
  return p;
}

// run the whole prompt through layers {0,2} + head per the plan, with fresh LState. Same driver body as the e2e pL run:
// eo from embed rows of ids[pos0..], h = eo in all kStreams streams, pre one-hot stream 0, per-layer layer_forward,
// head = hc_pre -> rmsnorm_rows -> fp32 logits of the last row (the golden pL has last-position logits).
Res run_scenario(Weights &W, const std::vector<int64_t> &ids, const std::vector<std::pair<int, int64_t>> &plan, int nsplit) {
  const auto t0 = std::chrono::steady_clock::now();
  const auto &cfg = W.store.config();
  const uint16_t *emb = static_cast<const uint16_t *>(W.embed.buf.data());
  const uint16_t *headw = static_cast<const uint16_t *>(W.head.buf.data());
  const uint16_t *normw = static_cast<const uint16_t *>(W.norm.buf.data());
  const int layers[2] = {0, 2};
  Opts o;
  o.merge_ref = true;
  o.teacher = false;
  o.glue = 1;
  o.fp4 = false;
  o.fq = true;
  o.tp = 1;
  o.nsplit = nsplit;
  o.probe_experts = true;
  LState S[2];
  Res R;
  g_sel = SelStats();
  int64_t pos0 = 0;
  for (size_t ci = 0; ci < plan.size(); ++ci) {
    const int n = plan[ci].first;
    std::vector<float> eo(static_cast<size_t>(n) * kH);
    for (int t = 0; t < n; ++t)
      for (int i = 0; i < kH; ++i) eo[static_cast<size_t>(t) * kH + i] = A::bf16f(emb[static_cast<size_t>(ids[static_cast<size_t>(pos0 + t)]) * kH + i]);
    std::vector<float> h(static_cast<size_t>(n) * kStreams * kH);
    for (int t = 0; t < n; ++t)
      for (int s = 0; s < kStreams; ++s) std::copy(eo.begin() + static_cast<size_t>(t) * kH, eo.begin() + static_cast<size_t>(t + 1) * kH, h.begin() + (static_cast<size_t>(t) * kStreams + s) * kH);
    std::vector<float> pre(static_cast<size_t>(n) * 4, 0.f);
    for (int t = 0; t < n; ++t) pre[static_cast<size_t>(t) * 4] = 1.f;
    Run r;  // r.g = nullptr: no golden, every r.snap early-returns; the test compares chunked vs one-pass, not vs torch
    r.o = o;
    r.tag = "chunk" + std::to_string(ci);
    for (int li = 0; li < 2; ++li) {
      layer_forward(r, W, get_layer(W, layers[li]), S[li], h, pre, n, pos0);
      R.h[li].insert(R.h[li].end(), h.begin(), h.end());
      R.pre[li].insert(R.pre[li].end(), pre.begin(), pre.end());
    }
    if (ci + 1 == plan.size()) {  // head on the chunk that ends the prompt: its last row is the prompt's last row
      std::vector<float> fh;
      hc_pre(h, n, pre, 4, 0, fh);
      std::vector<float> fnorm;
      rmsnorm_rows(fh, n, kH, normw, static_cast<float>(cfg.norm_eps), fnorm);
      std::vector<float> xin(static_cast<size_t>(kH));
      std::copy(fnorm.end() - kH, fnorm.end(), xin.begin());
      gemm_rows(xin, 1, kH, headw, nullptr, kV, R.logits);
    }
    pos0 += n;
  }
  for (int li = 0; li < 2; ++li) R.st[li] = snap_state(S[li]);
  R.secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return R;
}

template <class T>
bool cmp_buf(const char *what, const std::vector<T> &a, const std::vector<T> &b) {
  if (a.size() != b.size()) {
    std::printf("    FAIL %-26s size %zu vs %zu\n", what, b.size(), a.size());
    return false;
  }
  size_t first = static_cast<size_t>(-1), nd = 0;
  for (size_t i = 0; i < a.size(); ++i)
    if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) { if (first == static_cast<size_t>(-1)) first = i; ++nd; }
  if (nd == 0) {
    std::printf("    ok   %-26s %zu values bit-identical\n", what, a.size());
    return true;
  }
  std::printf("    FAIL %-26s %zu/%zu differ, first index %zu\n", what, nd, a.size(), first);
  return false;
}

// every buffer of `r` bit-identical to `ref`
bool compare_all(const char *name, const Res &ref, const Res &r) {
  bool ok = true;
  for (int li = 0; li < 2; ++li) {
    const std::string tag = "layer" + std::to_string(li == 0 ? 0 : 2);
    ok &= cmp_buf<float>((tag + ".hc_post_out(h)").c_str(), ref.h[li], r.h[li]);
    ok &= cmp_buf<float>((tag + ".pre_mix").c_str(), ref.pre[li], r.pre[li]);
    ok &= cmp_buf<uint16_t>((tag + ".state.ring").c_str(), ref.st[li].ring, r.st[li].ring);
    ok &= cmp_buf<uint16_t>((tag + ".state.pool").c_str(), ref.st[li].pool, r.st[li].pool);
    ok &= cmp_buf<uint16_t>((tag + ".state.idxk").c_str(), ref.st[li].idxk, r.st[li].idxk);
    ok &= cmp_buf<float>((tag + ".state.st_kv").c_str(), ref.st[li].st_kv, r.st[li].st_kv);
    ok &= cmp_buf<float>((tag + ".state.st_sc").c_str(), ref.st[li].st_sc, r.st[li].st_sc);
  }
  ok &= cmp_buf<float>("head.logits[last pos]", ref.logits, r.logits);
  std::printf("  %s: %s (%.0fs)\n", name, ok ? "BIT-IDENTICAL to one pass" : "DIFFERS from one pass", r.secs);
  return ok;
}

}  // namespace

static int run(int argc, char **argv) {
  std::string data = std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/octoserver-tests/xenithium-upgrades/xen-ds41-data";
  int nsplit = 10;  // pinned in every scenario: the one-pass auto count; see the header comment
  bool full = false;  // --full adds the informational nsplit=0 run (expected to differ; shows WHY the pin is required)
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--data" && i + 1 < argc) data = argv[++i];
    else if (a == "--nsplit" && i + 1 < argc) nsplit = std::atoi(argv[++i]);
    else if (a == "--full") full = true;
    else { std::printf("usage: %s [--data DIR] [--nsplit N] [--full]\n", argv[0]); return 2; }
  }
  if (!std::filesystem::is_directory(data + "/m1")) {  // c681: octo-only data; the PC gate run skips instead of aborting
    std::printf("ds41-chunked-prefill: SKIP (no converted data at %s; pass --data DIR)\n", data.c_str());
    return 0;
  }
  std::printf("ds41-chunked-prefill: host only (no SYCL, no device), threads=%d, data=%s, nsplit=%d\n", n_threads(), data.c_str(), nsplit);
  ld::LoadOptions lo;
  lo.verify_sha = false;
  Weights W(ld::Store::open({data + "/m1", data + "/m2"}));
  W.loader = std::make_unique<ld::Loader>(W.store, W.alloc, lo);
  W.embed = W.loader->load("embed.weight");
  W.head = W.loader->load("head.weight");
  W.norm = W.loader->load("norm.weight");
  const int layers[2] = {0, 2};
  for (int L : layers) get_layer(W, L);
  St g = St::open(data + "/golden/fq1/pL/prefill.safetensors");
  const std::vector<int64_t> ids = g.i64("embed/ids");
  const int n = static_cast<int>(ids.size());
  std::printf("prompt: %d tokens (golden pL embed/ids), layers {0,2}, one pass vs 2048-row chunks vs 512-row chunks\n", n);

  Res ref = run_scenario(W, ids, split_at(n, n), nsplit);
  std::printf("  A one pass: %.0fs\n", ref.secs);
  int bad = 0;
  Res b = run_scenario(W, ids, split_at(n, 2048), nsplit);
  std::printf("  B chunks of <=2048 rows\n");
  bad += !compare_all("B(2048-row chunks)", ref, b);
  Res c = run_scenario(W, ids, split_at(n, 512), nsplit);
  std::printf("  C chunks of <=512 rows\n");
  bad += !compare_all("C(512-row chunks)", ref, c);
  if (full) {  // informational, never gates: nsplit auto per call is 6 on some chunks vs 10 on the one pass
    Res d = run_scenario(W, ids, split_at(n, 512), 0);
    std::printf("  D 512-row chunks, nsplit=auto (informational, NOT in the verdict)\n");
    (void)compare_all("D(512-row, nsplit auto)", ref, d);
  } else {
    std::printf("  D 512-row chunks with nsplit=auto skipped (--full runs it; informational, not in the verdict)\n");
  }
  std::printf("CHUNKED-PREFILL: %s (A=%s, B=%s, C=%s)\n", bad ? "FAIL" : "PASS", "one pass", bad <= 0 ? "bit-identical" : "differs", bad <= 0 ? "bit-identical" : "see above");
  return bad ? 1 : 0;
}

// c681: the data this gate reads (converted layers 0 / 2, head, golden prompt) is octo's; a machine that has other or older data SKIPs instead of aborting.
int main(int argc, char **argv) {
  try {
    return run(argc, argv);
  } catch (const std::runtime_error &e) {
    const std::string w = e.what();
    if (w.find("tensor not in") != std::string::npos || w.find("not a directory") != std::string::npos || w.find("cannot open") != std::string::npos) {
      std::printf("ds41-chunked-prefill: SKIP (data not usable here: %s)\n", w.c_str());
      return 0;
    }
    throw;
  }
}
