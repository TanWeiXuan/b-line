// c829 host gate (no device, no SYCL): the step-bridge PF_SKIP x prefix-cache length rule. The c824 bridge change reads prompts with the /v1/generate
// prefill paths (PF_SKIP's layer cone included); v1.1.1's c809 prefix cache snapshots the bridge slots and resumes later prompts from them. A snapshot taken
// at position p of a prompt of length N may hold empty ring rows (the cone skipped them), so it is only safe to resume when the continuation prompt is at
// least as long as N (the single-user path's c809 PfxMark::n_src rule; RemoteStepModel::snap_continue_ok enforces it). This checks, against the real
// pf_skip_mode model, that for every snapshot position and continuation length np >= N every ring row the continuation's needed queries read is computed
// at every layer, and that some np < N would read an uncomputed row (so the length condition is not free). Schedules mirror core::BatchEngine's
// pf_call_rows for the bridge (prompt chunks of 512, a prefix mark cut at a multiple of snap_align=64, a short last call).
#include <cstdint>
#include <cstdio>
#include <vector>

#include "pf_skip.hpp"

using xenithium::arch::ds41::PfSkip;
using xenithium::arch::ds41::pf_skip_mode;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

namespace {
constexpr int kLayers = 40, kLs = 20, kW = 128, kAl = 64, kChunk = 512;
struct Call { int64_t pos0, n; };

// BatchEngine::pf_call_rows from `start` (0, or a snapshot position) to prompt length N, a prefix-mark cut `cut` (-1: none): contiguous calls.
std::vector<Call> calls_for(int64_t N, int64_t start, int64_t cut) {
  std::vector<Call> out;
  for (int64_t p = start; p < N;) {
    int64_t t = N;
    if (cut > p && cut < t) t = cut;
    const int64_t c_last = (N - 1) / kChunk * kChunk;
    if (N - c_last < kAl && c_last > p && c_last < t) t = c_last;
    int64_t n = kChunk < t - p ? kChunk : t - p;
    if (const int64_t rest = t - p - n; rest > 0 && rest < kAl) n = (t - p - kAl) / kAl * kAl;
    n = n > 0 ? n : 1;
    out.push_back({p, n});
    p += n;
  }
  return out;
}

// Every row of [from, to) is computed at layer L: each call overlapping the span ran layer L in full (pf_skip_mode: a full chunk computes every row;
// comp_only / none do not). Layers before the last kv source always run in full.
bool span_computed(int64_t from, int64_t to, int64_t N, const std::vector<Call> &cs, int L) {
  if (to <= from || L < kLs) return true;
  for (const Call &c : cs) {
    if (c.pos0 + c.n <= from || c.pos0 >= to) continue;
    if (pf_skip_mode(L, kLayers, kLs, kW, N, c.pos0, c.n) != PfSkip::full) return false;
  }
  return true;
}

// The rows at layer L the continuation must be able to read: the K/V rows from the W-step bound (a row r >= np - W*(layers - L) is read by a query whose
// output is needed; the same bound pf_skip.hpp proves a fresh prompt computes). Rows below p - kW are not in the restored ring and no query at or after p
// reads them; rows >= p come from the continuation's own calls, rows in [p - kW, p) from the original prompt's calls.
bool continuation_reads_computed(int64_t N, int64_t p, int64_t np, const std::vector<Call> &orig, const std::vector<Call> &cont) {
  const int64_t ring_from = p > kW ? p - kW : 0;
  for (int L = kLs; L < kLayers; ++L) {
    const int64_t need_from = np - static_cast<int64_t>(kW) * (kLayers - L);
    if (!span_computed(need_from > ring_from ? need_from : ring_from, p, N, orig, L)) return false;
    if (!span_computed(need_from > p ? need_from : p, np, np, cont, L)) return false;
  }
  return true;
}

int64_t g_safe_checked = 0, g_safe_bad = 0, g_short_bad = 0, g_short_ok = 0;
void check(int64_t N, int64_t cut) {
  const std::vector<Call> orig = calls_for(N, 0, cut);
  for (const Call &c : orig) {
    const int64_t p = c.pos0 + c.n;
    if (p % kAl || p < kW || p > N) continue;  // only aligned call ends are snapshotted
    for (int64_t extra : {0, 1, 17, 64, 129, 400, 1000}) {  // the continuation is at least as long as the snapshot's prompt: the guard keeps it
      const int64_t np = N + extra;
      const std::vector<Call> cont = calls_for(np, p, -1);
      ++g_safe_checked;
      if (!continuation_reads_computed(N, p, np, orig, cont)) {
        ++g_safe_bad;
        std::printf("FAIL N=%lld cut=%lld snapshot=%lld continuation=%lld: a needed ring row is not computed\n", (long long)N, (long long)cut,
                    (long long)p, (long long)np);
      }
    }
    // sharper: continuations still at least as long as the restored prefix but shorter than the original prompt (the guard drops these)
    for (int64_t cand : {p, p + 1, p + 17, p + 64, p + 129, (p + N) / 2, N - 257, N - 129, N - 65, N - 40, N - 17, N - 1}) {
      if (cand < p || cand >= N) continue;
      const std::vector<Call> cont = calls_for(cand, p, -1);
      if (continuation_reads_computed(N, p, cand, orig, cont)) ++g_short_ok;
      else ++g_short_bad;
    }
  }
}
}  // namespace

int main() {
  for (int64_t N : {1000, 4096, 8192, 32000, 100000, 128000}) {
    check(N, -1);
    for (int64_t a = ((N - 127) / kAl) * kAl; a <= N - kAl; a += kAl)
      if (a >= kAl && a < N) check(N, a);
  }
  CHECK(g_safe_checked > 500, "checked %lld length-preserving continuations", (long long)g_safe_checked);
  CHECK(g_safe_bad == 0, "%lld of %lld length-preserving continuations read an uncomputed ring row", (long long)g_safe_bad, (long long)g_safe_checked);
  CHECK(g_short_bad > 0, "a continuation shorter than the snapshot's prompt never read an uncomputed row (%lld safe, %lld unsafe)", (long long)g_short_ok,
        (long long)g_short_bad);
  if (g_fail) { std::printf("FAIL: %d\n", g_fail); return 1; }
  std::printf("PASS: %lld length-preserving continuations read only computed ring rows; %lld shorter ones would read an uncomputed row (%lld safe): the\n"
              "      snapshot's source prompt length is the right guard\n",
              (long long)g_safe_checked, (long long)g_short_bad, (long long)g_short_ok);
  return 0;
}
