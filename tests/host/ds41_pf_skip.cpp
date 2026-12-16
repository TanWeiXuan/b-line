// c793 XEN_DS41_PF_SKIP host gate (no device, no SYCL): the layer / row skipping of prompt chunks never lets a row that the decode can read depend on a row that was not computed.
// Model: node out(L, r) = layer L output of row r; kv(L, r) = layer L K/V (and compressor input) of row r. out(L, r) needs out(L-1, r) (input) and kv(L, r-W+1 .. r) (window attention);
// kv(L, r) needs out(L-1, r). Chunks run layers in order; a chunk run at layer L computes out / kv for ALL its rows, and a value is VALID iff everything it needs is valid (a chunk
// skipped at layer L leaves its rows INVALID there; a row below the first computed chunk reads an unwritten ring, also INVALID). The reader set (what the decode can ever read):
//   kv(L, r) for r >= N - W (every layer), pool inputs out(ls - 1, r) -> comp(ls, r) for EVERY row (layer ls: compressor + key from the layer-ls input), out(layers - 1, N - 1) (logits).
// Checked for many (N, chunking, layers, ls, W): every reader node is valid; and the work saved is the expected fraction.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "pf_skip.hpp"

using xenithium::arch::ds41::PfSkip;
using xenithium::arch::ds41::pf_skip_mode;

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

struct Case { int layers, ls, W; int64_t N; std::vector<int> chunks; };

// returns the number of (layer, row) computations; sets ok = every reader node valid
static int64_t run(const Case &c, bool skip, bool &ok) {
  const int64_t N = c.N;
  std::vector<std::vector<char>> in_ok(c.layers + 1, std::vector<char>(N, 0));   // in_ok[L][r]: layer L input (out of L-1) valid; in_ok[0] = embeddings: valid
  for (int64_t r = 0; r < N; ++r) in_ok[0][r] = 1;
  std::vector<std::vector<char>> kv_ok(c.layers, std::vector<char>(N, 0)), out_ok(c.layers, std::vector<char>(N, 0)), comp_ok(c.layers, std::vector<char>(N, 0));
  int64_t work = 0, pos0 = 0;
  for (int n : c.chunks) {
    for (int L = 0; L < c.layers; ++L) {
      PfSkip m = skip ? pf_skip_mode(L, c.layers, c.ls, c.W, N, pos0, n) : PfSkip::full;
      if (m == PfSkip::none) continue;
      // inputs of this layer for these rows: out(L-1) of the same chunk (valid iff that layer ran and its value was valid)
      for (int64_t r = pos0; r < pos0 + n; ++r) {
        const bool in = L == 0 ? true : out_ok[L - 1][r];
        if (m == PfSkip::comp_only) { comp_ok[L][r] = in; continue; }
        // full layer: compressor (kv owners) from the input, K/V from the input, output from the input + the window K/V rows r-W+1..r (an unwritten ring row is invalid, rows < 0 do not exist)
        comp_ok[L][r] = in;
        kv_ok[L][r] = in;
      }
      for (int64_t r = pos0; r < pos0 + n; ++r) {
        if (m == PfSkip::comp_only) continue;
        bool v = (L == 0 ? true : out_ok[L - 1][r]);
        for (int64_t j = std::max<int64_t>(0, r - c.W + 1); j <= r; ++j) v = v && kv_ok[L][j];
        out_ok[L][r] = v;
      }
      work += (m == PfSkip::full ? n : (n / 8 > 0 ? 0 : 0));  // comp-only work is a small fraction of a layer: counted as 0 here (reported separately)
    }
    pos0 += n;
  }
  ok = true;
  for (int L = 0; L < c.layers; ++L)
    for (int64_t r = std::max<int64_t>(0, N - c.W); r < N; ++r)
      if (!kv_ok[L][r]) { ok = false; }
  for (int64_t r = 0; r < N; ++r)
    if (!comp_ok[c.ls][r]) ok = false;
  for (int L = 0; L < c.ls; ++L)  // every layer below ls feeds the pool inputs: its outputs must be valid for all rows (full run)
    for (int64_t r = 0; r < N; ++r)
      if (L > 0 && !kv_ok[L][r]) ok = false;
  if (!out_ok[c.layers - 1][N - 1]) ok = false;
  return work;
}

int main() {
  std::mt19937_64 rng(793);
  int cases = 0;
  for (int it = 0; it < 400; ++it) {
    Case c;
    c.layers = 6 + static_cast<int>(rng() % 10);
    c.ls = 1 + static_cast<int>(rng() % (c.layers - 2));
    c.W = 4 + static_cast<int>(rng() % 12);
    c.N = 2 + static_cast<int64_t>(rng() % 400);
    int64_t left = c.N;
    while (left > 0) {
      int ch = 1 + static_cast<int>(rng() % 90);
      if (ch > left) ch = static_cast<int>(left);
      c.chunks.push_back(ch);
      left -= ch;
    }
    bool ok_full = false, ok_skip = false;
    const int64_t w_full = run(c, false, ok_full), w_skip = run(c, true, ok_skip);
    CHECK(ok_full, "full run invalid (model bug) case %d", it);
    CHECK(ok_skip, "skip run: a read node depends on an uncomputed row: layers %d ls %d W %d N %lld chunks %zu", c.layers, c.ls, c.W, static_cast<long long>(c.N), c.chunks.size());
    CHECK(w_skip <= w_full, "skip did more work than full");
    ++cases;
  }
  // the real shape: 40 layers, ls 20, W 128, 512-row chunks: the saved fraction at 32K / 128K / 1M
  for (int64_t N : {int64_t(32768), int64_t(131072), int64_t(1048576)}) {
    int64_t full = 0, kept = 0;
    for (int64_t pos0 = 0; pos0 < N; pos0 += 512) {
      const int n = static_cast<int>(std::min<int64_t>(512, N - pos0));
      for (int L = 0; L < 40; ++L) {
        full += n;
        const PfSkip m = pf_skip_mode(L, 40, 20, 128, N, pos0, n);
        if (m == PfSkip::full) kept += n;
      }
    }
    std::printf("N=%lld: layer-rows kept %.4f of full (layer 20 comp-only chunks counted as 0)\n", static_cast<long long>(N), static_cast<double>(kept) / static_cast<double>(full));
    CHECK(static_cast<double>(kept) / static_cast<double>(full) < (N >= 131072 ? 0.55 : 0.60), "saving too small at N=%lld", static_cast<long long>(N));
  }
  // switch off / degenerate arguments
  CHECK(pf_skip_mode(30, 40, 20, 128, 0, 0, 512) == PfSkip::full, "N=0 must be full");
  CHECK(pf_skip_mode(10, 40, 20, 128, 1000000, 0, 512) == PfSkip::full, "layers below ls always full");
  CHECK(pf_skip_mode(39, 40, 20, 128, 1000000, 0, 512) == PfSkip::none, "layer 39 of an early chunk skipped");
  CHECK(pf_skip_mode(39, 40, 20, 128, 1000, 512, 488) == PfSkip::full, "the last chunk is full");
  CHECK(pf_skip_mode(20, 40, 20, 128, 1000000, 0, 512) == PfSkip::comp_only, "layer ls of an early chunk keeps the compressor");
  std::printf("ds41_pf_skip: %d random cases, %d failures\n", cases, g_fail);
  return g_fail ? 1 : 0;
}
