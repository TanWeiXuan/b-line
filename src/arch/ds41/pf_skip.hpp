// Xenithium · ds41 c793: which prompt-chunk layers the decode can never read again (XEN_DS41_PF_SKIP). Host-only header (no SYCL), shared by forward.cpp and tests/host/ds41_pf_skip.cpp.
// Our port on Xenithium (Niluthon, Apache-2.0); the architecture facts are the DeepSeek-V4.1 reference's (MIT): one compressed pool + indexer-key set per kv-source layer
// (layers 2 / 8 / 14 / 20), shared by every later layer of the same ratio; every other layer keeps only its 128-row sliding-window ring.
//
// Proof sketch (N = prompt length, W = 128 = window, ls = the last kv-source layer, layers = 40):
//  * What the decode (and the logits of the last prompt row) ever reads from the prompt: the pools + indexer keys of the kv sources (functions of those layers' INPUT rows,
//    every row), and the window rings of every layer for rows >= N - W (the next query at position N sees rows N - W + 1 .. N - 1, the last prompt row's own query rows
//    N - W .. N - 1). Nothing else is persistent (candidate carry: per call; HC / stream: per chunk; Engram: layers < ls, run in full).
//  * Layer L's output of row r is read by layer L + 1 (its input of the same row) only; its K/V row r is read by queries r .. r + W - 1 of layer L only.
//  * So the rows whose layer-L K/V is needed: need(L) = N - W for every L (the decode window), and for L < 39 also every row r with r + W - 1 >= (first row whose layer-L output
//    is needed); the first row whose layer-L output is needed is the first row whose layer-(L+1) input (= K/V and attention) is needed: first_out(L) = first_kv(L + 1).
//    first_out(layers - 1) = N - 1 (the logits), first_kv(L) = min(N - W, first_out(L) - (W - 1)).  Hence first_kv(L) >= N - W * (layers - L) (we use the W-step bound, which is
//    one row looser per layer: more rows computed, never fewer), and layers L > ls need nothing below it. Layer ls needs every row's compressor + indexer key; its own output and
//    K/V only from first_kv(ls).
//  * A chunk [pos0, pos0 + n) is run at layer L iff pos0 + n > first_kv(L) (whole chunk: rows below the bound see an unwritten ring and are never read).
#pragma once

#include <cstdint>

namespace xenithium::arch::ds41 {

enum class PfSkip { full = 0, comp_only = 1, none = 2 };

// layers: total layers of the trunk; ls: the last kv-source layer; window: the sliding window; N: prompt length; [pos0, pos0 + n): the chunk; L: the layer.
inline PfSkip pf_skip_mode(int L, int layers, int ls, int window, int64_t N, int64_t pos0, int64_t n) {
  if (N <= 0 || L < ls || pos0 + n > N) return PfSkip::full;
  const int64_t first_kv = N - static_cast<int64_t>(window) * (layers - L);
  if (pos0 + n > first_kv) return PfSkip::full;
  return L == ls ? PfSkip::comp_only : PfSkip::none;
}

}  // namespace xenithium::arch::ds41
