// c770: one-card identity bench of the XMX tiled expert path (c722t, XEN_DS41_IQ_XMX=1) against the exact path (c701 multirow for <= 8 rows, c676 above),
// on a REAL layer: all four TP4 expert slices loaded by the server's own c676::iq_load_layer (incl. the host tile repack), real layer inputs from the
// c693 tap dump (ffn_norm bf16 rows, router picks / weights, and the server's exact routed sum), and the server's TP4 provider sequence
// (ds41_1214_iq_server.cpp set_tp4_moe: 4-row chunks, KS 20/10, down MODE 2, combine_cols) plus the forward's glue (act slice gather, fq_fp8_rows_f32_2).
// Stages compared separately: gate/up act per slice, down part per pick, combine (routing order), whole routed sum; against the exact GPU path AND a host
// emulation of the XMX arithmetic (int8 per-32 quantiser, integer dots, scales after the dot) so a kernel bug shows as GPU != emulation, and int8
// rounding shows as emulation != exact. One card, no exchange, nothing written outside the output file.
// usage: c770_xmx_identity <model dir> <taps dir> <layer> [rows csv, default 1,2,3,4,5,8,149] [row offset, default 0]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "iq_loader.hpp"
#include "forward_ops.hpp"

namespace {
namespace kd = xenithium::kernels::ds41;
namespace ops = xenithium::arch::ds41::ops;
constexpr int H = 5120, I = 2304, TOPK = 6, NR = 384, RANKS = 4, NC = I / RANKS, HC = H / RANKS;
constexpr float LIMIT = 10.f;

// every host <-> card copy goes through one pinned staging buffer in 64 MiB pieces (a 700 MB pageable memcpy faulted the copy engine on the
// first run: "Engine memory CAT error class=bcs", engine reset, 16 Dec 03:51 UTC, card 7; the server's SyclAllocator copies in pieces for this reason)
struct Done { void wait() const {} };
uint8_t *g_stage = nullptr;
constexpr size_t kPiece = 64u << 20;
Done cp(sycl::queue &q, void *dst, const void *src, size_t bytes) {
  if (!g_stage) g_stage = static_cast<uint8_t *>(sycl::malloc_host(kPiece, q));
  const bool to_dev = sycl::get_pointer_type(dst, q.get_context()) == sycl::usm::alloc::device;
  for (size_t off = 0; off < bytes; off += kPiece) {
    const size_t n = std::min(kPiece, bytes - off);
    if (to_dev) {
      std::memcpy(g_stage, static_cast<const uint8_t *>(src) + off, n);
      q.memcpy(static_cast<uint8_t *>(dst) + off, g_stage, n).wait();
    } else {
      q.memcpy(g_stage, static_cast<const uint8_t *>(src) + off, n).wait();
      std::memcpy(static_cast<uint8_t *>(dst) + off, g_stage, n);
    }
  }
  return {};
}

struct Usm final : xenithium::arch::ds41::DeviceAllocator {
  explicit Usm(sycl::queue &q) : q_(q) {}
  void *alloc(size_t bytes, size_t align) override {
    void *p = sycl::aligned_alloc_device(std::max<size_t>(align, 256), std::max<size_t>(bytes, 256), q_);
    if (!p) throw std::runtime_error("usm alloc failed");
    live += bytes;
    return p;
  }
  void release(void *p) noexcept override { sycl::free(p, q_); }
  void copy_in(void *dst, const void *src, size_t bytes) override { cp(q_, dst, src, bytes); }
  const char *name() const override { return "usm"; }
  sycl::queue &q_;
  uint64_t live = 0;
};

template <class T>
std::vector<T> read_file(const std::string &p) {
  FILE *f = std::fopen(p.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + p);
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<T> v(static_cast<size_t>(n) / sizeof(T));
  if (std::fread(v.data(), sizeof(T), v.size(), f) != v.size()) throw std::runtime_error("short read " + p);
  std::fclose(f);
  return v;
}
float bf2f(uint16_t b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 16); }

// ---- host decode: integer grid values + scales of one 32-weight unit (the same fields decode_t reads from the tiled copy) --------------------------
struct Unit { int8_t g[32]; float dl, delta; };
void unit_iq1(const uint8_t *b, int ib, Unit &u) {
  const float d = iqd::half_to_f(iqd::ld16(b));
  const uint8_t *qs = b + 2, *qh = b + 34, *sc = b + 42;
  const int nib = (sc[ib >> 1] >> (4 * (ib & 1))) & 0xf;
  u.dl = d * static_cast<float>(2 * (nib & 7) + 1);
  u.delta = (nib & 8) ? -0.125f : 0.125f;
  for (int l = 0; l < 4; ++l) {
    const uint64_t g = iqtab::iq1_xs_grid[qs[4 * ib + l] | (((qh[ib] >> (2 * l)) & 3) << 8)];
    for (int j = 0; j < 8; ++j) u.g[8 * l + j] = static_cast<int8_t>((g >> (8 * j)) & 0xff);
  }
}
void unit_iq2(const uint8_t *b, int ib, Unit &u) {
  const float d = iqd::half_to_f(iqd::ld16(b));
  const uint8_t *q = b + 2 + 8 * ib;
  const uint32_t a0 = iqd::ld32(q), a1 = iqd::ld32(q + 4);
  u.dl = (d * (static_cast<float>(a1 >> 28) + 0.5f)) * 0.25f;
  u.delta = 0.f;
  for (int l = 0; l < 4; ++l) {
    const uint64_t g = iqtab::iq2xxs_grid[(a0 >> (8 * l)) & 0xff];
    const uint8_t sg = iqtab::ksigns[(a1 >> (7 * l)) & 127];
    for (int j = 0; j < 8; ++j) { const int v = static_cast<int>((g >> (8 * j)) & 0xff); u.g[8 * l + j] = static_cast<int8_t>((sg & iqtab::kmask[j]) ? -v : v); }
  }
}
// host copies of the kernels' activation quantisers (fill_qa VAR 0..3): planes of int8 + scale + integer sum per 32-value unit
constexpr int NVAR = 4;
float rne_h(float v) { return std::nearbyint(v); }  // c823: true round-half-even (the device kernels use rnde)
float pow2b(int b) { return std::bit_cast<float>(static_cast<uint32_t>(b) << 23); }
struct QU { int q[2][32]; double d[2], s[2]; };
void quant_var(int var, const float *xs, const float *x128, QU &u) {  // xs = the unit, x128 = its 128-group (VAR 2)
  std::memset(&u, 0, sizeof u);
  float amax = 0.f;
  const float *src = var == 2 ? x128 : xs;
  for (int i = 0; i < (var == 2 ? 128 : 32); ++i) amax = std::max(amax, std::fabs(src[i]));
  float d1, inv1, d2 = 0, inv2 = 0;
  if (var == 3) {
    int eb = static_cast<int>((std::bit_cast<uint32_t>(amax) >> 23) & 0xFFu);
    eb = eb < 20 ? 20 : eb;
    d1 = pow2b(eb - 6); inv1 = pow2b(260 - eb); d2 = pow2b(eb - 13); inv2 = pow2b(267 - eb);
  } else {
    if (amax == 0.f) return;
    d1 = amax / 127.f; inv1 = 127.f / amax;
    if (var == 1) { inv2 = 254.f / d1; d2 = d1 / 254.f; }
  }
  int s1 = 0, s2 = 0;
  for (int i = 0; i < 32; ++i) {
    const int q1 = std::clamp(static_cast<int>(rne_h(xs[i] * inv1)), -127, 127);
    u.q[0][i] = q1; s1 += q1;
    if (var == 1 || var == 3) {
      const float r = xs[i] - static_cast<float>(q1) * d1;
      const int q2 = std::clamp(static_cast<int>(rne_h(r * inv2)), -127, 127);
      u.q[1][i] = q2; s2 += q2;
    }
  }
  u.d[0] = d1; u.s[0] = s1; u.d[1] = d2; u.s[1] = s2;
}
// one output element: exact (double, w = dl*(g+delta) times the float x) and the XMX arithmetic per variant (int dots, scales after)
struct Dot { double exact = 0, v[NVAR] = {0, 0, 0, 0}; };
Dot dot_row(int fmt, const uint8_t *row, int nblk, const float *x) {
  Dot r;
  for (int u = 0; u < nblk * 8; ++u) {
    Unit un;
    (fmt == 0 ? unit_iq1 : unit_iq2)(row + static_cast<int64_t>(u >> 3) * (fmt == 0 ? 46 : 66), u & 7, un);
    const float *xs = x + u * 32;
    double e = 0;
    for (int i = 0; i < 32; ++i) e += static_cast<double>(un.dl * (static_cast<float>(un.g[i]) + un.delta)) * xs[i];
    r.exact += e;
    for (int var = 0; var < NVAR; ++var) {
      QU q;
      quant_var(var, xs, x + (u / 4) * 128, q);
      for (int pl = 0; pl < 2; ++pl) {
        if (q.d[pl] == 0) continue;
        long is = 0;
        for (int i = 0; i < 32; ++i) is += static_cast<long>(un.g[i]) * q.q[pl][i];
        r.v[var] += static_cast<double>(un.dl) * q.d[pl] * (static_cast<double>(is) + static_cast<double>(un.delta) * q.s[pl]);
      }
    }
  }
  return r;
}

struct Err {
  double se = 0, sr = 0, maxabs = 0;
  long n = 0, nbig = 0;
  long first = -1;
  float fa = 0, fb = 0;
  void add(long i, float a, float b, float tol) {  // a = candidate, b = reference
    const double d = static_cast<double>(a) - b;
    se += d * d;
    sr += static_cast<double>(b) * b;
    maxabs = std::max(maxabs, std::fabs(d));
    ++n;
    if (!(std::fabs(d) <= tol)) { ++nbig; if (first < 0) { first = i; fa = a; fb = b; } }
  }
  double rel() const { return sr > 0 ? std::sqrt(se / sr) : 0; }
  void print(const char *what) const {
    std::printf("    %-34s relL2 %.3e  maxabs %.3e  n %ld  over-tol %ld", what, rel(), maxabs, n, nbig);
    if (first >= 0) std::printf("  first@%ld got %.6g want %.6g", first, fa, fb);
    std::printf("\n");
  }
};
float bf_ulp(float v) { return std::max(std::fabs(v) * (1.f / 128.f), 1e-6f); }  // 1 bf16 ulp (8 mantissa bits incl. hidden: 2^-7 relative upper bound)

struct Slice { c676::IqLayer ex, xt; std::vector<const uint8_t *> hg, hu, hd; std::vector<uint8_t> hf; };
}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 4) { std::printf("usage: %s <model dir> <taps dir> <layer> [rows csv] [row offset]\n", argv[0]); return 2; }
  const std::string model = argv[1], taps = argv[2];
  const int L = std::atoi(argv[3]);
  std::vector<int> rows_list;
  {
    std::string s = argc > 4 ? argv[4] : "1,2,3,4,5,8,149";
    for (size_t p = 0; p < s.size();) { size_t c = s.find(',', p); if (c == std::string::npos) c = s.size(); rows_list.push_back(std::atoi(s.substr(p, c - p).c_str())); p = c + 1; }
  }
  const int roff = argc > 5 ? std::atoi(argv[5]) : 0;
  sycl::queue q{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}};
  std::printf("c770 identity bench: device %s, layer %d, model %s\n", q.get_device().get_info<sycl::info::device::name>().c_str(), L, model.c_str());
  Usm alloc(q);

  // taps (c693 run B: TP4 exact build): xn = ffn_norm bf16 [T][H] (before fq), picks i32 [T][6], weights f32 [T][6], routed sum f32 [T][H]
  const std::string pre = taps + "/layers." + std::to_string(L);
  auto xn_h = read_file<uint16_t>(pre + ".ffn_norm.bin");
  auto idx_h = read_file<int32_t>(pre + ".ffn.gate_out.1.bin");
  auto w_h = read_file<float>(pre + ".ffn.gate_out.0.bin");
  auto rs_h = read_file<float>(pre + ".ffn_routed_sum.bin");
  const int T = static_cast<int>(xn_h.size() / H);
  if (idx_h.size() != static_cast<size_t>(T) * TOPK || w_h.size() != idx_h.size() || rs_h.size() != static_cast<size_t>(T) * H) { std::printf("tap sizes disagree\n"); return 2; }
  std::printf("taps: %d rows\n", T);

  // the four TP4 slices, exact layout and tiled layout, through the server's loader
  std::vector<Slice> S(RANKS);
  for (int r = 0; r < RANKS; ++r) {
    c676::IqStage se, st;
    c676::iq_load_layer(alloc, alloc, model, L, NR, H, I, se, r, RANKS, false);
    c676::iq_load_layer(alloc, alloc, model, L, NR, H, I, st, r, RANKS, true);
    std::printf("rank %d: exact + tiled slices loaded (%.2f GiB live)\n", r, alloc.live / 1073741824.0);
    S[r].ex = se.L.at(L);
    S[r].xt = st.L.at(L);
    S[r].hg.resize(NR); S[r].hu.resize(NR); S[r].hd.resize(NR); S[r].hf.resize(NR);
    cp(q, S[r].hg.data(), S[r].ex.tab.gate, NR * 8);
    cp(q, S[r].hu.data(), S[r].ex.tab.up, NR * 8);
    cp(q, S[r].hd.data(), S[r].ex.tab.down, NR * 8);
    cp(q, S[r].hf.data(), S[r].ex.tab.dfmt, NR).wait();
  }
  std::printf("loaded 4 slices x 2 layouts, %.2f GiB on the card\n", alloc.live / 1073741824.0);
  c722x::g_tabs = c722x::make_tabs(q);
  // register spill bytes per work-item of the XMX kernels this bench (and the server's default K split 20) runs; must be 0. (c722t::spill_report also
  // asks for the K-split-10 kernels, which this bench never instantiates: "No kernel found", the first v3 run aborted on it.)
  std::printf("spill bytes/item gate_up K20 / down: v0 %zu %zu | v1 %zu %zu | v2 %zu %zu | v3 %zu %zu\n",
              c722t::spill_of<c722t::XmxtGuK<256, 20, 1, 0>>(q), c722t::spill_of<c722t::XmxtDnK<256, 9, 2, 0>>(q),
              c722t::spill_of<c722t::XmxtGuK<256, 20, 1, 1>>(q), c722t::spill_of<c722t::XmxtDnK<256, 9, 2, 1>>(q),
              c722t::spill_of<c722t::XmxtGuK<256, 20, 1, 2>>(q), c722t::spill_of<c722t::XmxtDnK<256, 9, 2, 2>>(q),
              c722t::spill_of<c722t::XmxtGuK<256, 20, 1, 3>>(q), c722t::spill_of<c722t::XmxtDnK<256, 9, 2, 3>>(q));
  float *lut = sycl::malloc_device<float>(2 * 1024 * 8, q);
  c701::iq_lut_build(q, lut).wait();

  // device buffers
  const int RMAX = *std::max_element(rows_list.begin(), rows_list.end()), NPMAX = RMAX * TOPK;
  uint16_t *xn = sycl::malloc_device<uint16_t>(static_cast<size_t>(RMAX) * H, q), *xq = sycl::malloc_device<uint16_t>(static_cast<size_t>(RMAX) * H, q);
  int *idx = sycl::malloc_device<int>(NPMAX, q);
  float *w = sycl::malloc_device<float>(NPMAX, q);
  float *act_s = sycl::malloc_device<float>(static_cast<size_t>(NPMAX) * NC, q);   // one slice's gate/up output [np][nc]
  float *act_e = sycl::malloc_device<float>(static_cast<size_t>(NPMAX) * I, q);    // gathered exact act [np][inter]
  float *act_x = sycl::malloc_device<float>(static_cast<size_t>(NPMAX) * I, q);    // gathered XMX act
  uint16_t *part = sycl::malloc_device<uint16_t>(static_cast<size_t>(NPMAX) * HC, q);
  float *ys = sycl::malloc_device<float>(static_cast<size_t>(RMAX) * HC, q);
  std::vector<float> h_act_s(static_cast<size_t>(NPMAX) * NC), h_act_e(static_cast<size_t>(NPMAX) * I), h_act_x(static_cast<size_t>(NPMAX) * I), h_ys(static_cast<size_t>(RMAX) * HC);
  std::vector<uint16_t> h_part(static_cast<size_t>(NPMAX) * HC), h_xq(static_cast<size_t>(RMAX) * H);

  // ---- the server's providers (ds41_1214_iq_server.cpp set_tp4_moe), one slice at a time --------------------------------------------------------
  auto gate_up_exact = [&](const Slice &s, int R, float *act) {
    if (R <= 8 && (reinterpret_cast<uintptr_t>(xq) & 15) == 0) c701::iq_gate_up_mr<8, true>(q, R, TOPK, H, NC, LIMIT, xq, idx, w, s.ex.tab, act, lut);
    else c676::iq_gate_up(q, R, TOPK, H, NC, LIMIT, xq, idx, w, s.ex.tab, act);
  };
  auto gate_up_xmx = [&](const Slice &s, int R, float *act, int var) {
    for (int r0 = 0; r0 < R; r0 += 4) {
      const int rc = std::min(4, R - r0);
      const uint16_t *xr = xq + static_cast<int64_t>(r0) * H;
      const int *ir = idx + static_cast<int64_t>(r0) * TOPK;
      const float *wr = w + static_cast<int64_t>(r0) * TOPK;
      float *ar = act + static_cast<int64_t>(r0) * TOPK * NC;
      // the server's default since c770: K split fixed at 20 for every chunk (XEN_DS41_XMX_KS=20), so a row's bits do not depend on the batch
      c722t::gate_up_var<256, 20>(var, q, rc, TOPK, H, NC, NC, LIMIT, c722q::Xq{nullptr, nullptr, nullptr}, xr, ir, wr, s.xt.tab.gate, s.xt.tab.up, ar);
    }
  };
  auto down_exact = [&](const Slice &s, int R, const float *act, float *out) {
    if (R <= 8) c701::iq_down_mr<8, true>(q, R, TOPK, HC, I, idx, s.ex.tab, act, part, out, lut);
    else c676::iq_down(q, R, TOPK, HC, I, idx, s.ex.tab, act, part, out);
  };
  auto down_xmx = [&](const Slice &s, int R, const float *act, float *out, int var) {
    for (int r0 = 0; r0 < R; r0 += 4) {
      const int rc = std::min(4, R - r0);
      c722t::down_var<256>(var, q, rc, TOPK, HC, I, HC, idx + static_cast<int64_t>(r0) * TOPK, s.xt.tab.down, s.xt.tab.dfmt, c722q::Xq{nullptr, nullptr, nullptr},
                           act + static_cast<int64_t>(r0) * TOPK * I, part + static_cast<int64_t>(r0) * TOPK * HC);
      c722t::combine_cols(q, rc, TOPK, HC, HC, idx + static_cast<int64_t>(r0) * TOPK, part + static_cast<int64_t>(r0) * TOPK * HC, out + static_cast<int64_t>(r0) * HC);
    }
  };
  // the forward's glue: gather the slice [np][nc] into column block r of [np][inter]; then fq_fp8_rows_f32_2 on the whole act (no shared rows here)
  auto gather_slice = [&](float *full, int np, int r) {
    const float *src = act_s;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(np) * NC), [=](sycl::id<1> id) {
      const int64_t i = static_cast<int64_t>(id[0]);
      const int64_t p = i / NC, j = i % NC;
      full[p * I + static_cast<int64_t>(r) * NC + j] = src[i];
    });
  };

  std::vector<float> row0_x[NVAR + 1];  // row 0's whole-path routed sum per variant (index NVAR = exact) from the first row window: later windows must match it bit for bit
  for (int R : rows_list) {
    if (roff + R > T) { std::printf("rows %d + offset %d > taps %d: skipped\n", R, roff, T); continue; }
    const int np = R * TOPK;
    cp(q, xn, xn_h.data() + static_cast<size_t>(roff) * H, static_cast<size_t>(R) * H * 2);
    cp(q, idx, idx_h.data() + static_cast<size_t>(roff) * TOPK, np * 4);
    cp(q, w, w_h.data() + static_cast<size_t>(roff) * TOPK, np * 4).wait();
    ops::fq_fp8_rows_bf16_to(q, xn, xq, R, H).wait();
    cp(q, h_xq.data(), xq, static_cast<size_t>(R) * H * 2).wait();
    std::vector<float> xf(static_cast<size_t>(R) * H);
    for (size_t i = 0; i < xf.size(); ++i) xf[i] = bf2f(h_xq[i]);
    int uniq = 0;
    {
      std::vector<int> v(idx_h.begin() + static_cast<long>(roff) * TOPK, idx_h.begin() + static_cast<long>(roff + R) * TOPK);
      std::sort(v.begin(), v.end());
      uniq = static_cast<int>(std::unique(v.begin(), v.end()) - v.begin());
    }
    std::printf("== rows %d (tap rows %d..%d), %d unique experts, exact = %s\n", R, roff, roff + R - 1, uniq, R <= 8 ? "c701 multirow" : "c676");

    // exact path: gate/up per slice -> gathered act -> fq -> down per slice -> routed sum
    std::vector<float> y_e(static_cast<size_t>(R) * H);
    std::vector<std::vector<float>> act_e_s(RANKS);
    for (int r = 0; r < RANKS; ++r) {
      gate_up_exact(S[r], R, act_s);
      cp(q, h_act_s.data(), act_s, static_cast<size_t>(np) * NC * 4).wait();
      act_e_s[r].assign(h_act_s.begin(), h_act_s.begin() + static_cast<long>(np) * NC);
      gather_slice(act_e, np, r);
    }
    q.wait();
    cp(q, h_act_e.data(), act_e, static_cast<size_t>(np) * I * 4).wait();  // before fq (the gate/up product)
    ops::fq_fp8_rows_f32_2(q, act_e, np, nullptr, 0, I).wait();
    std::vector<float> act_e_fq(static_cast<size_t>(np) * I);
    cp(q, act_e_fq.data(), act_e, static_cast<size_t>(np) * I * 4).wait();
    std::vector<std::vector<uint16_t>> part_e(RANKS);
    for (int r = 0; r < RANKS; ++r) {
      down_exact(S[r], R, act_e, ys);
      cp(q, h_ys.data(), ys, static_cast<size_t>(R) * HC * 4);
      cp(q, h_part.data(), part, static_cast<size_t>(np) * HC * 2).wait();
      part_e[r].assign(h_part.begin(), h_part.begin() + static_cast<long>(np) * HC);
      for (int row = 0; row < R; ++row)
        for (int j = 0; j < HC; ++j) y_e[static_cast<size_t>(row) * H + r * HC + j] = h_ys[static_cast<size_t>(row) * HC + j];
    }
    {  // the exact bench path against the server's own routed sum (c693 run B)
      Err e;
      long diff = 0;
      for (int row = 0; row < R; ++row)
        for (int c = 0; c < H; ++c) {
          const float a = y_e[static_cast<size_t>(row) * H + c], b = rs_h[static_cast<size_t>(roff + row) * H + c];
          e.add(static_cast<long>(row) * H + c, a, b, 0.f);
          diff += std::bit_cast<uint32_t>(a) != std::bit_cast<uint32_t>(b);
        }
      std::printf("  exact bench vs server tap routed_sum: %ld of %ld differ in bits\n", diff, e.n);
      if (row0_x[NVAR].empty()) row0_x[NVAR].assign(y_e.begin(), y_e.begin() + H);
      else {
        long nd = 0;
        for (int c = 0; c < H; ++c) nd += std::bit_cast<uint32_t>(row0_x[NVAR][c]) != std::bit_cast<uint32_t>(y_e[c]);
        std::printf("    determinism (exact): tap row %d in this %d-row call vs the first call: %ld of %d values differ in bits\n", roff, R, nd, H);
      }
      e.print("exact bench vs tap routed_sum");
    }

    // host emulation (rows <= 4 only: ~0.6 G MACs per row): gate/up per slice element, exact (double) and XMX arithmetic (int8 per 32)
    std::vector<float> act_h_ex, act_h_em, act_h_v[NVAR];
    const bool emu = R <= 4;
    if (emu) {
      act_h_ex.assign(static_cast<size_t>(np) * I, 0.f);
      act_h_em.assign(static_cast<size_t>(np) * I, 0.f);
      for (auto &v : act_h_v) v.assign(static_cast<size_t>(np) * I, 0.f);
      for (int r = 0; r < RANKS; ++r) {
        std::vector<uint8_t> bg(static_cast<size_t>(NC) * (H / 256) * 46), bu(bg.size());
        for (int p = 0; p < np; ++p) {
          const int e = idx_h[static_cast<size_t>(roff) * TOPK + p];
          if (e < 0) continue;
          cp(q, bg.data(), S[r].hg[e], bg.size());
          cp(q, bu.data(), S[r].hu[e], bu.size()).wait();
          const float wt = w_h[static_cast<size_t>(roff) * TOPK + p];
          const float *x = xf.data() + static_cast<size_t>(p / TOPK) * H;
          for (int c = 0; c < NC; ++c) {
            const Dot g = dot_row(0, bg.data() + static_cast<size_t>(c) * (H / 256) * 46, H / 256, x);
            const Dot u = dot_row(0, bu.data() + static_cast<size_t>(c) * (H / 256) * 46, H / 256, x);
            act_h_ex[static_cast<size_t>(p) * I + r * NC + c] = kd::swiglu_clamped_ref(static_cast<float>(g.exact), static_cast<float>(u.exact), LIMIT, wt);
            for (int k = 0; k < NVAR; ++k) act_h_v[k][static_cast<size_t>(p) * I + r * NC + c] = kd::swiglu_clamped_ref(static_cast<float>(g.v[k]), static_cast<float>(u.v[k]), LIMIT, wt);
            act_h_em[static_cast<size_t>(p) * I + r * NC + c] = act_h_v[0][static_cast<size_t>(p) * I + r * NC + c];
          }
        }
      }
      Err a, b;
      for (long i = 0; i < static_cast<long>(np) * I; ++i) { a.add(i, h_act_e[i], act_h_ex[i], 2.f * bf_ulp(act_h_ex[i])); b.add(i, act_h_em[i], act_h_ex[i], 1e30f); }
      a.print("gate/up GPU exact vs host exact");
      b.print("gate/up host VAR0 emul vs host exact");
      for (int k = 1; k < NVAR; ++k) {
        Err c;
        for (long i = 0; i < static_cast<long>(np) * I; ++i) c.add(i, act_h_v[k][i], act_h_ex[i], 1e30f);
        char nm[64];
        std::snprintf(nm, sizeof nm, "gate/up host VAR%d emul vs host exact", k);
        c.print(nm);
      }
    }

    for (int var : {0, 1, 2, 3}) {
      std::printf("  -- XMX variant gu=%d dn=%d (0 int8/32, 1 two planes, 2 int8/128, 3 two planes pow2)\n", var, var);
      // gate/up
      for (int r = 0; r < RANKS; ++r) {
        gate_up_xmx(S[r], R, act_s, var);
        gather_slice(act_x, np, r);
      }
      q.wait();
      cp(q, h_act_x.data(), act_x, static_cast<size_t>(np) * I * 4).wait();
      {
        Err e, z;
        for (long i = 0; i < static_cast<long>(np) * I; ++i) e.add(i, h_act_x[i], h_act_e[i], 1e30f);
        e.print("gate/up act XMX vs GPU exact");
        if (emu) {
          for (long i = 0; i < static_cast<long>(np) * I; ++i) z.add(i, h_act_x[i], act_h_v[var][i], 2.f * bf_ulp(act_h_v[var][i]) + 1e-7f);
          z.print("gate/up act XMX vs host int8 emul");
          if (z.first >= 0) {
            const long i = z.first;
            const int p = static_cast<int>(i / I), col = static_cast<int>(i % I);
            std::printf("    first gate/up mismatch: slot %d (row %d pick %d expert %d) col %d (rank %d local %d): XMX %.7g emul %.7g exact %.7g\n", p, p / TOPK, p % TOPK,
                        idx_h[static_cast<size_t>(roff) * TOPK + p], col, col / NC, col % NC, h_act_x[i], act_h_v[var][i], act_h_ex[i]);
          }
        }
      }
      // down + combine on the EXACT act (after fq): isolates down and combine from gate/up
      std::vector<float> y_xd(static_cast<size_t>(R) * H), y_x(static_cast<size_t>(R) * H);
      Err pd, pc;
      for (int r = 0; r < RANKS; ++r) {
        down_xmx(S[r], R, act_e, ys, var);
        cp(q, h_ys.data(), ys, static_cast<size_t>(R) * HC * 4);
        cp(q, h_part.data(), part, static_cast<size_t>(np) * HC * 2).wait();
        for (int row = 0; row < R; ++row)
          for (int j = 0; j < HC; ++j) y_xd[static_cast<size_t>(row) * H + r * HC + j] = h_ys[static_cast<size_t>(row) * HC + j];
        for (long i = 0; i < static_cast<long>(np) * HC; ++i) pd.add(static_cast<long>(r) * np * HC + i, bf2f(h_part[i]), bf2f(part_e[r][i]), 1e30f);
        // combine check: the XMX combine against the same sum (ascending expert id) of the XMX parts, on the host
        for (int row = 0; row < R; ++row) {
          int ord[8];
          const int n = kd::moe_pick_order(idx_h.data() + static_cast<size_t>(roff + row) * TOPK, TOPK, ord);
          for (int j = 0; j < HC; ++j) {
            float a = 0.f;
            for (int k = 0; k < n; ++k) a += bf2f(h_part[static_cast<size_t>(row * TOPK + ord[k]) * HC + j]);
            pc.add(static_cast<long>(row) * H + r * HC + j, h_ys[static_cast<size_t>(row) * HC + j], a, 0.f);
          }
        }
      }
      pd.print("down part (exact act in) XMX vs exact");
      pc.print("combine XMX vs host sum of XMX parts");
      {
        Err e;
        for (long i = 0; i < static_cast<long>(R) * H; ++i) e.add(i, y_xd[i], y_e[i], 1e30f);
        e.print("routed sum, XMX down only");
      }
      // whole XMX path: XMX act -> fq -> XMX down -> combine
      ops::fq_fp8_rows_f32_2(q, act_x, np, nullptr, 0, I).wait();
      for (int r = 0; r < RANKS; ++r) {
        down_xmx(S[r], R, act_x, ys, var);
        cp(q, h_ys.data(), ys, static_cast<size_t>(R) * HC * 4).wait();
        for (int row = 0; row < R; ++row)
          for (int j = 0; j < HC; ++j) y_x[static_cast<size_t>(row) * H + r * HC + j] = h_ys[static_cast<size_t>(row) * HC + j];
      }
      {
        Err e, t;
        for (long i = 0; i < static_cast<long>(R) * H; ++i) { e.add(i, y_x[i], y_e[i], 1e30f); t.add(i, y_x[i], rs_h[static_cast<size_t>(roff) * H + i], 1e30f); }
        e.print("routed sum, whole XMX vs GPU exact");
        t.print("routed sum, whole XMX vs tap");
        if (row0_x[var].empty()) row0_x[var].assign(y_x.begin(), y_x.begin() + H);
        else {
          long nd = 0;
          for (int c = 0; c < H; ++c) nd += std::bit_cast<uint32_t>(row0_x[var][c]) != std::bit_cast<uint32_t>(y_x[c]);
          std::printf("    determinism: tap row %d whole-path routed sum in this %d-row call vs the first call: %ld of %d values differ in bits\n", roff, R, nd, H);
        }
      }
    }
  }
  // ---- timing: one TP4 slice (rank 0, what one card runs per layer), gate/up + gather-free down + combine, per variant vs the exact c701 path ----
  {
    std::printf("== timing, one card's slice per layer (us, median of 30 after 5 warm-up), K split 20\n");
    for (int R : rows_list) {
      if (R > 8 || roff + R > T) continue;
      const int np = R * TOPK;
      cp(q, xn, xn_h.data() + static_cast<size_t>(roff) * H, static_cast<size_t>(R) * H * 2);
      cp(q, idx, idx_h.data() + static_cast<size_t>(roff) * TOPK, np * 4);
      cp(q, w, w_h.data() + static_cast<size_t>(roff) * TOPK, np * 4).wait();
      ops::fq_fp8_rows_bf16_to(q, xn, xq, R, H).wait();
      auto time_it = [&](auto &&f) {
        std::vector<double> t;
        for (int k = 0; k < 35; ++k) {
          q.wait();
          const auto t0 = std::chrono::steady_clock::now();
          f();
          q.wait();
          if (k >= 5) t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
      };
      const double te = time_it([&] { gate_up_exact(S[0], R, act_s); down_exact(S[0], R, act_e, ys); });
      std::printf("  R=%d exact c701 %.1f us |", R, te);
      for (int var : {0, 1, 2, 3}) {
        const double tg = time_it([&] { gate_up_xmx(S[0], R, act_s, var); });
        const double td = time_it([&] { down_xmx(S[0], R, act_e, ys, var); });
        std::printf(" v%d %.1f (gu %.1f + dn %.1f) |", var, tg + td, tg, td);
      }
      std::printf("\n");
    }
  }
  std::printf("C770_BENCH_DONE\n");
  return 0;
}
