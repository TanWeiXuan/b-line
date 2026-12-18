// c676 IQ preview: load every routed expert of a stage's layers into VRAM (experts-iq-LXX.safetensors, raw ggml blocks) and build per-layer pointer tables.
#pragma once
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>
#include "ep4_runner.hpp"

#include "device_alloc.hpp"
#include "ds41/iqk.hpp"
#include "ds41/iqk_xmx.hpp"
#include "ds41/iq_pf_tp.hpp"  // c763: grouped MoE prefill on the TP4 slices (XEN_DS41_PF_MOE=1)
#include "moe_iq.hpp"
#include <thread>
#include "iq_mr.hpp"
#include "iq_fast.hpp"       // c784: tile-repacked exact kernels (XEN_DS41_IQ_FAST=1)          // c701: expert-grouped multi-row EXACT kernels (XEN_DS41_IQ_MULTIROW=1)
#include "iq_rows_xmxt.hpp"  // c721 / c722: the tile-contiguous repack + XMX decode kernels (XEN_DS41_IQ_XMX=1)

namespace c676 {
inline uint64_t iq_file_bytes(const std::string &dir, int L) {
  char fn[64];
  std::snprintf(fn, sizeof fn, "/experts-iq-L%02d.safetensors", L);
  const int fd = ::open((dir + fn).c_str(), O_RDONLY);
  if (fd < 0) return 0;
  const off_t n = ::lseek(fd, 0, SEEK_END);
  ::close(fd);
  return static_cast<uint64_t>(n);
}
struct IqLayer {
  bool on_host = false;
  uint8_t *blob = nullptr;
  uint64_t bytes = 0;
  IqTable tab;
  // c681: the same experts as the XMX prefill kernel wants them (src/kernels/ds41/iqk_xmx.hpp): gu = gate rows then up rows of one expert back to back, formats 0 = IQ1_XS, 1 = IQ2_XXS.
  // xt_ok is false when some expert's up matrix does not directly follow its gate matrix in the file (then prefill stays on the per-row kernels).
  xenithium::kernels::ds41::IqExpertTable xt;
  bool xt_ok = false;
  int n_down_iq2 = 0, n_down_iq1 = 0;
  int n_gate_iq2 = 0;  // c794: experts whose gate/up are IQ2_XXS (iq-v2 pack); 0 = every gate/up is IQ1_XS (old pack)
};
struct IqStage {
  std::map<int, IqLayer> L;
  float *act = nullptr;
  uint16_t *part = nullptr;
  const int *cur_idx = nullptr;
  const float *cur_w = nullptr;
  bool cur_prefill = false;
  // c681: chunked prefill through the XMX grouped-MoE kernel (rows >= prefill_min): q8 rows of the layer input, scratch of the kernel
  xenithium::kernels::ds41::IqPrefillBufs *pf = nullptr;
  int8_t *xq = nullptr;
  float *xd = nullptr;
  int16_t *xg = nullptr;
  int prefill_min = 32;
  int cur_layer = -1;
  uint64_t bytes = 0;
  std::vector<void *> owned;  // device scratch/tables: release through the device allocator
  std::vector<std::pair<void *, xenithium::arch::ds41::DeviceAllocator *>> owned_by;  // expert blobs (device or pinned host)
  int layers_dev = 0, layers_host = 0;
  int n_gate_iq2 = 0;      // c794: total experts with IQ2_XXS gate/up over the loaded layers (the DPAS grouped prefill and c784 / XMX paths cannot read them)
  c722x::Tabs xtabs;       // c721: this card's grid / sign tables of the XMX decode kernels (uploaded once; set into c722x::g_tabs before a launch)
  float *lut = nullptr;    // c701 multi-row kernels: 2 x 1024 x 8 float lookup table of the IQ1_XS grid (64 KiB), built once per card
  bool fast = false;       // c784: the expert slices are in the tile-repacked layout (XEN_DS41_IQ_FAST=1): only the c784 kernels (and the c763 grouped exact ones in their _fast form) may read them
  bool tiled = false;      // c721: the expert slices are stored in the c722 tile layout (XEN_DS41_IQ_XMX=1): ONLY the c722t kernels may read them
  // c763 (XEN_DS41_PF_MOE=1, default off): TP4 calls of >= pft_min rows take the grouped DPAS MoE (sort scratch pft); cur_prefill marks such a call
  xenithium::kernels::ds41::PfTpBufs pft;
  bool pft_on = false;
  bool pft_exact = false;   // c763: this request takes the EXACT grouped kernels (iq_pf_exact.hpp, "pf" bit 8) instead of the DPAS ones
  bool cur_exact = false;
  bool pft_active = false;  // c763: this request uses it (pft_on and the request's "pf")
  int pft_min = 64;
  // c823 (XEN_DS41_PF_MOE_Q8=1, default off; needs XEN_DS41_PF_MOE=1 and XEN_DS41_IQ_FAST=0): int8 XMX grouped MoE for prompt chunks, request "pf" bit 32
  xenithium::kernels::ds41::PfTpQ8 pfq8;
  bool pfq8_on = false;      // loaded (scratch allocated)
  bool pfq8_active = false;  // this request takes it
  int pfq8_min = 256;        // c831: the int8 XMX grouped kernels only for chunks of >= this many rows (c823 bench: R=64 is 3.3x slower on Q8, R=512 1.9x faster)
  bool cur_q8 = false;       // c831: the grouped gate/up of this call took the int8 XMX kernels; the down callbacks follow it (like cur_exact / cur_prefill)
};

// c686 EP4 (XEN_DS41_EP4=1): with rank / ranks set (ranks > 1), only this card's slice of every expert is loaded: gate/up rows
// [rank * inter / ranks, (rank + 1) * inter / ranks) and down rows [rank * hidden / ranks, ...), packed compactly into the blob, and the
// tables point at those slices (the same bytes as xenithium::ep4::iq_slice would point at in the full blob). The kernels are then called
// with inter = inter / ranks and hidden = hidden / ranks. rank 0 of 1 is the whole layer (default, unchanged).
inline void iq_load_layer(xenithium::arch::ds41::DeviceAllocator &blob_a, xenithium::arch::ds41::DeviceAllocator &a, const std::string &dir, int L,
                          int n_routed, int hidden, int inter, IqStage &st, int rank = 0, int ranks = 1, bool tiled = false, bool fast = false) {
  if (fast && (ranks == 1 || tiled)) throw std::runtime_error("iq_load_layer: the c784 fast layout is for the EP4 / TP4 slices and excludes the XMX tiled layout");
  if (tiled && ranks == 1) throw std::runtime_error("iq_load_layer: the tiled layout is for the EP4 / TP4 slices (ranks > 1)");
  if (ranks < 1 || rank < 0 || rank >= ranks || inter % ranks || hidden % ranks) throw std::runtime_error("iq_load_layer: bad EP4 rank / ranks");
  char fn[64];
  std::snprintf(fn, sizeof fn, "/experts-iq-L%02d.safetensors", L);
  const std::string path = dir + fn;
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  uint64_t hn = 0;
  if (::pread(fd, &hn, 8, 0) != 8 || hn > (64ull << 20)) throw std::runtime_error("bad safetensors header " + path);
  std::string hdr(hn, ' ');
  if (::pread(fd, hdr.data(), hn, 8) != static_cast<ssize_t>(hn)) throw std::runtime_error("short header " + path);
  struct T { int64_t off = -1, len = 0, rows = 0, bpr = 0; };
  std::vector<T> g(n_routed), u(n_routed), d(n_routed);
  std::regex re("\"model\\.language_model\\.layers\\.(\\d+)\\.mlp\\.experts\\.(\\d+)\\.(gate|up|down)_proj\\.iq_blocks\":\\{\"dtype\":\"U8\",\"shape\":\\[(\\d+),(\\d+)\\],\"data_offsets\":\\[(\\d+),(\\d+)\\]\\}");
  int64_t total = 0;
  int found = 0;
  for (auto it = std::sregex_iterator(hdr.begin(), hdr.end(), re); it != std::sregex_iterator(); ++it) {
    const auto &m = *it;
    if (std::stoi(m[1]) != L) throw std::runtime_error(path + ": tensor of another layer");
    const int e = std::stoi(m[2]);
    if (e < 0 || e >= n_routed) throw std::runtime_error(path + ": expert id out of range");
    T t{std::stoll(m[6]), std::stoll(m[7]) - std::stoll(m[6]), std::stoll(m[4]), std::stoll(m[5])};
    const std::string w = m[3];
    (w == "gate" ? g : w == "up" ? u : d)[e] = t;
    total = std::max<int64_t>(total, t.off + t.len);
    ++found;
  }
  if (found != 3 * n_routed) throw std::runtime_error(path + ": expected " + std::to_string(3 * n_routed) + " expert tensors, found " + std::to_string(found));
  IqLayer lay;
  std::vector<const uint8_t *> pg(n_routed), pu(n_routed), pd(n_routed);
  std::vector<uint8_t> fm(n_routed), gm(n_routed);  // fm = down format, gm = gate/up format per expert (c794)
  const int g_bpr = hidden / 256 * iqd::kBytesIq1xs, g_iq2_bpr = hidden / 256 * iqd::kBytesIq2xxs;
  const int dn_iq2_bpr = inter / 256 * iqd::kBytesIq2xxs, dn_iq1_bpr = inter / 256 * iqd::kBytesIq1xs;
  for (int e = 0; e < n_routed; ++e) {
    // c794: gate/up are IQ1_XS or IQ2_XXS per expert (read from the tensor row size; gate and up of one expert must agree)
    if (g[e].rows != inter || u[e].rows != inter || g[e].bpr != u[e].bpr || (g[e].bpr != g_bpr && g[e].bpr != g_iq2_bpr))
      throw std::runtime_error(path + ": gate/up shape mismatch, expert " + std::to_string(e));
    gm[e] = g[e].bpr == g_iq2_bpr ? iqd::kIq2xxs : iqd::kIq1xs;
    if (gm[e] == iqd::kIq2xxs) ++lay.n_gate_iq2;
    if (d[e].rows != hidden || (d[e].bpr != dn_iq2_bpr && d[e].bpr != dn_iq1_bpr)) throw std::runtime_error(path + ": down shape mismatch, expert " + std::to_string(e));
    fm[e] = d[e].bpr == dn_iq2_bpr ? iqd::kIq2xxs : iqd::kIq1xs;
    (fm[e] == iqd::kIq2xxs ? lay.n_down_iq2 : lay.n_down_iq1)++;
  }
  if (lay.n_gate_iq2 && (fast || tiled))
    throw std::runtime_error(path + ": " + std::to_string(lay.n_gate_iq2) + " experts have IQ2_XXS gate/up (iq-v2 pack); the c784 fast and c722 XMX tiled layouts only handle IQ1_XS gate/up (set XEN_DS41_IQ_FAST=0, unset XEN_DS41_IQ_XMX)");
  auto read_at = [&](int64_t foff, uint8_t *dst, int64_t len) {
    int64_t got = 0;
    while (got < len) {
      const ssize_t r = ::pread(fd, dst + got, static_cast<size_t>(len - got), static_cast<off_t>(8 + hn + foff + got));
      if (r <= 0) throw std::runtime_error("short read " + path);
      got += r;
    }
  };
  if (ranks == 1) {
    lay.bytes = static_cast<uint64_t>(total);
    lay.blob = static_cast<uint8_t *>(blob_a.alloc(lay.bytes, 256));
    st.owned_by.push_back({lay.blob, &blob_a});
    const int64_t chunk = 512ll << 20;
    std::vector<uint8_t> buf(static_cast<size_t>(chunk));
    for (int64_t o = 0; o < total; o += chunk) {
      const int64_t n = std::min<int64_t>(chunk, total - o);
      read_at(o, buf.data(), n);
      blob_a.copy_in(lay.blob + o, buf.data(), static_cast<size_t>(n));  // 64 MiB pieces inside the SYCL allocator
    }
    for (int e = 0; e < n_routed; ++e) {
      pg[e] = lay.blob + g[e].off;
      pu[e] = lay.blob + u[e].off;
      pd[e] = lay.blob + d[e].off;
    }
  } else {  // EP4: read only this rank's slice rows of every tensor into one compact blob (1/ranks of the file bytes)
    const int nc = inter / ranks, hc = hidden / ranks;
    uint64_t slice_total = 0;
    for (int e = 0; e < n_routed; ++e)
      slice_total += static_cast<uint64_t>(nc) * static_cast<uint64_t>(g[e].bpr) * 2 + static_cast<uint64_t>(hc) * static_cast<uint64_t>(d[e].bpr);
    // c784: the repacked layout pads every down row to a multiple of 4 bytes (gate/up rows are already: hidden / 256 * 46 B)
    uint64_t fast_total = 0;
    if (fast)
      for (int e = 0; e < n_routed; ++e)
        fast_total += static_cast<uint64_t>(c784::row_pitch(iqd::kIq1xs, hidden / 256)) * nc * 2 + static_cast<uint64_t>(c784::row_pitch(fm[e], inter / 256)) * hc;
    lay.bytes = fast ? fast_total : slice_total;
    lay.blob = static_cast<uint8_t *>(blob_a.alloc(lay.bytes, 256));
    st.owned_by.push_back({lay.blob, &blob_a});
    std::vector<uint8_t> buf(static_cast<size_t>(slice_total));
    uint64_t at = 0;
    for (int e = 0; e < n_routed; ++e) {
      const int64_t gl = static_cast<int64_t>(nc) * g[e].bpr, ul = static_cast<int64_t>(nc) * u[e].bpr, dl = static_cast<int64_t>(hc) * d[e].bpr;
      pg[e] = lay.blob + at;
      read_at(g[e].off + static_cast<int64_t>(rank) * nc * g[e].bpr, buf.data() + at, gl);
      at += static_cast<uint64_t>(gl);
      pu[e] = lay.blob + at;
      read_at(u[e].off + static_cast<int64_t>(rank) * nc * u[e].bpr, buf.data() + at, ul);
      at += static_cast<uint64_t>(ul);
      pd[e] = lay.blob + at;
      read_at(d[e].off + static_cast<int64_t>(rank) * hc * d[e].bpr, buf.data() + at, dl);
      at += static_cast<uint64_t>(dl);
    }
    if (at != slice_total) throw std::runtime_error(path + ": slice size mismatch");
    if (tiled) {  // c722t: reorder every tensor's bytes into 16-column tiles on the host, BEFORE the upload (the original layout is not kept on the card)
      std::vector<uint8_t> tbuf(static_cast<size_t>(slice_total));
      const int nblk_g = hidden / 256, nblk_d = inter / 256;
      std::vector<std::thread> pool;
      const int nth = 8;
      for (int th = 0; th < nth; ++th)
        pool.emplace_back([&, th] {
          for (int e = th; e < n_routed; e += nth) {
            const uint64_t og = static_cast<uint64_t>(pg[e] - lay.blob), ou = static_cast<uint64_t>(pu[e] - lay.blob), od = static_cast<uint64_t>(pd[e] - lay.blob);
            c722t::repack_host(0, nc, nblk_g, buf.data() + og, tbuf.data() + og);
            c722t::repack_host(0, nc, nblk_g, buf.data() + ou, tbuf.data() + ou);
            c722t::repack_host(fm[e] == iqd::kIq2xxs ? 1 : 0, hc, nblk_d, buf.data() + od, tbuf.data() + od);
          }
        });
      for (auto &t : pool) t.join();
      blob_a.copy_in(lay.blob, tbuf.data(), static_cast<size_t>(slice_total));
    } else if (fast) {  // c784: regroup every row's fields tile by tile on the host, BEFORE the upload (the original layout is not kept on the card)
      std::vector<uint8_t> fbuf(static_cast<size_t>(fast_total));
      uint64_t o = 0;
      const int nblk_g = hidden / 256, nblk_d = inter / 256;
      for (int e = 0; e < n_routed; ++e) {
        const uint64_t og = static_cast<uint64_t>(pg[e] - lay.blob), ou = static_cast<uint64_t>(pu[e] - lay.blob), od = static_cast<uint64_t>(pd[e] - lay.blob);
        const uint64_t gb = static_cast<uint64_t>(c784::row_pitch(iqd::kIq1xs, nblk_g)) * nc, db = static_cast<uint64_t>(c784::row_pitch(fm[e], nblk_d)) * hc;
        c784::repack_rows(iqd::kIq1xs, buf.data() + og, fbuf.data() + o, nc, nblk_g);
        pg[e] = lay.blob + o; o += gb;
        c784::repack_rows(iqd::kIq1xs, buf.data() + ou, fbuf.data() + o, nc, nblk_g);
        pu[e] = lay.blob + o; o += gb;
        c784::repack_rows(fm[e], buf.data() + od, fbuf.data() + o, hc, nblk_d);
        pd[e] = lay.blob + o; o += db;
      }
      if (o != fast_total) throw std::runtime_error(path + ": c784 repack size mismatch");
      blob_a.copy_in(lay.blob, fbuf.data(), static_cast<size_t>(fast_total));
    } else {
      blob_a.copy_in(lay.blob, buf.data(), static_cast<size_t>(slice_total));
    }
    st.tiled = tiled;
  }
  ::close(fd);
  const uint64_t pa = static_cast<uint64_t>(n_routed) * 8;
  uint8_t *tb = static_cast<uint8_t *>(a.alloc(3 * pa + 2 * static_cast<uint64_t>(n_routed), 256));
  st.owned.push_back(tb);
  a.copy_in(tb, pg.data(), pa);
  a.copy_in(tb + pa, pu.data(), pa);
  a.copy_in(tb + 2 * pa, pd.data(), pa);
  a.copy_in(tb + 3 * pa, fm.data(), static_cast<size_t>(n_routed));
  a.copy_in(tb + 3 * pa + n_routed, gm.data(), static_cast<size_t>(n_routed));
  lay.tab.gate = reinterpret_cast<const uint8_t *const *>(tb);
  lay.tab.up = reinterpret_cast<const uint8_t *const *>(tb + pa);
  lay.tab.down = reinterpret_cast<const uint8_t *const *>(tb + 2 * pa);
  lay.tab.dfmt = tb + 3 * pa;
  lay.tab.gfmt = lay.n_gate_iq2 ? tb + 3 * pa + n_routed : nullptr;  // nullptr = all IQ1_XS: the old pack's kernels are unchanged
  if (ranks == 1) {  // c681: the prefill kernel's table (whole experts only; EP4 uses the per-row kernels)
    bool adj = true;
    for (int e = 0; e < n_routed; ++e) adj = adj && pu[e] == pg[e] + static_cast<int64_t>(g[e].rows) * g[e].bpr;
    // c794: the whole-expert XMX prefill (iq_moe_prefill) has not been checked against IQ2_XXS gate/up rows: it stays off for a pack that has them
    if (adj && lay.n_gate_iq2 == 0) {
      static_assert(iqd::kIq1xs == 0 && iqd::kIq2xxs == 1, "the XMX prefill table codes are 0 = IQ1_XS, 1 = IQ2_XXS");
      std::vector<uint8_t> gf(gm.begin(), gm.end()), df(static_cast<size_t>(n_routed));
      for (int e = 0; e < n_routed; ++e) df[static_cast<size_t>(e)] = fm[static_cast<size_t>(e)] == iqd::kIq2xxs ? 1 : 0;
      uint8_t *xb = static_cast<uint8_t *>(a.alloc(2 * pa + 2 * static_cast<uint64_t>(n_routed), 256));
      st.owned.push_back(xb);
      a.copy_in(xb, pg.data(), pa);
      a.copy_in(xb + pa, pd.data(), pa);
      a.copy_in(xb + 2 * pa, gf.data(), static_cast<size_t>(n_routed));
      a.copy_in(xb + 2 * pa + n_routed, df.data(), static_cast<size_t>(n_routed));
      lay.xt = {reinterpret_cast<const uint8_t *const *>(xb), reinterpret_cast<const uint8_t *const *>(xb + pa), xb + 2 * pa, xb + 2 * pa + n_routed};
      lay.xt_ok = true;
      st.bytes += 2 * pa + 2 * static_cast<uint64_t>(n_routed);
    }
  }
  st.bytes += lay.bytes + 3 * pa + 2 * static_cast<uint64_t>(n_routed);
  st.n_gate_iq2 += lay.n_gate_iq2;
  lay.on_host = !blob_a.host_visible() ? false : true;
  st.L[L] = lay;
}
}  // namespace c676
