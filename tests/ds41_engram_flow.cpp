// Xenithium · ds41 host gate (c360 ds41-ready): the Engram flow of layers 1 and 14 (engram_flow.hpp, engram_rows.*, the gate maths of the device kernel).
// Host only: no SYCL, no device, no GPU. What it proves:
//   1. the default is OFF (XEN_DS41_ENGRAM) and the extra scratch is exactly eng_emb + eng_kv, only when on;
//   2. HashState gives the reference's ids: the 16 + 22 + 27 + 24 + 41 + 1724-position prompts of the golden (fixtures/engram_hash_ids.safetensors,
//      both layers), one call or in chunks / single steps, and the guards (history, token map, multipliers) throw;
//   3. dequant_row / gather_emb equal engram_host.hpp's row dequant bit for bit; a synthetic safetensors table read through FileRows / Plan::load
//      returns the right rows and refuses ids outside the table; the real engram.json parses;
//   4. step(): order upload -> wkv -> gate, guards (unbound ops, n > max_rows, history not pushed, layer without Engram);
//   5. THE GOLDEN: the flow with Ops bound to the oracle (bf16 GEMM, and the device kernel's float gate twin) reproduces the sub-2 golden for layers 1 and 14,
//      fq1 and fq0: embed bit-exact, wkv rel_l2 <= 1e-3, out rel_l2 <= max(3 x reference error, 1e-3) (the sub-3 gate); a mutated gate is caught.
// The 16/16 of sub-3 are the same numbers computed by engram_host.hpp alone; here they go through the code the device forward runs.
// Fixtures (not in git): DS41_ENGRAM_FIX (engram.json + engram_hash_ids.safetensors; default <c360>/fixtures), DS41_ENGRAM_GOLDEN (sub-3 golden dir; default
// ~/dsh-jobs/45-ds41-host-layers/subtasks/sub-3/golden). A missing fixture prints SKIP for its section and is counted; the synthetic sections always run.
// Our port on Niluthon's Xenithium (Apache-2.0); formulas from the DeepSeek-V4.1 reference (MIT).
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "arch/ds41/runtime_plan.hpp"
#include "engram_gate_math.hpp"
#include "engram_rows.hpp"
#include "xenithium/arch/deepseek41/config.hpp"
#include "xenithium/util/json.hpp"

namespace E = xenithium::ds41::engram;
namespace H = xenithium::arch::deepseek41::host;
namespace d = xenithium::arch::deepseek41;
namespace M = xenithium::ds41::engram_math;
namespace A = xenithium::ds41::attn;

namespace {
int g_pass = 0, g_fail = 0, g_skip = 0;
void check(bool ok, const std::string &what) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::printf("FAIL  %s\n", what.c_str());
  }
}
template <class F>
bool throws(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}
std::string home() { return std::getenv("HOME") ? std::getenv("HOME") : "."; }
std::vector<char> slurp(const std::string &p, bool *ok = nullptr) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) {
    if (ok) *ok = false;
    return {};
  }
  const std::streamoff n = f.tellg();
  f.seekg(0);
  std::vector<char> b(static_cast<size_t>(n));
  f.read(b.data(), n);
  if (ok) *ok = true;
  return b;
}

struct Safe {  // a safetensors file read whole: tensor name -> (dtype, shape, bytes)
  struct T {
    std::string dtype;
    std::vector<int64_t> shape;
    const char *p = nullptr;
    size_t n = 0;
  };
  std::vector<char> raw;
  std::map<std::string, T> t;
  bool load(const std::string &path) {
    bool ok = false;
    raw = slurp(path, &ok);
    if (!ok || raw.size() < 8) return false;
    uint64_t n;
    std::memcpy(&n, raw.data(), 8);
    xenithium::json::Value j;
    if (!xenithium::json::parse(std::string_view(raw.data() + 8, n), j)) return false;
    for (const auto &m : j.obj) {
      if (m.first == "__metadata__") continue;
      T x;
      x.dtype = *m.second.get_string("dtype");
      for (const auto &s : m.second.get_array("shape")->arr) x.shape.push_back(std::stoll(s.str));
      const auto &o = m.second.get_array("data_offsets")->arr;
      const size_t a = std::stoull(o[0].str), b = std::stoull(o[1].str);
      x.p = raw.data() + 8 + n + a;
      x.n = b - a;
      t[m.first] = x;
    }
    return true;
  }
};

double rel_l2_bf16(const uint16_t *a, const uint16_t *b, size_t n) {
  double sd = 0, sy = 0;
  for (size_t i = 0; i < n; ++i) {
    const double x = H::bf16_to_f32(a[i]), y = H::bf16_to_f32(b[i]);
    sd += (x - y) * (x - y);
    sy += y * y;
  }
  return std::sqrt(sd / sy);
}

// ---- 1. default off, scratch ---------------------------------------------------------------------------------------------------------------
d::Config real_cfg() {
  d::Config c;
  c.hidden = 5120;
  c.hc_mult = 4;
  c.heads = 64;
  c.head_dim = 512;
  c.vocab = 129280;
  c.n_routed = 384;
  c.topk = 6;
  c.moe_inter = 2304;
  c.engram_layers = {1, 14};
  c.engram_max_ngram = 4;
  c.engram_heads = 8;
  c.engram_head_dim = 256;
  return c;
}
void test_default_and_scratch() {
  std::printf("[switch] default off, scratch only when on\n");
  unsetenv("XEN_DS41_ENGRAM");
  check(!E::enabled(), "unset = off");
  setenv("XEN_DS41_ENGRAM", "0", 1);
  check(!E::enabled(), "'0' = off");
  setenv("XEN_DS41_ENGRAM", "1", 1);
  check(E::enabled(), "'1' = on");
  unsetenv("XEN_DS41_ENGRAM");
  const d::Config c = real_cfg();
  namespace R = xenithium::arch::ds41;
  const auto off = R::scratch_layout(c, 2048, 4096), on = R::scratch_layout(c, 2048, 4096, 4, 5, 0, true);
  check(on.size() == off.size() + 2, "engram adds exactly two scratch buffers");
  int64_t emb = 0, kv = 0;
  for (const auto &b : on) {
    if (b.name == "eng_emb") emb = b.bytes;
    if (b.name == "eng_kv") kv = b.bytes;
  }
  check(emb == 2048LL * 24 * 256 * 2, "eng_emb = rows x 24 x 256 x 2 bytes (24 MiB at 2048 rows)");
  check(kv == 2048LL * 5 * 5120 * 2, "eng_kv = rows x 5 x 5120 x 2 bytes (100 MiB at 2048 rows)");
  check(R::scratch_total(on) - R::scratch_total(off) == emb + kv, "the extra scratch is exactly those two");
  const E::Geometry g;
  check(g.cols() == 24 && g.emb() == 6144 && g.kv() == 25600 && g.row_w() == 256 && g.row_s() == 8, "geometry: 24 ids, 6144 emb, 25600 kv, 264 B rows");
  check(throws([] {
          E::Geometry b;
          b.head_dim = 100;
          b.check();
        }),
        "a head_dim that is not a multiple of the fp8 block throws");
}

// ---- 2. hash ids ---------------------------------------------------------------------------------------------------------------------------
void test_hash(const std::string &fix) {
  std::printf("[ids] HashState vs the golden hash ids\n");
  bool ok1 = false, ok2 = false;
  const std::string ej = fix + "/engram.json";
  Safe sf;
  ok2 = sf.load(fix + "/engram_hash_ids.safetensors");
  { std::ifstream f(ej); ok1 = static_cast<bool>(f); }
  if (!ok1 || !ok2) {
    std::printf("SKIP  [ids] fixtures missing in %s (engram.json, engram_hash_ids.safetensors)\n", fix.c_str());
    ++g_skip;
    return;
  }
  const E::Plan p = E::Plan::load(ej);
  check(p.layers == std::vector<int>({1, 14}) && p.primes.size() == 48 && p.multipliers.size() == 8 && p.token_map.size() == 129280 && p.pad == 2, "engram.json: layers 1 14, 48 primes, 8 multipliers, 129,280 token map, pad 2");
  check(p.rows.size() == 2 && p.rows[0] == 384006168 && p.rows[1] == 384016682, "engram.json: table rows 384,006,168 and 384,016,682");
  const E::Geometry g;
  E::HashState hs(g, p.layers, p.primes, p.multipliers, p.pad, p.token_map);
  check(hs.check_multipliers(p.compressed_vocab - 1).empty(), "multipliers are odd, positive and cannot overflow with the largest compressed id");
  const char *names[] = {"p0", "p1", "p2", "p3", "p4", "p5", "pL"};
  for (const char *nm : names) {
    const auto &ci = sf.t.at(std::string(nm) + "/compressed_ids");
    const auto &hi = sf.t.at(std::string(nm) + "/hash_ids");
    const int n = static_cast<int>(ci.shape[1]);
    const int64_t *comp = reinterpret_cast<const int64_t *>(ci.p), *want = reinterpret_cast<const int64_t *>(hi.p);  // want [n][2 layers][24]
    for (int li = 0; li < 2; ++li) {
      const int layer = p.layers[static_cast<size_t>(li)];
      // (a) one call
      hs.reset();
      hs.push_compressed(comp, n);
      std::vector<int64_t> got(static_cast<size_t>(n) * 24);
      hs.ids(layer, 0, n, got.data());
      bool same = true;
      for (int t = 0; t < n && same; ++t)
        for (int c = 0; c < 24; ++c) same &= got[static_cast<size_t>(t) * 24 + c] == want[(static_cast<size_t>(t) * 2 + li) * 24 + c];
      check(same, std::string(nm) + " layer " + std::to_string(layer) + ": " + std::to_string(n) + " positions equal the golden (one call)");
      // (b) 7-token chunks, then single steps for the last 3 (the pipeline's pattern)
      if (n >= 12) {
        hs.reset();
        std::vector<int64_t> inc;
        int pos = 0;
        while (pos < n) {
          const int m = (n - pos > 3 && pos + 7 <= n - 3) ? 7 : 1;
          hs.push_compressed(comp + pos, m);
          std::vector<int64_t> part(static_cast<size_t>(m) * 24);
          hs.ids(layer, pos, m, part.data());
          inc.insert(inc.end(), part.begin(), part.end());
          pos += m;
        }
        check(inc == got, std::string(nm) + " layer " + std::to_string(layer) + ": chunks of 7 + single steps give the same ids as one call");
      }
    }
  }
  // guards
  hs.reset();
  hs.push_compressed(reinterpret_cast<const int64_t *>(sf.t.at("p0/compressed_ids").p), 4);
  std::vector<int64_t> tmp(24 * 8);
  check(throws([&] { hs.ids(1, 0, 8, tmp.data()); }), "ids beyond the pushed history throw");
  check(throws([&] { hs.ids(3, 0, 1, tmp.data()); }), "a layer without Engram throws");
  const int32_t bad[1] = {129280};
  check(throws([&] { hs.push_tokens(bad, 1); }), "a token id outside the token map throws");
  const int32_t okt[3] = {0, 1, 2};
  hs.reset();
  hs.push_tokens(okt, 3);
  check(hs.size() == 3, "push_tokens maps through the token map");
  std::vector<int64_t> evenm = p.multipliers;
  evenm[0] += 1;  // even
  E::HashState hbad(g, p.layers, p.primes, evenm, p.pad, p.token_map);
  check(!hbad.check_multipliers(p.compressed_vocab - 1).empty(), "an even multiplier is refused by check_multipliers");
  check(throws([&] { E::HashState(g, p.layers, std::vector<int64_t>(47), p.multipliers, p.pad, p.token_map); }), "a wrong primes size throws");
}

// ---- 3. rows -------------------------------------------------------------------------------------------------------------------------------
void test_rows() {
  std::printf("[rows] dequant, MemRows, a synthetic safetensors table through FileRows\n");
  const E::Geometry g;
  std::mt19937_64 rng(7);
  const int N = 40;
  std::vector<uint8_t> w(static_cast<size_t>(N) * 256), s(static_cast<size_t>(N) * 8);
  for (auto &b : w) b = static_cast<uint8_t>(rng());
  for (auto &b : s) b = static_cast<uint8_t>(120 + rng() % 12);  // plausible e8m0 exponents
  for (auto &b : w)
    if ((b & 0x7f) == 0x7f) b &= 0x3f;  // no e4m3fn NaN
  // dequant == host engram_embed_row
  std::vector<int64_t> ids(static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) ids[static_cast<size_t>(i)] = 1000 + 3 * i;  // ascending
  H::EngramTable tab{w.data(), s.data(), ids.data(), N};
  bool same = true;
  for (int i = 0; i < N && same; ++i) {
    uint16_t a[256], b[256];
    H::engram_embed_row(H::EngramShape{}, tab, ids[static_cast<size_t>(i)], a);
    E::dequant_row(g, w.data() + i * 256, s.data() + i * 8, b);
    same &= std::memcmp(a, b, sizeof a) == 0;
  }
  check(same, "dequant_row equals engram_host.hpp's engram_embed_row for 40 random rows (bit for bit)");
  // MemRows + gather_emb
  E::MemRows mr(g);
  mr.t.push_back({1, w, s, ids});
  std::vector<int64_t> want = {ids[5], ids[0], ids[39], ids[5]};
  std::vector<uint8_t> gw(4 * 256), gs(4 * 8);
  mr.gather(1, want.data(), 4, gw.data(), gs.data());
  check(std::memcmp(gw.data(), w.data() + 5 * 256, 256) == 0 && std::memcmp(gw.data() + 256, w.data(), 256) == 0 && std::memcmp(gs.data() + 16, s.data() + 39 * 8, 8) == 0, "MemRows returns the rows asked for, repeats included");
  std::vector<int64_t> bad = {7};
  check(throws([&] { mr.gather(1, bad.data(), 1, gw.data(), gs.data()); }), "an id outside the table throws");
  check(throws([&] { mr.gather(2, want.data(), 1, gw.data(), gs.data()); }), "a layer without a table throws");
  // synthetic safetensors file in the real layout (scale tensor first, then weight), engram.json on top
  char dir[] = "/tmp/ds41_engram_test_XXXXXX";
  if (!mkdtemp(dir)) {
    check(false, "mkdtemp");
    return;
  }
  const std::string st = std::string(dir) + "/engram-L1.safetensors", ejs = std::string(dir) + "/engram.json";
  {
    const int64_t R = N;
    const std::string hdr = "{\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[" + std::to_string(R) + ",8],\"data_offsets\":[0," + std::to_string(R * 8) + "]},\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[" + std::to_string(R) + ",256],\"data_offsets\":[" + std::to_string(R * 8) + "," + std::to_string(R * 8 + R * 256) + "]}}";
    std::ofstream f(st, std::ios::binary);
    const uint64_t n = hdr.size();
    f.write(reinterpret_cast<const char *>(&n), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(n));
    f.write(reinterpret_cast<const char *>(s.data()), static_cast<std::streamsize>(s.size()));
    f.write(reinterpret_cast<const char *>(w.data()), static_cast<std::streamsize>(w.size()));
    const int64_t hb = 8 + static_cast<int64_t>(n);
    std::ostringstream j;
    j << "{\"format\":\"ds41-engram-v1\",\"layer_ids\":[1],\"rows\":[" << R << "],\"row_bytes\":264,\"compressed_vocab_size\":99092,\"pad_id\":2,\"token_map\":[0,1,2,-1],"
      << "\"primes\":[2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89],\"multipliers\":[3,5,7,9],\"tables_in_place\":{\"1\":{\"path\":\"" << st << "\",\"rows\":" << R
      << ",\"header_bytes\":" << hb << ",\"size_bytes\":0,\"tensors\":{\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[" << R << ",8],\"data_offsets\":[0," << R * 8
      << "]},\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[" << R << ",256],\"data_offsets\":[" << R * 8 << "," << R * 8 + R * 256 << "]}}}}}";
    std::ofstream(ejs) << j.str();
  }
  E::Plan p = E::Plan::load(ejs);
  {
    uint64_t hn = 0;
    std::ifstream(st, std::ios::binary).read(reinterpret_cast<char *>(&hn), 8);
    check(p.layers.size() == 1 && p.files[0].path == st && p.files[0].rows == N && p.files[0].s_off == 8 + hn && p.files[0].w_off == 8 + hn + static_cast<uint64_t>(N) * 8, "Plan::load: file, rows and absolute offsets (header + data_offsets)");
  }
  E::FileRows fr(p, g, 2);
  check(fr.rows(1) == N, "FileRows rows");
  std::vector<int64_t> rid = {5, 0, 39, 5, 17};  // row numbers (the real table is addressed by row, not by sorted id)
  std::vector<uint8_t> fw(5 * 256), fs(5 * 8);
  fr.gather(1, rid.data(), 5, fw.data(), fs.data());
  bool rows_ok = true;
  for (int i = 0; i < 5; ++i) rows_ok &= std::memcmp(fw.data() + i * 256, w.data() + rid[static_cast<size_t>(i)] * 256, 256) == 0 && std::memcmp(fs.data() + i * 8, s.data() + rid[static_cast<size_t>(i)] * 8, 8) == 0;
  check(rows_ok, "FileRows: weight and scale rows read in place from the safetensors file, byte for byte");
  std::vector<int64_t> oob = {N};
  check(throws([&] { fr.gather(1, oob.data(), 1, fw.data(), fs.data()); }), "FileRows: row N (outside the table) throws");
  check(throws([&] { fr.gather(14, rid.data(), 1, fw.data(), fs.data()); }), "FileRows: a layer without a table throws");
  // a hash id near the end of a real table: ids from engram_hash_ids are < rows by construction (offset + prime): Plan checks rows against data length
  {
    std::string txt;
    { std::ifstream f(ejs); std::stringstream ss; ss << f.rdbuf(); txt = ss.str(); }
    const size_t k = txt.find("\"rows\":[40]");
    txt.replace(k, 11, "\"rows\":[41]");
    std::ofstream(ejs) << txt;
    check(throws([&] { E::Plan::load(ejs); }), "Plan::load refuses a rows count that does not match the data length");
  }
  std::remove(st.c_str());
  std::remove(ejs.c_str());
  rmdir(dir);
  check(throws([] { E::Plan::load("/nonexistent/engram.json"); }), "Plan::load of a missing file throws");
}

// ---- 4. step: order and guards -------------------------------------------------------------------------------------------------------------
void test_step() {
  std::printf("[step] order and guards\n");
  const E::Geometry g;
  // a tiny table for every id the hash can make: primes 2..: use the real hash on random compressed ids, rows = zeros for all ids (MemRows needs them: build on demand)
  std::vector<int64_t> primes(48), mult = {3, 5, 7, 9, 11, 13, 15, 17};
  for (size_t i = 0; i < 48; ++i) primes[i] = static_cast<int64_t>(1000003 + 2 * i);  // not all prime; the hash only takes % p
  std::vector<int64_t> map(100);
  for (int i = 0; i < 100; ++i) map[static_cast<size_t>(i)] = i;
  E::HashState hs(g, {1, 14}, primes, mult, 2, map);
  struct AllRows : E::RowSource {
    int calls = 0;
    void gather(int, const int64_t *, size_t n, uint8_t *w, uint8_t *s) override {
      ++calls;
      std::memset(w, 0x38, n * 256);  // e4m3 1.0
      std::memset(s, 127, n * 8);     // e8m0 1.0
    }
    int64_t rows(int) const override { return 1; }
  } rows;
  const int32_t tok[5] = {5, 6, 7, 8, 9};
  hs.push_tokens(tok, 5);
  std::string log;
  const uint16_t *seen = nullptr;
  int seen_n = 0;
  E::Ops ops;
  ops.upload = [&](const uint16_t *e, int n) {
    log += "U";
    seen = e;
    seen_n = n;
  };
  ops.wkv = [&](int n) { log += "W" + std::to_string(n); };
  ops.gate = [&](int n) { log += "G" + std::to_string(n); };
  int calls = 0;
  E::step(g, hs, rows, 1, 0, 5, 2048, ops, &calls);
  check(log == "UW5G5" && calls == 3 && rows.calls == 1 && seen_n == 5 && seen != nullptr, "one layer: upload, wkv, gate in that order, one row gather for the call");
  check(throws([&] { E::step(g, hs, rows, 1, 0, 5, 4, ops); }), "n > max_rows throws");
  check(throws([&] { E::step(g, hs, rows, 1, 3, 5, 2048, ops); }), "positions past the pushed history throw (the forward pushes the tokens first)");
  check(throws([&] { E::step(g, hs, rows, 2, 0, 5, 2048, ops); }), "a layer without Engram throws");
  E::Ops half = ops;
  half.gate = nullptr;
  check(throws([&] { E::step(g, hs, rows, 1, 0, 5, 2048, half); }), "an unbound Ops throws");
  check(throws([&] { E::step(g, hs, rows, 1, 0, 0, 2048, ops); }), "n = 0 throws");
}

// ---- 4b. prompt-chunk prefetch (c841) -------------------------------------------------------------------------------------------------------
// The 1M read's Engram phase was the host gather + dequant on the calling thread per layer (the c831 1M profile ran c749=0 and n=512 > kMaxVerify=16, so the
// c749 decode prefetch never ran). c841 gathers both Engram layers on a helper thread from the call start: here the policy truth table and the mechanism
// (512 tokens x 24 rows x 2 layers: helper-thread gather_emb == the synchronous path bit for bit; the chunk's hash ids == the one-shot ids). The Forward wiring
// itself is card-tested (ENGRAM-IO-REPORT.md).
void test_chunk_prefetch() {
  std::printf("[chunk prefetch] policy, switch and helper-thread gather at 512 rows\n");
  unsetenv("XEN_DS41_ENGRAM_CHUNK_PREFETCH");
  check(E::chunk_prefetch_enabled(), "chunk prefetch: unset = on (default)");
  setenv("XEN_DS41_ENGRAM_CHUNK_PREFETCH", "0", 1);
  check(!E::chunk_prefetch_enabled(), "chunk prefetch: '0' = off (kill switch)");
  setenv("XEN_DS41_ENGRAM_CHUNK_PREFETCH", "1", 1);
  check(E::chunk_prefetch_enabled(), "chunk prefetch: '1' = on");
  setenv("XEN_DS41_ENGRAM_CHUNK_PREFETCH", "", 1);
  check(E::chunk_prefetch_enabled(), "chunk prefetch: empty = on");
  unsetenv("XEN_DS41_ENGRAM_CHUNK_PREFETCH");
  // decode / verify keeps the c749 bit; a prompt chunk takes the chunk flag and ignores that bit (the 1M profile ran c749=0, n=512)
  check(E::prefetch_for_call(true, true, true, true, true, false), "decode: c749 bit on -> prefetch (chunk flag off is irrelevant)");
  check(!E::prefetch_for_call(true, true, true, true, false, true), "decode: c749 bit off -> no prefetch (chunk flag on is irrelevant)");
  check(E::prefetch_for_call(true, true, true, false, false, true), "chunk n=512: c749=0, chunk flag on -> prefetch");
  check(E::prefetch_for_call(true, true, true, false, true, true), "chunk n=512: prefetch regardless of the c749 bit");
  check(!E::prefetch_for_call(true, true, true, false, false, false), "chunk n=512: kill switch off -> no prefetch");
  check(!E::prefetch_for_call(true, true, true, false, true, false), "chunk n=512: the c749 bit does not enable chunks when the kill switch is off");
  check(!E::prefetch_for_call(false, true, true, false, true, true), "Engram off -> no prefetch");
  check(!E::prefetch_for_call(true, false, true, false, true, true), "no token history -> no prefetch");
  check(!E::prefetch_for_call(true, true, false, false, true, true), "no row source -> no prefetch");

  // the mechanism at chunk scale: 512 tokens, 2 layers, 24 rows per token (the 1M read's 512-row chunk). A deterministic table: no fixture, no disk, no device.
  const E::Geometry g;
  struct FnRows : E::RowSource {
    void gather(int l, const int64_t *ids, size_t n, uint8_t *w, uint8_t *s) override {
      for (size_t i = 0; i < n; ++i) {
        const uint64_t id = static_cast<uint64_t>(ids[i]);
        for (int j = 0; j < 256; ++j) w[i * 256 + static_cast<size_t>(j)] = static_cast<uint8_t>((id * 131u + static_cast<uint64_t>(j) * 7u + static_cast<uint64_t>(l) * 17u) & 0xffu);
        for (int b = 0; b < 8; ++b) s[i * 8 + static_cast<size_t>(b)] = static_cast<uint8_t>(120 + ((id >> (8 * b)) & 7u));
      }
    }
    int64_t rows(int) const override { return int64_t{1} << 40; }
  } tbl;
  std::vector<int64_t> primes(48), mult = {3, 5, 7, 9, 11, 13, 15, 17};
  for (size_t i = 0; i < 48; ++i) primes[i] = static_cast<int64_t>(1000003 + 2 * i);
  std::vector<int64_t> map(400000);
  for (size_t i = 0; i < map.size(); ++i) map[i] = static_cast<int64_t>(i % 99092);
  E::HashState hs(g, {1, 14}, primes, mult, 2, map);
  std::mt19937 rng(841);
  std::vector<int32_t> toks(512);
  for (int32_t &t : toks) t = static_cast<int32_t>(rng() % map.size());
  hs.push_tokens(toks.data(), 512);
  // the chunk's ids equal one-shot ids (positions do not depend on the chunking)
  std::vector<int64_t> one(static_cast<size_t>(512) * 24), part(one.size());
  hs.ids(1, 0, 512, one.data());
  E::HashState hs2(g, {1, 14}, primes, mult, 2, map);
  hs2.push_tokens(toks.data(), 512);
  hs2.ids(1, 0, 256, part.data());
  hs2.ids(1, 256, 256, part.data() + 256 * 24);
  check(std::memcmp(one.data(), part.data(), one.size() * 8) == 0, "512-row chunk ids == two 256-row chunks == the whole history's ids (layer 1)");
  // sync gather_emb vs a helper thread writing its own buffer, both layers, 512 rows: same code, so the rows must be identical
  std::vector<int64_t> h14(one.size());
  hs.ids(14, 0, 512, h14.data());
  const size_t emb_elems = static_cast<size_t>(512) * g.emb();
  std::vector<uint16_t> sync1(emb_elems), sync14(emb_elems), thr1(emb_elems), thr14(emb_elems);
  E::gather_emb(g, tbl, 1, one.data(), 512, sync1.data());
  E::gather_emb(g, tbl, 14, h14.data(), 512, sync14.data());
  std::string err;
  std::thread th([&] {
    try {
      E::gather_emb(g, tbl, 1, one.data(), 512, thr1.data());
      E::gather_emb(g, tbl, 14, h14.data(), 512, thr14.data());
    } catch (const std::exception &ex) {
      err = ex.what();
    }
  });
  th.join();
  check(err.empty(), "helper thread: no exception");
  check(std::memcmp(sync1.data(), thr1.data(), emb_elems * 2) == 0 && std::memcmp(sync14.data(), thr14.data(), emb_elems * 2) == 0,
        "helper-thread gather_emb of 512 x 24 x 2 rows == the synchronous path bit for bit (12.6 MiB of bf16)");
  bool nonzero = false;
  for (size_t i = 0; i < emb_elems && !nonzero; i += 4096) nonzero = sync1[i] != 0 || sync14[i] != 0;
  check(nonzero, "the gathered rows are not all zero (the compare above is not vacuous)");
}

// ---- 5. gate maths -------------------------------------------------------------------------------------------------------------------------
void test_gate_math() {
  std::printf("[gate] the device kernel's float maths vs the double oracle\n");
  std::mt19937_64 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int D = 5120;
  double worst = 0;
  for (int rep = 0; rep < 8; ++rep) {
    std::vector<uint16_t> h(D), key(D), val(D);
    std::vector<float> qw(D), kw(D);
    for (int i = 0; i < D; ++i) {
      h[static_cast<size_t>(i)] = H::f32_to_bf16(nd(rng) * 3.f);
      key[static_cast<size_t>(i)] = H::f32_to_bf16(nd(rng));
      val[static_cast<size_t>(i)] = H::f32_to_bf16(nd(rng));
      qw[static_cast<size_t>(i)] = nd(rng) * 0.5f;
      kw[static_cast<size_t>(i)] = nd(rng) * 0.5f;
    }
    // oracle: engram_host.hpp's double gate on one stream (hc = 1, kv rows = key | value)
    std::vector<uint16_t> kv(static_cast<size_t>(2 * D));
    std::copy(key.begin(), key.end(), kv.begin());
    std::copy(val.begin(), val.end(), kv.begin() + D);
    std::vector<uint16_t> ref = h;
    {
      double hh = 0, kk = 0, dot = 0;
      for (int i = 0; i < D; ++i) {
        const double hv = H::bf16_to_f32(h[static_cast<size_t>(i)]), k = H::bf16_to_f32(key[static_cast<size_t>(i)]);
        hh += hv * hv;
        kk += k * k;
        dot += hv * (static_cast<double>(qw[static_cast<size_t>(i)]) * kw[static_cast<size_t>(i)]) * k;
      }
      const double rstd = (1.0 / std::sqrt(hh / D + 1e-20)) * (1.0 / std::sqrt(kk / D + 1e-20));
      dot = dot * rstd / std::sqrt(static_cast<double>(D));
      const double gate = 1.0 / (1.0 + std::exp(-std::copysign(std::sqrt(std::max(std::fabs(dot), 1e-6)), dot)));
      for (int i = 0; i < D; ++i) ref[static_cast<size_t>(i)] = H::f32_to_bf16(static_cast<float>(H::bf16_to_f32(h[static_cast<size_t>(i)]) + gate * H::bf16_to_f32(val[static_cast<size_t>(i)])));
    }
    std::vector<uint16_t> got = h;
    M::gate_row_cpu(got.data(), key.data(), val.data(), qw.data(), kw.data(), D, 1e-20f, 1e-6f);
    worst = std::max(worst, rel_l2_bf16(got.data(), ref.data(), D));
  }
  char buf[96];
  std::snprintf(buf, sizeof buf, "float gate twin vs double oracle on 8 random rows: worst rel_l2 %.2e (<= 2e-3)", worst);
  check(worst <= 2e-3, buf);
}

// ---- 6. the golden through the flow --------------------------------------------------------------------------------------------------------
void test_golden(const std::string &gold, const std::string &fix) {
  std::printf("[golden] sub-2 golden, layers 1 and 14, through engram::step\n");
  bool ok = false;
  const auto man = slurp(gold + "/manifest.txt", &ok);
  Safe sf;
  if (!ok || !sf.load(fix + "/engram_hash_ids.safetensors") || !std::ifstream(fix + "/engram.json")) {
    std::printf("SKIP  [golden] fixtures missing (golden dir %s, fixtures %s)\n", gold.c_str(), fix.c_str());
    ++g_skip;
    return;
  }
  std::map<std::string, double> ref;
  {
    std::istringstream is(std::string(man.begin(), man.end()));
    std::string line;
    while (std::getline(is, line)) {
      if (line.rfind("ref_err\t", 0) != 0) continue;
      std::vector<std::string> tok;
      std::istringstream ls(line);
      std::string t;
      while (std::getline(ls, t, '\t')) tok.push_back(t);
      if (tok.size() >= 5) ref[tok[1] + "/" + tok[2] + "/" + tok[3]] = std::stod(tok[4]);
    }
  }
  const E::Geometry g;
  const E::Plan p = E::Plan::load(fix + "/engram.json");
  E::HashState hs(g, p.layers, p.primes, p.multipliers, p.pad, p.token_map);
  const auto &ci = sf.t.at("p0/compressed_ids");
  const int n = static_cast<int>(ci.shape[1]);
  for (const int L : {1, 14}) {
    const std::string ls = std::to_string(L);
    const auto wkv = slurp(gold + "/L" + ls + "_wkv.bf16"), qw = slurp(gold + "/L" + ls + "_q.f32"), kw = slurp(gold + "/L" + ls + "_k.f32");
    const auto rw = slurp(gold + "/L" + ls + "_rows_w.u8"), rs = slurp(gold + "/L" + ls + "_rows_s.u8"), rid = slurp(gold + "/L" + ls + "_row_ids.i64");
    E::MemRows mr(g);
    {
      E::MemRows::T t;
      t.layer = L;
      t.w.assign(rw.begin(), rw.end());
      t.s.assign(rs.begin(), rs.end());
      t.ids.resize(rid.size() / 8);
      std::memcpy(t.ids.data(), rid.data(), rid.size());
      mr.t.push_back(std::move(t));
    }
    for (const char *var : {"fq1", "fq0"}) {
      const std::string pre = gold + "/" + var + "_L" + ls;
      const auto in0 = slurp(pre + "_in0.bf16"), in1 = slurp(pre + "_in1.i64"), gout = slurp(pre + "_out.bf16"), gemb = slurp(pre + "_embed_out.bf16"), gwkv = slurp(pre + "_wkv_out.bf16");
      const std::string tag = "L" + ls + " " + var + ": ";
      // the ids of the flow equal the golden's
      hs.reset();
      hs.push_compressed(reinterpret_cast<const int64_t *>(ci.p), n);
      std::vector<int64_t> mine(static_cast<size_t>(n) * 24);
      hs.ids(L, 0, n, mine.data());
      check(in1.size() == mine.size() * 8 && std::memcmp(in1.data(), mine.data(), in1.size()) == 0, tag + "hash ids of HashState equal the golden's in1 (" + std::to_string(n) + " x 24)");
      // device buffers as vectors
      std::vector<uint16_t> stream(in0.size() / 2), emb(static_cast<size_t>(n) * g.emb()), kv(static_cast<size_t>(n) * g.kv());
      std::memcpy(stream.data(), in0.data(), in0.size());
      const uint16_t *W = reinterpret_cast<const uint16_t *>(wkv.data());
      const float *Q = reinterpret_cast<const float *>(qw.data()), *K = reinterpret_cast<const float *>(kw.data());
      for (int mutant = 0; mutant < 2; ++mutant) {
        std::memcpy(stream.data(), in0.data(), in0.size());
        E::Ops ops;
        ops.upload = [&](const uint16_t *e, int m) { std::memcpy(emb.data(), e, static_cast<size_t>(m) * g.emb() * 2); };
        ops.wkv = [&](int m) {  // gemm_bf16<bf16, bf16>: fp32 accumulate, bf16 out (the device GEMM's contract)
#pragma omp parallel for schedule(static)
          for (int64_t o = 0; o < static_cast<int64_t>(m) * g.kv(); ++o) {
            const int64_t r = o / g.kv(), j = o % g.kv();
            float acc = 0.f;
            for (int i = 0; i < g.emb(); ++i) acc += H::bf16_to_f32(emb[static_cast<size_t>(r) * g.emb() + i]) * H::bf16_to_f32(W[static_cast<size_t>(j) * g.emb() + i]);
            kv[static_cast<size_t>(o)] = H::f32_to_bf16(acc);
          }
        };
        ops.gate = [&](int m) {  // ops::engram_gate's twin, per (token, stream); the mutant adds the value twice
          for (int r = 0; r < m; ++r)
            for (int c = 0; c < g.hc; ++c) {
              uint16_t *h = stream.data() + (static_cast<size_t>(r) * g.hc + c) * g.dim;
              const uint16_t *key = kv.data() + static_cast<size_t>(r) * g.kv() + static_cast<size_t>(c) * g.dim, *value = kv.data() + static_cast<size_t>(r) * g.kv() + static_cast<size_t>(g.hc) * g.dim;
              M::gate_row_cpu(h, key, value, Q + static_cast<size_t>(c) * g.dim, K + static_cast<size_t>(c) * g.dim, g.dim, static_cast<float>(g.eps), static_cast<float>(g.clamp));
              if (mutant) M::gate_row_cpu(h, key, value, Q + static_cast<size_t>(c) * g.dim, K + static_cast<size_t>(c) * g.dim, g.dim, static_cast<float>(g.eps), static_cast<float>(g.clamp));
            }
        };
        E::step(g, hs, mr, L, 0, n, 2048, ops);
        const double r_emb = rel_l2_bf16(emb.data(), reinterpret_cast<const uint16_t *>(gemb.data()), emb.size());
        const double r_kv = rel_l2_bf16(kv.data(), reinterpret_cast<const uint16_t *>(gwkv.data()), kv.size());
        const double r_out = rel_l2_bf16(stream.data(), reinterpret_cast<const uint16_t *>(gout.data()), stream.size());
        const double gate = std::max(3.0 * ref.at(std::string(var) + "/L" + ls + "/out"), 1e-3);
        if (!mutant) {
          char b[160];
          std::snprintf(b, sizeof b, "embed rel_l2 %.1e, wkv %.2e, out %.2e (gate %.2e)", r_emb, r_kv, r_out, gate);
          std::printf("  %s%s\n", tag.c_str(), b);
          check(r_emb == 0.0, tag + "embed bit-exact vs golden");
          check(r_kv <= 1e-3, tag + "wkv rel_l2 <= 1e-3");
          check(r_out <= gate, tag + "out rel_l2 <= max(3 x ref_err, 1e-3)");
        } else {
          check(r_out > gate, tag + "mutation (value added twice) is caught");
        }
      }
    }
  }
}
}  // namespace

int main() {
  const std::string fix = std::getenv("DS41_ENGRAM_FIX") ? std::getenv("DS41_ENGRAM_FIX") : home() + "/claude-jobs/c360-ds-ready/fixtures";
  const std::string gold = std::getenv("DS41_ENGRAM_GOLDEN") ? std::getenv("DS41_ENGRAM_GOLDEN") : home() + "/dsh-jobs/45-ds41-host-layers/subtasks/sub-3/golden";
  test_default_and_scratch();
  test_hash(fix);
  test_rows();
  test_step();
  test_chunk_prefetch();
  test_gate_math();
  test_golden(gold, fix);
  std::printf("ds41-engram-flow: %d passed, %d failed, %d section(s) skipped (fixtures)\n", g_pass, g_fail, g_skip);
  return g_fail ? 1 : 0;
}
