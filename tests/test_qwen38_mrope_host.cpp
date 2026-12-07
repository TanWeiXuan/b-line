// Host gate for qwen38's M-RoPE (c109x, XEN_QWEN38_MROPE), no GPU. The golden (tests/data/qwen38_mrope, made by gen.py from the REAL
// Qwen4Exp code: get_rope_index, the text rotary embedding's interleaved recomposition, apply_rotary_pos_emb) is a toy multimodal
// sequence (text 5, image 6x8 merged, text 9, image 4x4, text 7, image 2x3, text 6).
//  - Mrope::row == get_rope_index (every row's t / h / w, the final delta)
//  - the table's rows (qsa_rope_table, theta 1e7) composed by Mrope::compose == the reference's cos / sin (within 1 bf16 step)
//  - the prep kernel's row choice (qsa_prep_rope_row / qsa_key_rope_row, shared with the kernel) over the chunks of a prefill:
//    q / k / indexer-q rows rotate as the reference does, a pooled index key with its block's FIRST token's rope row
//  - rows after the last image: the 1-D table row pos + d (kSegRope's tier base + d) is the reference's row exactly
//  - the chunk helper (mrope_chunk_rows) carries d across chunks and leaves text-only chunks alone
//  - a block that starts before the call: a text block resolves through the table row (exact), an image one cannot (documented)
//  - the snapshot / spill aux word round trip
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/arch/qwen38/mrope.hpp"
#include "xenithium/kernels/attention/qsa_ref.hpp"
#include "xenithium/util/json.hpp"

namespace {
namespace m = xenithium::model;
namespace k = xenithium::kernels;
namespace q38 = xenithium::arch::qwen38;
namespace json = xenithium::json;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                                \
  do {                                                  \
    ++g_checks;                                         \
    if (!(cond)) {                                      \
      ++g_failures;                                     \
      std::printf("[FAIL] %s:%d ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                         \
      std::printf("\n");                                \
    }                                                   \
  } while (0)

std::string read_all(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
template <class T>
std::vector<T> read_vec(const std::string &p, size_t n) {
  const std::string b = read_all(p);
  std::vector<T> v(n);
  CHECK(b.size() == n * sizeof(T), "%s: %zu bytes, expected %zu", p.c_str(), b.size(), n * sizeof(T));
  if (b.size() == n * sizeof(T)) std::memcpy(v.data(), b.data(), b.size());
  return v;
}
float bf2f(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
int ulp_diff(uint16_t a, uint16_t b) { return std::abs(static_cast<int>(a) - static_cast<int>(b)); }  // same-sign neighbours (cos / sin of a sweep)

struct Img {
  int64_t base;
  int tokens, gh, gw;
};
struct Case {
  int n = 0, merge = 2;
  std::vector<int32_t> ids;  // text ids 1; image tokens vocab + base + k
  std::vector<Img> imgs;
  int64_t delta = 0;
  m::Mrope mr;
};
constexpr int64_t kVocab = 1000;

bool load_case(const std::string &dir, Case &c) {
  const std::string text = read_all(dir + "/index.json");
  if (text.empty()) return false;
  json::Value idx;
  std::string err;
  const bool parsed = json::parse(text, idx, &err);
  CHECK(parsed, "index.json: %s", err.c_str());
  if (!parsed) return false;
  c.n = static_cast<int>(idx.get("n")->num);
  c.merge = static_cast<int>(idx.get("merge")->num);
  c.delta = static_cast<int64_t>(idx.get("delta")->num);
  for (int i = 0; i < 3; ++i) c.mr.sec[i] = static_cast<int>(idx.get("mrope_section")->arr[static_cast<size_t>(i)].num);
  int64_t next_base = kVocab;
  for (const json::Value &seg : idx.get("layout")->arr) {
    if (seg.arr[0].str == "text") {
      for (int i = 0; i < static_cast<int>(seg.arr[1].num); ++i) c.ids.push_back(1);
    } else {
      Img im{next_base, 0, static_cast<int>(seg.arr[1].num) / c.merge, static_cast<int>(seg.arr[2].num) / c.merge};
      im.tokens = im.gh * im.gw;
      next_base += im.tokens;
      for (int i = 0; i < im.tokens; ++i) c.ids.push_back(static_cast<int32_t>(im.base + i));
      c.imgs.push_back(im);
    }
  }
  CHECK(static_cast<int>(c.ids.size()) == c.n, "layout rows %zu vs n %d", c.ids.size(), c.n);
  return true;
}
// the image an id names (the model's VisionStore::image)
bool image_of(const Case &c, int64_t id, m::MropeImage &out) {
  for (const Img &im : c.imgs)
    if (id >= im.base && id < im.base + im.tokens) {
      out = m::MropeImage{im.base, im.tokens, im.gh, im.gw};
      return true;
    }
  return false;
}

// the kernel's rotation of a normed 64-d rotary slice by a rope row (cos 32 | sin 32): float result before the bf16 rounding
void rotate(const float *x, const uint16_t *row, float *out) {
  for (int d = 0; d < 64; ++d) {
    const int i = d & 31;
    const float cs = bf2f(row[i]), sn = bf2f(row[32 + i]);
    out[d] = d < 32 ? x[d] * cs - x[d + 32] * sn : x[d] * cs + x[d - 32] * sn;
  }
}
// worst relative error of a rotated slice against the reference's, per element scaled by the terms' magnitude
double rot_err(const float *x, const float *a, const float *b) {
  double worst = 0;
  for (int d = 0; d < 64; ++d) {
    const double scale = std::fabs(x[d]) + std::fabs(x[(d + 32) % 64]) + 1e-6;
    worst = std::max(worst, std::fabs(static_cast<double>(a[d]) - b[d]) / scale);
  }
  return worst;
}

void run(const std::string &dir) {
  Case c;
  if (!load_case(dir, c)) {
    std::printf("  qwen38 mrope: no golden in %s (skipped)\n", dir.c_str());
    return;
  }
  const int n = c.n;
  const auto pos = read_vec<int32_t>(dir + "/pos.i32", static_cast<size_t>(3) * n);
  const auto gcos = read_vec<uint16_t>(dir + "/cos.u16", static_cast<size_t>(n) * 32), gsin = read_vec<uint16_t>(dir + "/sin.u16", static_cast<size_t>(n) * 32);
  const auto qin = read_vec<float>(dir + "/q_in.f32", static_cast<size_t>(n) * 64), qout = read_vec<float>(dir + "/q_out.f32", static_cast<size_t>(n) * 64);
  const int nb = n / 4;
  const auto bin = read_vec<float>(dir + "/blk_in.f32", static_cast<size_t>(nb) * 64), bout = read_vec<float>(dir + "/blk_out.f32", static_cast<size_t>(nb) * 64);
  if (g_failures) return;
  const auto table = k::qsa_rope_table(256, k::kQsaRot, 1e7, k::QsaYarn{});

  // 1. positions
  {
    int64_t d = 0;
    size_t bad = 0;
    for (int r = 0; r < n; ++r) {
      m::MropeImage im;
      const bool img = c.ids[static_cast<size_t>(r)] >= kVocab && image_of(c, c.ids[static_cast<size_t>(r)], im);
      int64_t thw[3];
      m::Mrope::row(r, d, img ? &im : nullptr, img ? static_cast<int>(c.ids[static_cast<size_t>(r)] - im.base) : 0, thw);
      for (int a = 0; a < 3; ++a) bad += thw[a] != pos[static_cast<size_t>(a) * n + r];
    }
    CHECK(bad == 0, "positions: %zu of %d x 3 differ from get_rope_index", bad, n);
    CHECK(d == c.delta, "final delta %lld vs the reference's %lld", static_cast<long long>(d), static_cast<long long>(c.delta));
  }

  // 2. composed rows vs the reference cos / sin; 3. chunked prefill row choice
  std::vector<uint16_t> rows_all(static_cast<size_t>(n) * 64);  // the rope row of every position, as the chunks produce them
  CHECK(n > 64, "golden length n=%d must exceed cut 64", n);
  if (n <= 64) return;
  const int cuts[] = {0, 32, 64, n};
  int64_t d = 0;
  size_t cs_exact = 0, cs_total = 0, cs_far = 0;
  double worst_q = 0, worst_k = 0;
  int key_rows_in_call = 0, key_rows_table = 0;
  for (int ci = 0; ci < 3; ++ci) {
    const int p0 = cuts[ci], mm = cuts[ci + 1] - cuts[ci];
    std::vector<uint16_t> rr;
    const bool any = q38::mrope_chunk_rows(c.mr, table.data(), p0, c.ids.data() + p0, mm, kVocab, d, [&](int64_t id, m::MropeImage &im) { return image_of(c, id, im); }, rr);
    CHECK(any, "chunk %d holds image ids", ci);
    for (int r = 0; r < mm; ++r) {
      for (int j = 0; j < 32; ++j) {
        const uint16_t a = rr[static_cast<size_t>(r) * 64 + j], b = rr[static_cast<size_t>(r) * 64 + 32 + j];
        const uint16_t ga = gcos[static_cast<size_t>(p0 + r) * 32 + j], gb = gsin[static_cast<size_t>(p0 + r) * 32 + j];
        cs_total += 2;
        cs_exact += (a == ga) + (b == gb);
        cs_far += (ulp_diff(a, ga) > 1) + (ulp_diff(b, gb) > 1);
      }
      // q / k / indexer-q rows: the prep kernel's own pick with rope_rows set
      const uint16_t *rw = k::qsa_prep_rope_row<uint16_t>(table.data(), 0, rr.data(), r, p0 + r);
      float o[64];
      rotate(qin.data() + static_cast<size_t>(p0 + r) * 64, rw, o);
      worst_q = std::max(worst_q, rot_err(qin.data() + static_cast<size_t>(p0 + r) * 64, o, qout.data() + static_cast<size_t>(p0 + r) * 64));
      std::memcpy(rows_all.data() + static_cast<size_t>(p0 + r) * 64, rr.data() + static_cast<size_t>(r) * 64, 128);
    }
    // blocks that close in this call: the compressed key's row is the block's first token's
    for (int b = 0; b < nb; ++b) {
      const int last = b * 4 + 3;
      if (last < p0 || last >= p0 + mm) continue;
      const int kr = k::qsa_key_rope_row(b, p0, 0);
      CHECK(kr >= 0, "block %d of chunk %d starts inside the call (aligned cuts)", b, ci);
      const uint16_t *rw = k::qsa_prep_rope_row<uint16_t>(table.data(), 0, rr.data(), kr, b * 4);
      key_rows_in_call += rw == rr.data() + static_cast<size_t>(kr) * 64;
      key_rows_table += rw != rr.data() + static_cast<size_t>(kr) * 64;
      float o[64];
      rotate(bin.data() + static_cast<size_t>(b) * 64, rw, o);
      worst_k = std::max(worst_k, rot_err(bin.data() + static_cast<size_t>(b) * 64, o, bout.data() + static_cast<size_t>(b) * 64));
    }
  }
  CHECK(cs_far == 0, "cos / sin: %zu of %zu entries more than 1 bf16 step from the reference", cs_far, cs_total);
  CHECK(cs_exact * 100 >= cs_total * 98, "cos / sin: only %zu of %zu bit-exact", cs_exact, cs_total);
  // (the rotated float vs the reference's: 1 bf16 step of the row = 2^-7 of each term at most, x2 for both terms)
  CHECK(worst_q < 0.02, "rotated q rows: worst error %.4f of the terms' magnitude", worst_q);
  CHECK(worst_k < 0.02, "rotated index keys (first-token rope row): worst error %.4f", worst_k);
  CHECK(key_rows_in_call == nb && key_rows_table == 0, "every block's key took its call's rope row (%d of %d, %d from the table)", key_rows_in_call, nb, key_rows_table);

  // a key roped with the block's LAST token's row (the 1-D habit) must NOT match the reference where the block holds image tokens
  {
    size_t differs = 0;
    for (int b = 0; b < nb; ++b) {
      float o[64];
      rotate(bin.data() + static_cast<size_t>(b) * 64, rows_all.data() + static_cast<size_t>(b * 4 + 3) * 64, o);
      differs += rot_err(bin.data() + static_cast<size_t>(b) * 64, o, bout.data() + static_cast<size_t>(b) * 64) > 0.05;
    }
    CHECK(differs > 0, "negative control: the last token's row is not the first token's in image blocks");
  }

  // 4. rows after the last image: the 1-D table row (kSegRope = tier base + d) is the composed row exactly
  {
    int64_t dd = 0;
    int last_img_end = 0;
    for (int r = 0; r < n; ++r)
      if (c.ids[static_cast<size_t>(r)] >= kVocab) last_img_end = r + 1;
    std::vector<uint16_t> sink;
    q38::mrope_chunk_rows(c.mr, table.data(), 0, c.ids.data(), last_img_end, kVocab, dd, [&](int64_t id, m::MropeImage &im) { return image_of(c, id, im); }, sink);
    CHECK(dd == c.delta, "d after the last image %lld", static_cast<long long>(dd));
    size_t bad = 0;
    for (int r = last_img_end; r < n; ++r) {
      const uint16_t *rw = k::qsa_prep_rope_row<uint16_t>(table.data(), static_cast<int>(dd), nullptr, -1, r);
      bad += std::memcmp(rw, rows_all.data() + static_cast<size_t>(r) * 64, 128) != 0;
      for (int j = 0; j < 32; ++j) bad += ulp_diff(rw[j], gcos[static_cast<size_t>(r) * 32 + j]) > 1 || ulp_diff(rw[32 + j], gsin[static_cast<size_t>(r) * 32 + j]) > 1;
    }
    CHECK(bad == 0, "text rows after the last image: %zu table rows differ (kSegRope tier base + d)", bad);
    // a text-only chunk after that leaves d and the buffer alone
    std::vector<uint16_t> none{7};
    int64_t d2 = dd;
    CHECK(!q38::mrope_chunk_rows(c.mr, table.data(), last_img_end, c.ids.data() + last_img_end, n - last_img_end, kVocab, d2,
                                 [&](int64_t id, m::MropeImage &im) { return image_of(c, id, im); }, none) && d2 == dd && none.size() == 1,
          "a text-only chunk leaves d and the rows untouched");
  }

  // 5. a block that starts before the call: text start resolves through the table row (exact), the call-row index is -1
  {
    CHECK(k::qsa_key_rope_row(0, 2, 0) == -1 && k::qsa_key_rope_row(1, 2, 0) == 2 && k::qsa_key_rope_row(5, 8, 3) == 15, "qsa_key_rope_row");
    const uint16_t *rw = k::qsa_prep_rope_row<uint16_t>(table.data(), 0, rows_all.data(), k::qsa_key_rope_row(0, 2, 0), 0);
    float o[64];
    rotate(bin.data(), rw, o);
    CHECK(rot_err(bin.data(), o, bout.data()) < 0.02, "block 0 starting before the call (text tokens): the table row is exact");
  }

  // 5b. c110x: a resumed call (a snapshot of a first turn, then the next turn's rows): the rope rows from a cut P with the delta d the
  // snapshot carried (through the aux word's pack / unpack) are the rows of one call over the whole prompt, for every cut P (a cut
  // inside an image included), so a second chat turn that reuses the cached prefix of an image prompt lands on the same rope rows
  {
    std::vector<uint16_t> whole_rows;
    int64_t dw = 0;
    const bool whole_any = q38::mrope_chunk_rows(c.mr, table.data(), 0, c.ids.data(), n, kVocab, dw, [&](int64_t id, m::MropeImage &im) { return image_of(c, id, im); }, whole_rows);
    CHECK(whole_any && dw == c.delta, "one call over the whole prompt");
    int cuts_tested = 0, cuts_bad = 0, d_bad = 0;
    for (int P = 4; P < n; P += 4) {
      int64_t d1 = 0;
      std::vector<uint16_t> first, rest;
      q38::mrope_chunk_rows(c.mr, table.data(), 0, c.ids.data(), P, kVocab, d1, [&](int64_t id, m::MropeImage &im) { return image_of(c, id, im); }, first);
      int64_t d2 = q38::mrope_unpack_d(q38::mrope_pack(123456, d1));  // the snapshot's word, restored
      const bool any2 = q38::mrope_chunk_rows(c.mr, table.data(), P, c.ids.data() + P, n - P, kVocab, d2, [&](int64_t id, m::MropeImage &im) { return image_of(c, id, im); }, rest);
      ++cuts_tested;
      d_bad += d2 != dw;
      if (any2) {
        for (int r = P; r < n; ++r)
          if (std::memcmp(rest.data() + static_cast<size_t>(r - P) * 64, whole_rows.data() + static_cast<size_t>(r) * 64, 128) != 0) {
            ++cuts_bad;
            break;
          }
      }  // (no image id after the cut: the rows are the 1-D table row pos + d, checked in section 4)
    }
    CHECK(cuts_tested > 10 && cuts_bad == 0 && d_bad == 0, "resumed rope rows equal the one-call rows for every cut (%d cuts, %d bad rows, %d bad deltas)", cuts_tested, cuts_bad, d_bad);
  }

  // 6. the aux word
  {
    const int64_t w = q38::mrope_pack(123456, -55), w0 = q38::mrope_pack(123456, 0);
    CHECK(q38::mrope_unpack_tier(w) == 123456 && q38::mrope_unpack_d(w) == -55, "aux word round trip");
    CHECK(w0 == 123456 && q38::mrope_unpack_d(w0) == 0, "a text-only word is the old tier base");
    CHECK(q38::mrope_unpack_tier(q38::mrope_pack(2147483647, -1)) == 2147483647 && q38::mrope_unpack_d(q38::mrope_pack(2147483647, -1)) == -1, "aux word extremes");
  }
  std::printf("  qwen38 mrope: %d rows, 3 images, delta %lld; cos/sin bit-exact %zu of %zu; worst rotated error q %.4f keys %.4f\n", n,
              static_cast<long long>(c.delta), cs_exact, cs_total, worst_q, worst_k);
}
}  // namespace

int main() {
  run(XENITHIUM_SOURCE_DIR "/tests/data/qwen38_mrope");
  std::printf("%s: %d checks, %d failures\n", g_failures ? "FAIL" : "PASS", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
