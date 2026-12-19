// Xenithium · nemo arch: Tekken tokenizer (tekken.json, v15 "tekken-num3" pattern).
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
//
// The model's tokenizer is Mistral Tekken: a byte-level BPE (each vocab entry carries its
// exact bytes: token_bytes, base64) with the pre-tokenization pattern from tekken.json's
// config.pattern. This reader implements v15's pattern directly against the Unicode classes
// in unicode_ranges.hpp:
//
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//  |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//  |\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
//  | ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// and the reference's tokenize(add_special=true, parse_special=true): BOS (id 1), then
// special tokens matched longest-first at any position, and the text between them
// pre-tokenized + BPE-merged (no merge crosses a special token). The reference build's
// common_tokenize reports 8/8 reference prompts' token ids equal to this encoder (the gate
// in tests/test_nemo_host.cpp).
#include "xenithium/arch/nemo/tekken.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "xenithium/arch/nemo/unicode_ranges.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::nemo {

namespace {

std::string read_text(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// RFC 4648 base64 (what token_bytes uses; no URL alphabet, no whitespace expected).
std::string b64_decode(std::string_view in) {
  static const int8_t kTable[256] = {
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 62, -1, -1, -1, 63, 52, 53, 54, 55,
      56, 57, 58, 59, 60, 61, -1, -1, -1, -1, -1, -1, -1, 0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,
      13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, -1, -1, -1, -1, -1, -1, 26, 27, 28, 29, 30, 31, 32,
      33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  std::string out;
  out.reserve(in.size() * 3 / 4);
  uint32_t acc = 0;
  int bits = 0;
  for (unsigned char c : in) {
    if (c == '=') break;
    const int v = kTable[c];
    if (v < 0) continue;
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<char>((acc >> bits) & 0xFF));
    }
  }
  return out;
}

// UTF-8 -> code points. Invalid bytes decode to U+DC00+b (a private-use value no class
// claims: the pre-tokenizer treats them as "other", and the bytes still BPE as stored).
std::vector<uint32_t> decode_utf8(std::string_view s) {
  std::vector<uint32_t> out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      out.push_back(c);
      i += 1;
    } else if ((c >> 5) == 0x6 && i + 1 < s.size() && (static_cast<unsigned char>(s[i + 1]) >> 6) == 0x2) {
      out.push_back(((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu));
      i += 2;
    } else if ((c >> 4) == 0xE && i + 2 < s.size() && (static_cast<unsigned char>(s[i + 1]) >> 6) == 0x2 &&
               (static_cast<unsigned char>(s[i + 2]) >> 6) == 0x2) {
      out.push_back(((c & 0x0Fu) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
                    (static_cast<unsigned char>(s[i + 2]) & 0x3Fu));
      i += 3;
    } else if ((c >> 3) == 0x1E && i + 3 < s.size() && (static_cast<unsigned char>(s[i + 1]) >> 6) == 0x2 &&
               (static_cast<unsigned char>(s[i + 2]) >> 6) == 0x2 && (static_cast<unsigned char>(s[i + 3]) >> 6) == 0x2) {
      out.push_back(((c & 0x07u) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
                    ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<unsigned char>(s[i + 3]) & 0x3Fu));
      i += 4;
    } else {
      out.push_back(0xDC00u + c);
      i += 1;
    }
  }
  return out;
}

// Byte offset of code point i in the source text.
std::vector<size_t> codepoint_offsets(std::string_view s) {
  std::vector<size_t> off;
  off.reserve(s.size() + 1);
  size_t i = 0;
  while (i < s.size()) {
    off.push_back(i);
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) i += 1;
    else if ((c >> 5) == 0x6 && i + 1 < s.size() && (static_cast<unsigned char>(s[i + 1]) >> 6) == 0x2) i += 2;
    else if ((c >> 4) == 0xE && i + 2 < s.size() && (static_cast<unsigned char>(s[i + 1]) >> 6) == 0x2 &&
             (static_cast<unsigned char>(s[i + 2]) >> 6) == 0x2) i += 3;
    else if ((c >> 3) == 0x1E && i + 3 < s.size() && (static_cast<unsigned char>(s[i + 1]) >> 6) == 0x2 &&
             (static_cast<unsigned char>(s[i + 2]) >> 6) == 0x2 && (static_cast<unsigned char>(s[i + 3]) >> 6) == 0x2) i += 4;
    else i += 1;
  }
  off.push_back(s.size());
  return off;
}

inline bool is_L(uint32_t c) { return (unicode::flags_of(c) & 1) != 0; }
inline bool is_N(uint32_t c) { return (unicode::flags_of(c) & 2) != 0; }
inline bool is_upperish(uint32_t c) { return (unicode::flags_of(c) & 4) != 0; }
inline bool is_lowerish(uint32_t c) { return (unicode::flags_of(c) & 8) != 0; }
inline bool is_ws(uint32_t c) { return (unicode::flags_of(c) & 16) != 0; }
inline bool is_other(uint32_t c) { return c != '\r' && c != '\n' && !is_L(c) && !is_N(c); }

// The v15 ("tekken-num3") pre-tokenization, one match at the current position, the
// alternatives in the pattern's order (the regex is leftmost-first, so alternative
// order decides, not the longest match). Returns the end index (in code points).
size_t match_piece(const std::vector<uint32_t> &cp, size_t pos) {
  const size_t n = cp.size();
  const uint32_t c0 = cp[pos];

  // #1 [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* [\p{Ll}\p{Lm}\p{Lo}\p{M}]+
  // #2 [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+ [\p{Ll}\p{Lm}\p{Lo}\p{M}]*
  {
    size_t i = pos;
    if (is_other(cp[i])) i += 1;
    size_t j = i;
    while (j < n && is_upperish(cp[j])) j += 1;
    size_t k = j;
    while (k < n && is_lowerish(cp[k])) k += 1;
    if (k > j) return k;
    // The upper run may end in a char the lower class also holds (Lm/Lo/M): the regex
    // backtracks the last such char into the lower + (finishing at its end).
    for (size_t q = j; q > i; --q) {
      if (is_lowerish(cp[q - 1])) return q;
    }
    // #2: the same prefix + an upper + run, then an optional lower * run.
    if (j > i) {
      while (k < n && is_lowerish(cp[k])) k += 1;
      return k;
    }
  }

  // #3 \p{N}{1,3} followed by a multiple of 3 digits and then no digit (right-aligned
  // groups of 3: 1234 -> 1 | 234, 12345 -> 12 | 345).
  if (is_N(c0)) {
    size_t r = 0;
    while (pos + r < n && is_N(cp[pos + r])) r += 1;
    return pos + ((r - 1) % 3) + 1;
  }

  // #5 " ?[^\s\p{L}\p{N}]+[\r\n/]*"
  {
    size_t i = pos;
    if (cp[i] == ' ') i += 1;
    size_t j = i;
    while (j < n && !is_ws(cp[j]) && !is_L(cp[j]) && !is_N(cp[j])) j += 1;
    if (j > i) {
      size_t k = j;
      while (k < n && (cp[k] == '\r' || cp[k] == '\n' || cp[k] == '/')) k += 1;
      return k;
    }
  }

  // Whitespace: #6 \s*[\r\n]+, #7 \s+(?!\S), #8 \s+
  if (is_ws(c0)) {
    size_t e = pos;
    while (e < n && is_ws(cp[e])) e += 1;
    // #6: the match ends after the last CR/LF of the run (what follows it is not CR/LF).
    for (size_t q = e; q > pos; --q) {
      if (cp[q - 1] == '\r' || cp[q - 1] == '\n') return q;
    }
    // #7: at the end of the text, or all but the last whitespace char when one more
    // character follows (the lookahead (?!\S) can see a whitespace char left behind).
    if (e == n) return e;
    if (e - pos >= 2) return e - 1;
    // #8: a single whitespace char before a non-whitespace char.
    return pos + 1;
  }

  // The pattern is total; a code point none of the classes claim (an invalid byte's
  // private value) falls through as one piece.
  return pos + 1;
}

}  // namespace

struct Tekken::Impl {
  std::vector<std::string> bytes;         // id -> bytes (id 0..999 specials, 1000.. vocab)
  std::vector<std::string> special_text;  // the special tokens' texts (id 0..999)
  std::unordered_map<std::string, int32_t> id_of;  // token bytes -> id (vocab + specials)
  struct Special {
    std::string text;
    int32_t id;
  };
  std::vector<Special> specials;  // longest first (the reference's order)
  std::vector<std::vector<int>> special_by_first;  // byte -> indices into `specials`
};

Tekken::Tekken() = default;
Tekken::~Tekken() = default;

bool Tekken::load(const std::string &model_dir, std::string &err) {
  try {
    const std::string path = model_dir + "/tekken.json";
    const std::string text = read_text(path);
    json::Value root;
    std::string jerr;
    if (!json::parse(text, root, &jerr)) {
      err = path + ": " + jerr;
      return false;
    }
    const json::Value *specials = root.get("special_tokens");
    const json::Value *vocab = root.get("vocab");
    if (!specials || !specials->is_array() || !vocab || !vocab->is_array()) {
      err = path + ": missing special_tokens / vocab arrays";
      return false;
    }
    if (specials->arr.size() > 65536 || vocab->arr.empty()) {
      err = path + ": unexpected vocab size (special_tokens " + std::to_string(specials->arr.size()) + ", vocab " +
            std::to_string(vocab->arr.size()) + ")";
      return false;
    }
    const int32_t n_special = static_cast<int32_t>(specials->arr.size());
    const int32_t n_vocab = kSpecialCount + static_cast<int32_t>(vocab->arr.size());
    auto impl = std::make_unique<Impl>();
    impl->bytes.resize(static_cast<size_t>(n_vocab));
    impl->special_text.resize(static_cast<size_t>(n_special));
    impl->id_of.reserve(static_cast<size_t>(n_vocab) * 2);
    // special tokens: id = list index (the reference's <s> = 1, </s> = 2, [INST] = 3 ...)
    for (size_t i = 0; i < specials->arr.size(); ++i) {
      const json::Value &e = specials->arr[i];
      const std::string *s = e.get_string("token_str");
      if (!s) {
        err = path + ": special token " + std::to_string(i) + " has no token_str";
        return false;
      }
      impl->special_text[i] = *s;
      impl->bytes[i] = *s;
      impl->id_of.emplace(*s, static_cast<int32_t>(i));
    }
    // vocabulary: id = kSpecialCount + rank (rank == list index in v15; read the field)
    for (size_t i = 0; i < vocab->arr.size(); ++i) {
      const json::Value &e = vocab->arr[i];
      const std::string *b64 = e.get_string("token_bytes");
      const json::Value *rank = e.get("rank");
      if (!b64 || !rank || !rank->is_number()) {
        err = path + ": vocab entry " + std::to_string(i) + " lacks token_bytes/rank";
        return false;
      }
      const int32_t id = kSpecialCount + static_cast<int32_t>(rank->num);
      if (id < kSpecialCount || id >= n_vocab) {
        err = path + ": vocab entry " + std::to_string(i) + " has rank out of range";
        return false;
      }
      impl->bytes[id] = b64_decode(*b64);
      impl->id_of.emplace(impl->bytes[id], id);
    }
    // Every byte must be a token of its own: the BPE starts from the piece's bytes.
    for (int b = 0; b < 256; ++b) {
      if (impl->id_of.find(std::string(1, static_cast<char>(b))) == impl->id_of.end()) {
        err = path + ": vocabulary lacks the single-byte token 0x" + std::to_string(b);
        return false;
      }
    }
    // Special-token matching order: longest text first (the reference sorts its special
    // token cache by text length, then matches each anywhere in the text).
    impl->specials.reserve(static_cast<size_t>(n_special));
    for (int32_t id = 0; id < n_special; ++id) impl->specials.push_back({impl->special_text[id], id});
    std::stable_sort(impl->specials.begin(), impl->specials.end(),
                     [](const Impl::Special &a, const Impl::Special &b) { return a.text.size() > b.text.size(); });
    impl->special_by_first.resize(256);
    for (size_t i = 0; i < impl->specials.size(); ++i) {
      const unsigned char c = static_cast<unsigned char>(impl->specials[i].text[0]);
      impl->special_by_first[c].push_back(static_cast<int>(i));
    }
    impl_ = std::move(impl);
    loaded_ = true;
    return true;
  } catch (const std::exception &e) {
    err = e.what();
    return false;
  }
}

std::vector<int32_t> Tekken::encode(std::string_view text, bool add_bos, bool parse_special) const {
  if (!loaded_) throw std::runtime_error("Tekken::encode: tokenizer not loaded");
  const Impl &im = *impl_;
  std::vector<int32_t> out;
  out.reserve(text.size() / 3 + 8);
  if (add_bos) out.push_back(kBos);

  // BPE over one pre-tokenized piece. Tokens are byte strings; a merge exists when the
  // concatenation is in the vocabulary (id order is rank order), lowest id first; ties
  // (the same pair twice) merge leftmost first.
  auto bpe = [&](std::string_view piece) {
    if (piece.empty()) return;
    if (std::getenv("XEN_NEMO_TEKKEN_DEBUG")) std::fprintf(stderr, "piece: [%s]\n", std::string(piece).c_str());
    std::vector<std::string> toks;
    toks.reserve(piece.size());
    for (char c : piece) toks.emplace_back(1, c);
    while (toks.size() > 1) {
      int32_t best = -1;
      size_t at = 0;
      for (size_t i = 0; i + 1 < toks.size(); ++i) {
        std::string cand;
        cand.reserve(toks[i].size() + toks[i + 1].size());
        cand += toks[i];
        cand += toks[i + 1];
        auto it = im.id_of.find(cand);
        if (it != im.id_of.end() && (best < 0 || it->second < best)) {
          best = it->second;
          at = i;
        }
      }
      if (best < 0) break;
      toks[at] += toks[at + 1];
      toks.erase(toks.begin() + static_cast<long>(at) + 1);
    }
    for (const auto &t : toks) {
      auto it = im.id_of.find(t);
      if (it == im.id_of.end()) throw std::runtime_error("Tekken::encode: token bytes not in vocabulary");
      out.push_back(it->second);
    }
  };

  // A plain run: pre-tokenize with the v15 pattern, then BPE each piece.
  auto bpe_run = [&](std::string_view run) {
    if (run.empty()) return;
    const std::vector<uint32_t> cp = decode_utf8(run);
    const std::vector<size_t> off = codepoint_offsets(run);
    size_t i = 0;
    while (i < cp.size()) {
      const size_t e = match_piece(cp, i);
      bpe(run.substr(off[i], off[e] - off[i]));
      i = e;
    }
  };

  // Partition at special tokens (longest first at each position), pre-tokenize + BPE each
  // plain run (no merge crosses a special token: the reference partitions the text first).
  size_t seg = 0;
  size_t p = 0;
  while (p < text.size()) {
    int32_t special = -1;
    size_t slen = 0;
    if (parse_special) {
      const auto &cand = im.special_by_first[static_cast<unsigned char>(text[p])];
      for (int idx : cand) {
        const Impl::Special &s = im.specials[idx];
        if (p + s.text.size() <= text.size() && text.compare(p, s.text.size(), s.text) == 0) {
          special = s.id;
          slen = s.text.size();
          break;  // candidates are in longest-first order
        }
      }
    }
    if (special >= 0) {
      if (p > seg) bpe_run(text.substr(seg, p - seg));
      out.push_back(special);
      p += slen;
      seg = p;
      continue;
    }
    p += 1;
  }
  if (seg < text.size()) bpe_run(text.substr(seg));
  return out;
}

int Tekken::vocab_size() const { return impl_ ? static_cast<int>(impl_->bytes.size()) : kVocabSize; }

std::string Tekken::decode_one(int32_t id) const {
  if (!loaded_) throw std::runtime_error("Tekken::decode: tokenizer not loaded");
  if (id < 0 || id >= static_cast<int32_t>(impl_->bytes.size())) return {};
  return impl_->bytes[id];
}

std::string Tekken::decode(const std::vector<int32_t> &ids) const {
  std::string out;
  for (int32_t id : ids) out += decode_one(id);
  return out;
}

}  // namespace xenithium::arch::nemo
