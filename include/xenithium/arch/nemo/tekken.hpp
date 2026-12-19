// Xenithium · nemo arch: the checkpoint's Tekken tokenizer (tekken.json).
// Changed in 2026 by nxtlvltech: new arch module for an unofficial B-Line port (not upstream; see NOTICE, CHANGES.md).
//
// Mistral 5 Nano ships tekken.json (v15, the "tekken-num3" pattern: words, right-aligned
// groups of 3 digits, punctuation runs, whitespace), not a tokenizer.json. This is a
// self-contained reader for it: a byte-level BPE over the entries' token_bytes with the
// tokenizer's own pre-tokenization pattern, special-token matching (the reference's
// parse_special: `<s>`, `[INST]`, ... matched longest-first anywhere in the text) and the
// leading BOS (id 1). The gate is tests/test_nemo_host.cpp: the 8 reference prompts'
// token ids against the reference's common_tokenize (add_special, parse_special).
// No llama.cpp code: the pattern is implemented directly (the Unicode classes are the
// generated table in unicode_ranges.hpp).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace xenithium::arch::nemo {

class Tekken {
 public:
  Tekken();
  ~Tekken();
  Tekken(const Tekken&) = delete;
  Tekken& operator=(const Tekken&) = delete;

  // Reads `<model_dir>/tekken.json`. false + err on a read/parse problem.
  bool load(const std::string &model_dir, std::string &err);

  // Text -> ids. add_bos prepends the BOS (id 1, the reference's add_special). With
  // parse_special, special-token strings in the text are tokens (the reference's
  // common_tokenize); without it they are ordinary text (safe for data spans).
  std::vector<int32_t> encode(std::string_view text, bool add_bos = true, bool parse_special = true) const;
  // Ids -> bytes, special tokens rendered as their token text (the reference's
  // detokenize(special=true)). Unknown ids render as empty.
  std::string decode(const std::vector<int32_t> &ids) const;
  std::string decode_one(int32_t id) const;

  bool loaded() const { return loaded_; }
  int vocab_size() const;  // special tokens + vocabulary entries (the model: 262144)
  int special_count() const { return kSpecialCount; }
  int32_t bos_id() const { return kBos; }
  int32_t eos_id() const { return kEos; }

  static constexpr int32_t kVocabSize = 262144;
  static constexpr int32_t kSpecialCount = 1000;
  static constexpr int32_t kBos = 1;
  static constexpr int32_t kEos = 2;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  bool loaded_ = false;
};

}  // namespace xenithium::arch::nemo
