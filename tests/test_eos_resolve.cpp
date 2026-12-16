// c792: the end-of-reply ids of a model folder (text::resolve_eos_ids). The DeepSeek-1214 release blocker: a folder with no generation_config.json gave an EMPTY
// stop set (the old fallback looked for <|im_end|> / <|endoftext|>, which DeepSeek's tokenizer does not have) and every reply ran to max_tokens.
// Needs the real 1214 tokenizer.json (DS41_TOKENIZER_DIR, default ~/claude-jobs/c666-dsv41-1214-prep/ref-1214); SKIPs without it.
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <string>

#include "xenithium/text/tokenizer.hpp"

namespace fs = std::filesystem;
using namespace xenithium;
static int g_fail = 0;
static void check(bool ok, const std::string &w) {
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", w.c_str());
  if (!ok) ++g_fail;
}
static void put(const fs::path &p, const std::string &s) { std::ofstream(p) << s; }

int main() {
  const std::string tokdir = std::getenv("DS41_TOKENIZER_DIR") ? std::getenv("DS41_TOKENIZER_DIR")
                                                               : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/claude-jobs/c666-dsv41-1214-prep/ref-1214";
  if (!fs::exists(tokdir + "/tokenizer.json")) {
    std::printf("eos-resolve: SKIP (no DeepSeek tokenizer.json in %s; set DS41_TOKENIZER_DIR)\n", tokdir.c_str());
    return 0;
  }
  text::Tokenizer tok;
  std::string err;
  if (!tok.load(tokdir, err)) {
    std::printf("FAIL  tokenizer load: %s\n", err.c_str());
    return 1;
  }
  const fs::path root = fs::temp_directory_path() / ("eos-resolve-" + std::to_string(::getpid()));
  fs::create_directories(root);
  auto sub = [&](const char *n) {
    fs::path d = root / n;
    fs::create_directories(d);
    return d;
  };
  using V = std::vector<int32_t>;
  std::string src;

  // 1. only the tokenizer: the case that shipped broken (no generation_config.json, no tokenizer_config.json)
  { fs::path d = sub("none"); const V ids = text::resolve_eos_ids(d.string(), tok, &src);
    check(ids == V{1}, "folder without generation_config.json / tokenizer_config.json: stop set is {<end of sentence> = 1}, not empty (" + src + ")"); }
  // 2. generation_config.json int and list
  { fs::path d = sub("gc-int"); put(d / "generation_config.json", "{\"eos_token_id\": 1}");
    check(text::resolve_eos_ids(d.string(), tok, &src) == V{1} && src == "generation_config.json", "generation_config.json eos_token_id 1"); }
  { fs::path d = sub("gc-list"); put(d / "generation_config.json", "{\"eos_token_id\": [1, 128803]}");
    check(text::resolve_eos_ids(d.string(), tok) == V({1, 128803}), "generation_config.json eos_token_id list"); }
  // 3. generation_config.json without eos_token_id (sampling only): falls through instead of returning nothing
  { fs::path d = sub("gc-noeos"); put(d / "generation_config.json", "{\"temperature\": 0.6}");
    check(text::resolve_eos_ids(d.string(), tok) == V{1}, "generation_config.json with no eos_token_id still ends with the tokenizer's end token"); }
  // 4. tokenizer_config.json eos_token as a string and as an object
  { fs::path d = sub("tc-str"); put(d / "tokenizer_config.json", "{\"eos_token\": \"<｜end▁of▁sentence｜>\"}");
    check(text::resolve_eos_ids(d.string(), tok, &src) == V{1} && src == "tokenizer_config.json eos_token", "tokenizer_config.json eos_token (string)"); }
  { fs::path d = sub("tc-obj"); put(d / "tokenizer_config.json", "{\"eos_token\": {\"content\": \"<｜end▁of▁sentence｜>\"}}");
    check(text::resolve_eos_ids(d.string(), tok) == V{1}, "tokenizer_config.json eos_token (object)"); }
  // 5. a broken generation_config.json must not hide the fallback
  { fs::path d = sub("gc-bad"); put(d / "generation_config.json", "{not json");
    check(text::resolve_eos_ids(d.string(), tok) == V{1}, "unparsable generation_config.json falls through to the tokenizer"); }
  // 6. the real 1214 folder's own files agree
  check(tok.token_id("<｜end▁of▁sentence｜>") == 1, "1214 tokenizer: <end of sentence> is id 1");

  fs::remove_all(root);
  std::printf("eos-resolve: %d failed\n", g_fail);
  return g_fail ? 1 : 0;
}
