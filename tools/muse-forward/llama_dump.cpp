// Auxiliary reference dumper for the muse arch: greedy decode + per-row full logits from a llama.cpp
// build (the GGUF reference of record). Not part of the B-Line engine or its preview; it exists to
// generate reference dumps for tests/muse_ref.py --compare-ref / --report.
//
//   llama_dump --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --batch batch.tsv --max-new 48 \
//              --threads 64 --out-dir REFDIR [--ngl 0] [--n-ctx 8192]
//
// batch.tsv lines: name<TAB>token,token,... (the HF tokenizer ids incl BOS, from ref_dump_hf.py).
// Dump schema: {model, prompt, generated, n_vocab, steps:[{step,token,logit,full_row,top}],
//               full_logits_file (raw f32 rows), full_logits_rows}; one row per fed token (prompt, then
//               generated), row s = logits after tokens[0..s]; the last generated token also gets its row.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "llama.h"

namespace {

std::vector<int32_t> parse_tokens(const std::string &s) {
  std::vector<int32_t> out;
  size_t at = 0;
  while (at < s.size()) {
    const size_t comma = s.find(',', at);
    const std::string piece = s.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
    if (!piece.empty()) out.push_back(static_cast<int32_t>(std::stol(piece)));
    if (comma == std::string::npos) break;
    at = comma + 1;
  }
  return out;
}

struct Step {
  int32_t token;
  std::vector<float> logits;
};

void write_dump(const std::string &out_file, const std::string &model, const std::vector<int32_t> &prompt,
                const std::vector<int32_t> &generated, const std::vector<Step> &steps, int n_vocab, int top_k) {
  const std::string bin_file = out_file + ".logits.f32";
  std::FILE *fb = std::fopen(bin_file.c_str(), "wb");
  if (!fb) throw std::runtime_error("cannot write " + bin_file);
  for (const Step &s : steps) std::fwrite(s.logits.data(), sizeof(float), s.logits.size(), fb);
  std::fclose(fb);
  std::FILE *f = std::fopen(out_file.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + out_file);
  std::fprintf(f, "{\"model\":\"%s\",\"prompt\":[", model.c_str());
  for (size_t i = 0; i < prompt.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", prompt[i]);
  std::fprintf(f, "],\"generated\":[");
  for (size_t i = 0; i < generated.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", generated[i]);
  std::fprintf(f, "],\"n_vocab\":%d,\"steps\":[", n_vocab);
  std::vector<int32_t> idx;
  for (size_t i = 0; i < steps.size(); ++i) {
    const auto &lg = steps[i].logits;
    idx.resize(lg.size());
    for (size_t j = 0; j < lg.size(); ++j) idx[j] = static_cast<int32_t>(j);
    const size_t k = std::min<size_t>(static_cast<size_t>(top_k), lg.size());
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
      return lg[a] != lg[b] ? lg[a] > lg[b] : a < b;
    });
    std::fprintf(f, "%s{\"step\":%zu,\"token\":%d,\"logit\":%.6f,\"full_row\":%zu,\"top\":[", i ? "," : "", i, steps[i].token,
                 static_cast<double>(lg[idx[0]]), i);
    for (size_t j = 0; j < k; ++j) std::fprintf(f, "%s[%d,%.6f]", j ? "," : "", idx[j], static_cast<double>(lg[idx[j]]));
    std::fprintf(f, "]}");
  }
  std::fprintf(f, "],\"full_logits_file\":\"%s\",\"full_logits_rows\":%zu}\n", bin_file.c_str(), steps.size());
  std::fclose(f);
}

}  // namespace

int main(int argc, char **argv) {
  std::string model_path, batch_path, out_dir;
  int max_new = 0, threads = 64, ngl = 0, n_ctx = 8192, top_k = 64;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "--model") model_path = need();
    else if (a == "--batch") batch_path = need();
    else if (a == "--out-dir") out_dir = need();
    else if (a == "--max-new") max_new = std::stoi(need());
    else if (a == "--threads") threads = std::stoi(need());
    else if (a == "--ngl") ngl = std::stoi(need());
    else if (a == "--n-ctx") n_ctx = std::stoi(need());
    else if (a == "--top") top_k = std::stoi(need());
    else { std::fprintf(stderr, "usage: %s --model GGUF --batch tsv --out-dir DIR [--max-new N] [--threads N] [--ngl N] [--n-ctx N]\n", argv[0]); return 2; }
  }
  if (model_path.empty() || batch_path.empty() || out_dir.empty()) { std::fprintf(stderr, "missing --model/--batch/--out-dir\n"); return 2; }
  try {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    const auto t0 = std::chrono::steady_clock::now();
    llama_model *model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) throw std::runtime_error("llama_model_load_from_file failed");
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("llama_init_from_model failed");
    std::printf("llama.cpp reference: %s, n_vocab %d, n_ctx %d, threads %d, load %.1f s\n", model_path.c_str(), n_vocab, n_ctx, threads,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);

    std::ifstream bf(batch_path);
    if (!bf) throw std::runtime_error("cannot read " + batch_path);
    std::string line;
    auto decode_one = [&](llama_token tok, llama_pos pos) {
      llama_batch b;
      std::memset(&b, 0, sizeof(b));
      b.n_tokens = 1;
      b.token = &tok;
      b.pos = &pos;
      int32_t n_seq = 1;
      llama_seq_id seq = 0;
      llama_seq_id *seqp = &seq;
      b.n_seq_id = &n_seq;
      b.seq_id = &seqp;  // one sequence id, shared by the single token
      int8_t logits = 1;
      b.logits = &logits;
      const int rc = llama_decode(ctx, b);
      if (rc != 0) throw std::runtime_error("llama_decode returned " + std::to_string(rc));
      const float *l = llama_get_logits_ith(ctx, -1);
      if (!l) throw std::runtime_error("no logits");
      return std::vector<float>(l, l + n_vocab);
    };
    while (std::getline(bf, line)) {
      if (line.empty() || line[0] == '#') continue;
      const size_t tab = line.find('\t');
      if (tab == std::string::npos) continue;
      const std::string name = line.substr(0, tab);
      const std::vector<int32_t> prompt = parse_tokens(line.substr(tab + 1));
      llama_memory_clear(llama_get_memory(ctx), true);
      const auto t1 = std::chrono::steady_clock::now();
      std::vector<Step> steps;
      std::vector<float> row;
      int32_t pos = 0;
      for (int32_t t : prompt) {
        row = decode_one(t, pos++);
        steps.push_back({t, row});
      }
      const double pre_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
      std::vector<int32_t> generated;
      const auto t2 = std::chrono::steady_clock::now();
      for (int i = 0; i < max_new; ++i) {
        int32_t best = 0;
        for (int32_t j = 1; j < n_vocab; ++j)
          if (row[j] > row[best]) best = j;
        generated.push_back(best);
        row = decode_one(best, pos++);
        steps.push_back({best, row});
      }
      const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
      std::printf("[%s] P=%zu prefill %.2f s; greedy %d in %.2f s (%.2f s/tok); generated:", name.c_str(), prompt.size(), pre_s,
                  max_new, dec_s, dec_s / std::max(max_new, 1));
      for (int32_t t : generated) std::printf(" %d", t);
      std::printf("\n");
      std::fflush(stdout);
      write_dump(out_dir + "/" + name + ".json", model_path, prompt, generated, steps, n_vocab, top_k);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
