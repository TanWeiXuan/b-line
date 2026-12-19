// xenithium-nemo-forward: CPU (host) forward of the nemo arch: the reference forward of the
// M1 port and the user-facing CPU preview.
// Host only; no card. Reads a Mistral-format checkpoint directory (params.json +
// consolidated-*.safetensors + tekken.json), runs greedy generation from a text prompt
// (--prompt: Tekken tokenizer, BOS added, generated ids detokenized) or from explicit token
// ids, and can dump per-step logits for comparison with the llama.cpp reference.
//
// Defaults: Q8_0 dense weights (the reference GGUF's own dense format) and preloaded MXFP4
// experts when the machine has the RAM for them (MemAvailable >= 80 GB; --no-preload-experts
// reads the selected experts from disk instead). --bf16-dense runs the original BF16 dense
// weights through the F32 path.
//
//   xenithium-nemo-forward --model DIR --validate
//   xenithium-nemo-forward --model DIR --prompt "text" --encode   (token ids only; no weights read)
//   xenithium-nemo-forward --model DIR --prompt "The capital of France is" --max-new 32
//   xenithium-nemo-forward --model DIR --prompt-file prompt.txt --max-new 32
//   xenithium-nemo-forward --model DIR --tokens 1,5,3 --max-new 8 [--out dump.json]
//                          [--threads N] [--kv-f16 0|1] [--preload-experts|--no-preload-experts]
//                          [--max-context N] [--bf16-dense] [--q8-dense]
//                          [--expert-override DIR] (reference-mode routed experts; ref_experts_from_gguf.py)
//   xenithium-nemo-forward --model DIR --batch prompts.tsv --max-new 48 --out-dir DIR
//                          ... (one model load; each line: name<TAB>tok,tok,...; writes DIR/name.json)
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "xenithium/arch/nemo/config.hpp"
#include "xenithium/arch/nemo/model.hpp"
#include "xenithium/arch/nemo/tekken.hpp"

namespace nemo = xenithium::arch::nemo;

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

// MemAvailable in GiB (-1 when /proc/meminfo cannot be read). Decides the default of
// --preload-experts: the 47.9 GB of MXFP4 expert bytes are kept in RAM when they fit
// beside the dense weights and the running system; else each token reads its 10 experts per
// layer from the checkpoint files.
long long mem_available_gb() {
  std::ifstream f("/proc/meminfo");
  std::string key;
  while (f >> key) {
    if (key == "MemAvailable:") {
      long long kb = 0;
      f >> kb;
      return kb / (1024 * 1024);
    }
    std::string rest;
    std::getline(f, rest);
  }
  return -1;
}

void usage(const char *argv0, const char *prog2) {
  std::fprintf(stderr,
               "usage: %s --model DIR [--validate] [--prompt TEXT | --prompt-file FILE | --tokens 1,2,3] [--max-new N] [--out FILE]\n"
               "          [--threads N] [--kv-f16 0|1] [--preload-experts|--no-preload-experts] [--max-context N] [--bf16-dense]\n"
               "       %s --model DIR --batch FILE --max-new N [--out-dir DIR] (same options; lines: name<TAB>tok,tok,...)\n",
               argv0, prog2 ? prog2 : argv0);
}

}  // namespace

int main(int argc, char **argv) {
  std::string model, tokens_arg, prompt_text, prompt_file, out_path, batch_path, out_dir, override_dir;
  int max_new = 0;
  int threads = 0;
  int kv_f16 = 1;
  int max_context = 2048;
  bool validate = false, preload = false, q8_dense = true, encode_only = false;
  int preload_mode = 0;  // 0 = auto (MemAvailable), 1 = on, -1 = off
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char *what) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", what);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model") model = need("--model");
    else if (a == "--tokens") tokens_arg = need("--tokens");
    else if (a == "--prompt") prompt_text = need("--prompt");
    else if (a == "--prompt-file") prompt_file = need("--prompt-file");
    else if (a == "--max-new") max_new = std::stoi(need("--max-new"));
    else if (a == "--out") out_path = need("--out");
    else if (a == "--batch") batch_path = need("--batch");
    else if (a == "--expert-override") override_dir = need("--expert-override");
    else if (a == "--out-dir") out_dir = need("--out-dir");
    else if (a == "--threads") threads = std::stoi(need("--threads"));
    else if (a == "--kv-f16") kv_f16 = std::stoi(need("--kv-f16"));
    else if (a == "--max-context") max_context = std::stoi(need("--max-context"));
    else if (a == "--preload-experts") preload_mode = 1;
    else if (a == "--no-preload-experts") preload_mode = -1;
    else if (a == "--q8-dense") q8_dense = true;
    else if (a == "--bf16-dense") q8_dense = false;
    else if (a == "--encode") encode_only = true;
    else if (a == "--validate") validate = true;
    else if (a == "-h" || a == "--help") { usage(argv[0], argv[0]); return 0; }
    else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); usage(argv[0], argv[0]); return 2; }
  }
  if (model.empty()) { usage(argv[0], argv[0]); return 2; }

  try {
    if (validate) {
      const auto errs = nemo::Model::validate(model);
      const auto cfg = nemo::Config::load(model);
      std::printf("config: blocks=%zu gdp=%d full=%d moe=%d dense=%d dim=%d vocab=%d streams=%d\n", cfg.blocks.size(), cfg.n_gdp,
                  cfg.n_full, cfg.n_moe, cfg.n_dense, cfg.dim, cfg.vocab, cfg.n_streams);
      for (const auto &b : cfg.blocks)
        std::printf("  block %2zu: %s hf=%2d ffn=%-5s hf_ffn=%2d\n", static_cast<size_t>(&b - cfg.blocks.data()),
                    b.mixer == nemo::Mixer::gdp ? "gdp " : "full", b.hf_mixer,
                    b.ffn == nemo::Ffn::dense ? "dense" : b.ffn == nemo::Ffn::moe ? "moe" : "none", b.hf_ffn);
      if (errs.empty()) {
        std::printf("validate: OK (all M1 tensors present with the expected shape and dtype)\n");
        return 0;
      }
      std::printf("validate: %zu problems\n", errs.size());
      for (size_t i = 0; i < errs.size() && i < 40; ++i) std::printf("  %s\n", errs[i].c_str());
      return 1;
    }

    std::vector<std::pair<std::string, std::vector<int32_t>>> jobs;
    std::unique_ptr<nemo::Tekken> tekken;
    bool text_mode = false;
    std::string prompt_echo;
    if (!prompt_text.empty() || !prompt_file.empty()) {
      if (!batch_path.empty() || !tokens_arg.empty()) {
        std::fprintf(stderr, "--prompt/--prompt-file excludes --tokens/--batch\n");
        return 2;
      }
      std::string text = prompt_text;
      if (!prompt_file.empty()) {
        std::ifstream pf(prompt_file, std::ios::binary);
        if (!pf) { std::fprintf(stderr, "cannot read %s\n", prompt_file.c_str()); return 2; }
        std::ostringstream ss;
        ss << pf.rdbuf();
        text = ss.str();
        // A prompt file's trailing line break is not part of the prompt (the reference
        // batch was built this way: p06 "...Spanish:\n\n" -> "...Spanish:").
        while (!text.empty() && text.back() == '\n') text.pop_back();
      }
      tekken = std::make_unique<nemo::Tekken>();
      std::string terr;
      if (!tekken->load(model, terr)) {
        std::fprintf(stderr, "tokenizer: %s\n", terr.c_str());
        return 2;
      }
      auto ids = tekken->encode(text, /*add_bos=*/true, /*parse_special=*/true);
      if (encode_only) {
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
        std::printf("\n");
        return 0;
      }
      prompt_echo = text;
      jobs.emplace_back("", std::move(ids));
      text_mode = true;
      if (max_new <= 0) max_new = 32;
    } else if (!batch_path.empty()) {
      std::ifstream bf(batch_path);
      if (!bf) { std::fprintf(stderr, "cannot read %s\n", batch_path.c_str()); return 2; }
      std::string line;
      while (std::getline(bf, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) { std::fprintf(stderr, "batch line without a TAB: %s\n", line.c_str()); return 2; }
        auto toks = parse_tokens(line.substr(tab + 1));
        if (toks.empty()) { std::fprintf(stderr, "batch line with no tokens: %s\n", line.c_str()); return 2; }
        jobs.emplace_back(line.substr(0, tab), std::move(toks));
      }
      if (jobs.empty()) { std::fprintf(stderr, "empty batch %s\n", batch_path.c_str()); return 2; }
    } else {
      jobs.emplace_back("", parse_tokens(tokens_arg));
      if (jobs.back().second.empty()) { std::fprintf(stderr, "no --tokens given\n"); return 2; }
    }

    // Preload default: on when the 47.9 GB of routed-expert bytes fit in available RAM.
    if (preload_mode == 0) {
      const long long avail = mem_available_gb();
      preload = avail >= 80;
      std::printf("experts: preload %s (auto: MemAvailable %lld GB; --no-preload-experts reads each token's experts from disk)\n",
                  preload ? "on" : "off", avail);
    } else {
      preload = preload_mode > 0;
    }
    if (tekken) std::printf("tokenizer: tekken.json (%d tokens, BOS %d)\n", tekken->vocab_size(), tekken->bos_id());

    nemo::ModelOptions opts;
    opts.threads = threads;
    opts.kv_f16 = kv_f16 != 0;
    opts.preload_experts = preload;
    opts.max_context = max_context;
    opts.q8_dense = q8_dense;
    opts.expert_override_dir = override_dir;
    const auto t0 = std::chrono::steady_clock::now();
    nemo::Model m = nemo::Model::open(model, opts);
    const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto &st = m.stats();
    const auto &cfg = m.config();
    std::printf("model: blocks=%d gdp=%d full=%d moe=%d dense=%d dim=%d vocab=%d streams=%d threads=%d kv=%s dense=%s preload=%d\n",
                st.blocks, st.gdp_layers, st.full_layers, st.moe_layers, st.dense_layers, cfg.dim, cfg.vocab, cfg.n_streams,
                opts.threads > 0 ? opts.threads : 0, opts.kv_f16 ? "f16" : "f32", q8_dense ? "Q8_0" : "BF16", preload ? 1 : 0);
    if (!override_dir.empty()) std::printf("experts: override from %s for the layers that have a file there\n", override_dir.c_str());
    std::printf("weights: %.2f GB dense resident + %.2f GB MXFP4 experts (%s); %.2f B params; open %.1f s\n",
                st.dense_bytes / 1e9, st.expert_bytes / 1e9, preload ? "preloaded" : "on demand", st.parameters / 1e9, open_s);
    std::fflush(stdout);

    struct Step {
      int32_t token;
      std::vector<float> logits;
    };

    for (const auto &job : jobs) {
      const std::string &name = job.first;
      const auto &tokens = job.second;
      std::string out_file;
      if (!batch_path.empty()) {
        if (!out_dir.empty()) out_file = out_dir + "/" + name + ".json";
      } else {
        out_file = out_path;
      }
      std::vector<Step> steps;
      std::vector<int32_t> generated;
      const auto t1 = std::chrono::steady_clock::now();
      m.reset();
      // prompt: teacher forcing, one logits row per prompt position
      for (int32_t tok : tokens) steps.push_back({tok, m.forward({tok})});
      const double prompt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
      // greedy decode
      const auto t2 = std::chrono::steady_clock::now();
      for (int i = 0; i < max_new; ++i) {
        const int32_t next = nemo::Model::argmax(steps.back().logits);
        // A text prompt stops at EOS (</s>, id 2) and does not print it; the dump modes keep
        // the reference's exact token sequence (the 8 reference prompts never hit EOG).
        if (text_mode && next == nemo::Tekken::kEos) break;
        generated.push_back(next);
        steps.push_back({next, m.forward({next})});
        if (max_new >= 16 && ((i + 1) % 8 == 0 || i + 1 == max_new)) {
          const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
          std::printf("  ... %sdecode %d/%d (%.1f s, %.2f s/tok)\n", name.empty() ? "" : (name + " ").c_str(), i + 1, max_new, el, el / (i + 1));
          std::fflush(stdout);
        }
      }
      const double decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();

      if (!name.empty()) std::printf("[%s] ", name.c_str());
      std::printf("prompt: %zu tokens in %.2f s (%.2f s/tok)\n", tokens.size(), prompt_s, prompt_s / std::max<size_t>(tokens.size(), 1));
      if (generated.size() > 0)
        std::printf("greedy: %zu tokens in %.2f s (%.2f s/tok)\n", generated.size(), decode_s, decode_s / generated.size());
      if (text_mode && tekken) {
        // A text prompt: the prompt, the generated text, timings. (--out still writes the
        // reference-shaped JSON + logits dump; --tokens/--batch keep the id lists below.)
        std::printf("--- prompt ---\n%s\n--- generated ---\n%s\n--- end ---\n", prompt_echo.c_str(),
                    tekken->decode(generated).c_str());
      } else {
        std::printf("prompt tokens:");
        for (int32_t t : tokens) std::printf(" %d", t);
        std::printf("\ngenerated:");
        for (int32_t t : generated) std::printf(" %d", t);
        std::printf("\n");
      }
      if (batch_path.empty() && !text_mode) {
        for (size_t i = 0; i < steps.size(); ++i) {
          const auto &lg = steps[i].logits;
          int32_t a1 = 0, a2 = 1;
          if (lg[a2] > lg[a1]) std::swap(a1, a2);
          for (int32_t j = 2; j < static_cast<int32_t>(lg.size()); ++j)
            if (lg[j] > lg[a1]) { a2 = a1; a1 = j; } else if (lg[j] > lg[a2]) a2 = j;
          std::printf("  step %2zu tok=%6d argmax=%6d (%.4f) 2nd=%6d (%.4f) max=%.4f min=%.4f\n", i, steps[i].token, a1, lg[a1], a2,
                      lg[a2], lg[a1], *std::min_element(lg.begin(), lg.end()));
        }
      }

      if (!out_file.empty()) {
        // Full f32 logits as raw binary (one row per step: prompt positions, then generated
        // steps) and a compact JSON with the top-32 per row - the reference dump's shape, so
        // tests/nemo_ref.py --compare-ref compares the two directly.
        const std::string bin_file = out_file + ".logits.f32";
        std::FILE *fb = std::fopen(bin_file.c_str(), "wb");
        if (!fb) { std::fprintf(stderr, "cannot write %s\n", bin_file.c_str()); return 1; }
        for (const auto &st : steps) std::fwrite(st.logits.data(), sizeof(float), st.logits.size(), fb);
        std::fclose(fb);
        std::FILE *f = std::fopen(out_file.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "cannot write %s\n", out_file.c_str()); return 1; }
        std::fprintf(f, "{\"prompt\":[");
        for (size_t i = 0; i < tokens.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", tokens[i]);
        std::fprintf(f, "],\"generated\":[");
        for (size_t i = 0; i < generated.size(); ++i) std::fprintf(f, "%s%d", i ? "," : "", generated[i]);
        std::fprintf(f, "],\"n_vocab\":%d,\"steps\":[", static_cast<int>(cfg.vocab));
        for (size_t i = 0; i < steps.size(); ++i) {
          const auto &lg = steps[i].logits;
          std::vector<int32_t> idx(lg.size());
          for (size_t j = 0; j < lg.size(); ++j) idx[j] = static_cast<int32_t>(j);
          const size_t k = std::min<size_t>(32, lg.size());
          std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
            return lg[a] != lg[b] ? lg[a] > lg[b] : a < b;
          });
          std::fprintf(f, "%s{\"step\":%zu,\"token\":%d,\"logit\":%.6f,\"full_row\":%zu,\"top\":[", i ? "," : "", i, steps[i].token,
                       static_cast<double>(lg[idx[0]]), i);
          for (size_t j = 0; j < k; ++j)
            std::fprintf(f, "%s[%d,%.6f]", j ? "," : "", idx[j], static_cast<double>(lg[idx[j]]));
          std::fprintf(f, "]}");
        }
        std::fprintf(f, "],\"full_logits_file\":\"%s\",\"full_logits_rows\":%zu}\n", bin_file.c_str(), steps.size());
        std::fclose(f);
        std::printf("wrote %s (+ %s, %zu rows)\n", out_file.c_str(), bin_file.c_str(), steps.size());
      }
      std::fflush(stdout);
    }
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
