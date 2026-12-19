// xenithium-muse-gpu: the B70 (SYCL) forward of Muse-Glimmer-1.5-30B (text only) from the B-Line dense W4
// `muse-text-w4g32` pack. One Arc Pro B70, one sequence, F32 KV, greedy decode; the prompt runs as causal chunks.
//
//   xenithium-muse-gpu --model PACK --validate
//   xenithium-muse-gpu --model PACK --prompt "Once upon a time" [--max-new 64] [--prefill-chunk 64]
//   xenithium-muse-gpu --model PACK --chat "What is 17*23?" [--system S] [--effort xhigh]
//   xenithium-muse-gpu --model PACK --tokens 200000,1,2 --max-new 8 --out dump.json
//   xenithium-muse-gpu --model PACK --batch prompts.tsv --max-new 48 --out-dir DIR [--ref-dir DIR]
// Dumps have the M1 reference dump's schema (tests/muse_ref.py --compare-ref) so the GPU logits compare directly.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "xenithium/arch/muse/config.hpp"
#include "xenithium/arch/muse/gpu_model.hpp"
#include "xenithium/text/jinja.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

namespace muse = xenithium::arch::muse;
namespace text = xenithium::text;
namespace json = xenithium::json;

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

void usage(const char *a0) {
  std::fprintf(stderr,
               "usage: %s --model PACK [--validate]\n"
               "          --prompt TEXT [--max-new N] | --chat TEXT [--system S] [--effort low|medium|high|xhigh]\n"
               "          | --tokens 200000,1,2 [--max-new N] | --batch FILE [--ref-dir DIR]\n"
               "       options: --out FILE --out-dir DIR --max-context N --prefill-chunk N --top K --quiet\n",
               a0);
}

std::string read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool render_chat(const std::string &model_dir, const std::string &user, const std::string &system, const std::string &effort,
                 std::string &out, std::string &err) {
  json::Value globals;
  const std::string tpl_text = text::jinja::load_chat_template(model_dir, &globals);
  if (tpl_text.empty()) {
    err = "the pack ships no chat template";
    return false;
  }
  auto tpl = text::jinja::Template::parse(tpl_text, &err);
  if (!tpl) return false;
  json::Value ctx = globals;
  json::Value msgs = json::Value::array();
  if (!system.empty()) {
    json::Value m = json::Value::object();
    m.set("role", json::Value::string("system"));
    m.set("content", json::Value::string(system));
    msgs.push(std::move(m));
  }
  {
    json::Value m = json::Value::object();
    m.set("role", json::Value::string("user"));
    m.set("content", json::Value::string(user));
    msgs.push(std::move(m));
  }
  ctx.set("messages", std::move(msgs));
  ctx.set("tools", json::Value());
  ctx.set("add_generation_prompt", json::Value::boolean(true));
  if (!effort.empty()) ctx.set("reasoning_effort", json::Value::string(effort));
  return tpl->render(ctx, out, err);
}

struct Step {
  int32_t token = 0;
  std::vector<float> logits;
  int32_t argmax = 0;
  float top_logit = 0.0f;
};

void write_dump(const std::string &out_file, const std::vector<int32_t> &prompt, const std::vector<int32_t> &generated,
                const std::vector<Step> &steps, int n_vocab, int top_k, const std::string &model_dir) {
  const std::string bin_file = out_file + ".logits.f32";
  std::FILE *fb = std::fopen(bin_file.c_str(), "wb");
  if (!fb) throw std::runtime_error("cannot write " + bin_file);
  for (const Step &s : steps) std::fwrite(s.logits.data(), sizeof(float), s.logits.size(), fb);
  std::fclose(fb);
  std::FILE *f = std::fopen(out_file.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + out_file);
  std::fprintf(f, "{\"model\":\"%s\",\"prompt\":[", model_dir.c_str());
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
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) { return lg[a] != lg[b] ? lg[a] > lg[b] : a < b; });
    std::fprintf(f, "%s{\"step\":%zu,\"token\":%d,\"logit\":%.6f,\"full_row\":%zu,\"top\":[", i ? "," : "", i, steps[i].token,
                 static_cast<double>(lg[idx[0]]), i);
    for (size_t j = 0; j < k; ++j) std::fprintf(f, "%s[%d,%.6f]", j ? "," : "", idx[j], static_cast<double>(lg[idx[j]]));
    std::fprintf(f, "]}");
  }
  std::fprintf(f, "],\"full_logits_file\":\"%s\",\"full_logits_rows\":%zu}\n", bin_file.c_str(), steps.size());
  std::fclose(f);
}

struct Job {
  std::string name;
  std::vector<int32_t> tokens;
  bool teacher_force = false;
};

void run_job(muse::GpuModel &m, const Job &job, int max_new, int top_k, const std::string &out_file, bool quiet, const std::string &model_dir,
             const text::Tokenizer *tok) {
  const auto &cfg = m.config();
  std::vector<Step> steps;
  std::vector<int32_t> generated;
  std::vector<int32_t> prompt = job.tokens;
  m.reset();
  double prompt_s = 0.0, decode_s = 0.0;
  {
    const auto t0 = std::chrono::steady_clock::now();
    auto rows = m.forward(job.tokens);
    prompt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (size_t i = 0; i < rows.size(); ++i) {
      Step s;
      s.token = job.tokens[i];
      s.logits = std::move(rows[i]);
      s.argmax = muse::GpuModel::argmax(s.logits);
      s.top_logit = s.logits[static_cast<size_t>(s.argmax)];
      steps.push_back(std::move(s));
    }
  }
  const int64_t gen_from = static_cast<int64_t>(job.tokens.size()) - 1;
  std::vector<int32_t> teacher_tokens;
  if (job.teacher_force) {
    for (int64_t s = gen_from + 1; s < static_cast<int64_t>(steps.size()) && (int)(s - gen_from) <= max_new; ++s)
      teacher_tokens.push_back(steps[static_cast<size_t>(s)].token);
    generated = teacher_tokens;
  } else {
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < max_new; ++i) {
      const int32_t next = steps.back().argmax;
      generated.push_back(next);
      auto row = m.forward({next});
      Step s;
      s.token = next;
      s.logits = std::move(row[0]);
      s.argmax = muse::GpuModel::argmax(s.logits);
      s.top_logit = s.logits[static_cast<size_t>(s.argmax)];
      steps.push_back(std::move(s));
      if (!quiet && max_new >= 16 && ((i + 1) % 8 == 0 || i + 1 == max_new)) {
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
        std::printf("  ... %sdecode %d/%d (%.1f s, %.3f s/tok, %.1f tok/s)\n", job.name.empty() ? "" : (job.name + " ").c_str(), i + 1,
                    max_new, el, el / (i + 1), (i + 1) / el);
        std::fflush(stdout);
      }
    }
    decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  }
  if (!quiet) {
    if (!job.name.empty()) std::printf("[%s] ", job.name.c_str());
    std::printf("prompt: %zu tokens in %.2f s (%.3f s/tok)\n", job.tokens.size(), prompt_s, prompt_s / std::max<size_t>(job.tokens.size(), 1));
    if (!job.teacher_force) {
      std::printf("greedy: %d tokens in %.2f s (%.3f s/tok, %.1f tok/s)\n", max_new, decode_s, decode_s / std::max(max_new, 1),
                  max_new / std::max(decode_s, 1e-9));
    }
    std::printf("generated:");
    for (int32_t t : generated) std::printf(" %d", t);
    std::printf("\n");
    if (tok) {
      std::string txt;
      for (int32_t t : generated) tok->decode_piece(t, txt, true);
      std::printf("generated text: %s\n", txt.c_str());
    }
    std::fflush(stdout);
  }
  if (!out_file.empty()) {
    write_dump(out_file, prompt, generated, steps, cfg.vocab, top_k, model_dir);
    if (!quiet) std::printf("wrote %s (+ %s, %zu rows)\n", out_file.c_str(), (out_file + ".logits.f32").c_str(), steps.size());
  }
}

}  // namespace

int main(int argc, char **argv) {
  std::string model, prompt, chat, system, effort, tokens_arg, out_path, batch_path, out_dir, ref_dir;
  int max_new = 0, top_k = 64, prefill_chunk = 64;
  int64_t max_context = 8192;
  bool validate = false, quiet = false;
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
    else if (a == "--prompt") prompt = need("--prompt");
    else if (a == "--chat") chat = need("--chat");
    else if (a == "--system") system = need("--system");
    else if (a == "--effort") effort = need("--effort");
    else if (a == "--tokens") tokens_arg = need("--tokens");
    else if (a == "--max-new") max_new = std::stoi(need("--max-new"));
    else if (a == "--out") out_path = need("--out");
    else if (a == "--batch") batch_path = need("--batch");
    else if (a == "--out-dir") out_dir = need("--out-dir");
    else if (a == "--ref-dir") ref_dir = need("--ref-dir");
    else if (a == "--max-context") max_context = std::stoll(need("--max-context"));
    else if (a == "--prefill-chunk") prefill_chunk = std::stoi(need("--prefill-chunk"));
    else if (a == "--top") top_k = std::stoi(need("--top"));
    else if (a == "--quiet") quiet = true;
    else if (a == "--validate") validate = true;
    else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
    else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); usage(argv[0]); return 2; }
  }
  if (model.empty()) { usage(argv[0]); return 2; }

  try {
    if (validate) {
      const auto errs = muse::GpuModel::validate(model);
      const auto cfg = muse::Config::load(model);
      std::printf("config: layers=%d local=%d global=%d hidden=%d heads=%d/%d head_dim=%d ffn=%d vocab=%d window=%d rope_theta=%.0f\n", cfg.layers,
                  cfg.n_local, cfg.n_global, cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.intermediate, cfg.vocab, cfg.sliding_window,
                  cfg.rope_theta);
      std::printf("pattern:");
      for (int i = 0; i < cfg.layers; ++i) std::printf("%c", cfg.local[static_cast<size_t>(i)] ? 'L' : 'G');
      std::printf("\n");
      if (errs.empty()) {
        std::printf("validate: OK (all w4g32 GPU-path tensors present with the expected shape and dtype)\n");
        return 0;
      }
      std::printf("validate: %zu problems\n", errs.size());
      for (size_t i = 0; i < errs.size() && i < 40; ++i) std::printf("  %s\n", errs[i].c_str());
      return 1;
    }

    const bool need_tok = !prompt.empty() || !chat.empty();
    text::Tokenizer tok;
    std::string tok_err;
    bool have_tok = tok.load(model, tok_err);
    if (need_tok && !have_tok) {
      std::fprintf(stderr, "tokenizer: %s\n", tok_err.c_str());
      return 2;
    }

    std::vector<Job> jobs;
    if (!batch_path.empty()) {
      std::ifstream bf(batch_path);
      if (!bf) { std::fprintf(stderr, "cannot read %s\n", batch_path.c_str()); return 2; }
      std::string line;
      while (std::getline(bf, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) { std::fprintf(stderr, "batch line without a TAB: %s\n", line.c_str()); return 2; }
        Job j;
        j.name = line.substr(0, tab);
        if (!ref_dir.empty()) {
          const std::string rp = ref_dir + "/" + j.name + ".json";
          json::Value ref;
          std::string rerr;
          const std::string rtext = read_file(rp);
          if (rtext.empty() || !json::parse(rtext, ref, &rerr)) {
            if (!quiet) std::printf("[%s] no reference dump at %s; skipped\n", j.name.c_str(), rp.c_str());
            continue;
          }
          const json::Value *pr = ref.get_array("prompt"), *ge = ref.get_array("generated");
          if (!pr || !ge) { std::fprintf(stderr, "%s: not a reference dump\n", rp.c_str()); return 2; }
          for (const json::Value &v : pr->arr) j.tokens.push_back(static_cast<int32_t>(std::stol(v.str)));
          for (const json::Value &v : ge->arr) j.tokens.push_back(static_cast<int32_t>(std::stol(v.str)));
          j.teacher_force = true;
        } else {
          j.tokens = parse_tokens(line.substr(tab + 1));
          if (j.tokens.empty()) { std::fprintf(stderr, "batch line with no tokens: %s\n", line.c_str()); return 2; }
        }
        jobs.push_back(std::move(j));
      }
      if (jobs.empty()) { std::fprintf(stderr, "no jobs in %s\n", batch_path.c_str()); return 2; }
    } else if (!prompt.empty() || !chat.empty()) {
      std::string text_in;
      if (!chat.empty()) {
        std::string rerr;
        if (!render_chat(model, chat, system, effort, text_in, rerr)) {
          std::fprintf(stderr, "chat template: %s\n", rerr.c_str());
          return 2;
        }
        std::printf("chat prompt (%zu chars):\n%s\n---\n", text_in.size(), text_in.c_str());
      } else {
        text_in = prompt;
      }
      const int32_t bos = muse::Config::load(model).bos_token_id;
      Job j;
      j.tokens = tok.encode(text_in);
      if (j.tokens.empty() || j.tokens.front() != bos) j.tokens.insert(j.tokens.begin(), bos);
      jobs.push_back(std::move(j));
    } else if (!tokens_arg.empty()) {
      Job j;
      j.tokens = parse_tokens(tokens_arg);
      if (j.tokens.empty()) { std::fprintf(stderr, "no --tokens given\n"); return 2; }
      jobs.push_back(std::move(j));
    } else {
      std::fprintf(stderr, "nothing to do: --prompt, --chat, --tokens or --batch\n");
      return 2;
    }
    if (max_new < 0) max_new = 0;

    muse::GpuOptions opts;
    opts.max_context = max_context;
    opts.prefill_chunk = prefill_chunk;
    opts.quiet = quiet;
    const auto t0 = std::chrono::steady_clock::now();
    muse::GpuModel m = muse::GpuModel::open(model, opts);
    const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const auto &st = m.stats();
    const auto &cfg = m.config();
    if (!quiet) {
      std::printf("model: %s pack, LLM %.2f B params, %.2f GB weights, %.2f GB on card; %d layers = %d local (window %d, RoPE theta %.0f) + %d global "
                  "(NoPE); KV %.0f MB (F32, max_context %lld); prefill chunk %d; open %.1f s\n",
                  st.format.c_str(), st.parameters / 1e9, st.weight_bytes / 1e9, st.device_bytes / 1e9, st.layers, st.local_layers, cfg.sliding_window,
                  cfg.rope_theta, st.global_layers, st.kv_bytes / 1e6, static_cast<long long>(opts.max_context), opts.prefill_chunk, open_s);
      std::fflush(stdout);
    }
    const bool use_tok = have_tok;
    for (const Job &job : jobs) {
      std::string out_file;
      if (!batch_path.empty()) {
        if (!out_dir.empty()) out_file = out_dir + "/" + job.name + ".json";
      } else {
        out_file = out_path;
      }
      run_job(m, job, job.teacher_force ? 1000000 : max_new, top_k, out_file, quiet, model, use_tok ? &tok : nullptr);
    }
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
