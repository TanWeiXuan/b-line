// xenithium-muse-engine: the engine-path forward of Muse-Glimmer-1.5-30B (text only) on one Arc Pro B70: the
// checkpoint's W4 ct_zp g32 pack loaded through the engine's DenseStore, every projection and the head on the
// engine's W4 XMX GEMMs (w4a16_gemm_rows / w4a16_gemm_pf), the gated GQA / norms / SwiGLU kernels in
// src/arch/muse/engine_kernels.cpp. Greedy decode; dumps use the M1 reference dump schema (tests/muse_ref.py).
//
//   xenithium-muse-engine --model PACK --validate
//   xenithium-muse-engine --model PACK --prompt "..." [--max-new 32] [--prefill-chunk 256] [--context 8192]
//   xenithium-muse-engine --model PACK --batch prompts.tsv --max-new 48 --out-dir DIR [--ref-dir DIR]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "xenithium/arch/muse/arch.hpp"
#include "xenithium/arch/muse/config.hpp"
#include "xenithium/arch/muse/engine_model.hpp"
#include "xenithium/model/arch.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/config.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "xenithium/serve/backend.hpp"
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
               "          --prompt TEXT [--max-new N] | --chat TEXT [--system S] [--effort E] | --tokens a,b,c [--max-new N]\n"
               "          | --batch FILE [--ref-dir DIR]\n"
               "       options: --out FILE --out-dir DIR --context N --prefill-chunk N --top K --quiet [--plan] [--chunked]\n",
               a0);
}

std::string read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct Step {
  int32_t token = 0;
  std::vector<float> logits;
  int32_t argmax = 0;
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

bool g_chunked = false;  // --chunked: a dump with chunked prefill (only the chunk's last row per call)

void run_job(muse::EngineModel &m, const Job &job, int max_new, int top_k, const std::string &out_file, bool quiet, const std::string &model_dir,
             const text::Tokenizer *tok) {
  const auto &cfg = m.config();
  // every prompt row's logits are needed for a dump; a chunked prefill call returns only its last row
  const int chunk = (out_file.empty() || g_chunked) ? m.prefill_chunk() : 1;
  std::vector<Step> steps;
  std::vector<int32_t> generated;
  std::vector<int32_t> prompt = job.tokens;
  m.begin(0);
  double prompt_s = 0.0, decode_s = 0.0;
  {
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t at = 0; at < job.tokens.size(); at += static_cast<size_t>(chunk)) {
      const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk), job.tokens.size() - at));
      m.prefill(0, job.tokens.data() + at, n, static_cast<int32_t>(at + static_cast<size_t>(n) < job.tokens.size() ? job.tokens[at + static_cast<size_t>(n)] : -1));
      std::vector<float> row;
      m.prefill_logits(row);
      Step s;
      s.token = job.tokens[at + static_cast<size_t>(n) - 1];
      s.logits = std::move(row);
      s.argmax = static_cast<int32_t>(std::max_element(s.logits.begin(), s.logits.end()) - s.logits.begin());
      steps.push_back(std::move(s));
    }
    prompt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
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
      const int32_t feed = next;
      m.step({0}, &feed);
      std::vector<float> row;
      m.logits(1, row);
      Step s;
      s.token = next;
      s.logits = std::move(row);
      s.argmax = static_cast<int32_t>(std::max_element(s.logits.begin(), s.logits.end()) - s.logits.begin());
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
    std::printf("prompt: %zu tokens in %.2f s (%.3f s/tok, %.1f tok/s, chunk %d)\n", job.tokens.size(), prompt_s,
                prompt_s / std::max<size_t>(job.tokens.size(), 1), job.tokens.size() / std::max(prompt_s, 1e-9), chunk);
    if (!job.teacher_force)
      std::printf("greedy: %d tokens in %.2f s (%.3f s/tok, %.1f tok/s)\n", max_new, decode_s, decode_s / std::max(max_new, 1),
                  max_new / std::max(decode_s, 1e-9));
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

// Teacher-forced parity over `chunk`-row calls: rows are produced by prefill calls only (the reference dumps' rows
// are prompt[0..s] for s < P, then prompt + generated[0..]); a chunk of rows of ONE call returns only the last row,
// so teacher-forcing feeds one row per call.
void run_tf(muse::EngineModel &m, const Job &job, const std::string &out_file, int top_k, bool quiet, const std::string &model_dir,
            const text::Tokenizer *tok) {
  (void)tok;
  const auto &cfg = m.config();
  std::vector<Step> steps;
  m.begin(0);
  for (size_t i = 0; i < job.tokens.size(); ++i) {
    const int32_t t = job.tokens[i];
    m.prefill(0, &t, 1, -1);
    std::vector<float> row;
    m.prefill_logits(row);
    Step s;
    s.token = t;
    s.logits = std::move(row);
    s.argmax = static_cast<int32_t>(std::max_element(s.logits.begin(), s.logits.end()) - s.logits.begin());
    steps.push_back(std::move(s));
  }
  if (!quiet) std::printf("[%s] teacher-forced: %zu rows\n", job.name.c_str(), steps.size());
  if (!out_file.empty()) write_dump(out_file, job.tokens, {}, steps, cfg.vocab, top_k, model_dir);
}

}  // namespace

int main(int argc, char **argv) {
  std::string model, prompt, chat, system, effort, tokens_arg, out_path, batch_path, out_dir, ref_dir;
  int max_new = 0, top_k = 64, prefill_chunk = 256;
  int64_t context = 8192;
  bool validate = false, quiet = false, plan = false, chunked = false;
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
    else if (a == "--context") context = std::stoll(need("--context"));
    else if (a == "--prefill-chunk") prefill_chunk = std::stoi(need("--prefill-chunk"));
    else if (a == "--top") top_k = std::stoi(need("--top"));
    else if (a == "--quiet") quiet = true;
    else if (a == "--validate") validate = true;
    else if (a == "--plan") plan = true;
    else if (a == "--chunked") chunked = true;
    else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
    else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); usage(argv[0]); return 2; }
  }
  if (model.empty()) { usage(argv[0]); return 2; }
  g_chunked = chunked;
  try {
    const auto mc = xenithium::model::ModelConfig::load(model);
    const auto arch = xenithium::model::open_arch(mc);
    if (validate) {
      const auto ck = xenithium::model::Checkpoint::open(model, false);
      std::vector<std::string> warnings;
      const auto bad = arch->validate(ck, &warnings);
      std::printf("arch: %s\n%s\n", std::string(arch->id()).c_str(), arch->describe().c_str());
      for (const auto &w : warnings) std::printf("warning: %s\n", w.c_str());
      if (bad.empty()) {
        std::printf("validate: OK (the pack has every engine-path tensor with the expected shape and dtype)\n");
        return 0;
      }
      std::printf("validate: %zu problems\n", bad.size());
      for (size_t i = 0; i < bad.size() && i < 40; ++i) std::printf("  %s\n", bad[i].c_str());
      return 1;
    }
    if (plan) {
      const auto ck = xenithium::model::Checkpoint::open(model, false);
      xenithium::model::DeployParams p;
      p.cards = 1;
      p.context = context;
      p.seqs = 1;
      p.kv_bytes = 2;
      const auto b = arch->budget(ck, p);
      std::printf("arch=%s cards=1 context=%lld kv=bf16\n", std::string(arch->id()).c_str(), static_cast<long long>(context));
      for (const auto &r : b.rows)
        std::printf("  %-48s resident %8.3f GiB  step %.3f GiB  %s\n", r.name.c_str(), r.resident_bytes / 1073741824.0,
                    r.step_bytes / 1073741824.0, r.note.c_str());
      std::printf("resident %.2f GiB, floor %.2f ms/token at %.0f GB/s\n", b.resident_non_expert / 1073741824.0, b.floor_ms, p.bandwidth_gbs);
      for (const auto &n : b.notes) std::printf("  note: %s\n", n.c_str());
      return 0;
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
        json::Value globals;
        const std::string tpl_text = text::jinja::load_chat_template(model, &globals);
        std::string rerr;
        auto tpl = text::jinja::Template::parse(tpl_text, &rerr);
        if (!tpl) { std::fprintf(stderr, "chat template: %s\n", rerr.c_str()); return 2; }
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
          m.set("content", json::Value::string(chat));
          msgs.push(std::move(m));
        }
        ctx.set("messages", std::move(msgs));
        ctx.set("tools", json::Value());
        ctx.set("add_generation_prompt", json::Value::boolean(true));
        if (!effort.empty()) ctx.set("reasoning_effort", json::Value::string(effort));
        if (!tpl->render(ctx, text_in, rerr)) { std::fprintf(stderr, "chat template: %s\n", rerr.c_str()); return 2; }
        std::printf("chat prompt (%zu chars)\n", text_in.size());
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

    const auto t_open = std::chrono::steady_clock::now();
    auto loader = std::make_unique<xenithium::l0::Loader>(xenithium::l0::Loader::open());
    auto fab = std::make_unique<xenithium::Fabric>(*loader, xenithium::serve::cards_for(*loader, 1, 0, "muse", true), false);
    muse::EngineOptions eo;
    eo.context = context;
    eo.prefill_chunk = prefill_chunk;
    eo.quiet = quiet;
    muse::EngineModel m(*fab, model, eo);
    const double open_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_open).count();
    const auto &st = m.stats();
    const auto &cfg = m.config();
    if (!quiet) {
      std::printf("model: muse engine path (W4 ct_zp g32 XMX GEMMs + Muse attention kernels); LLM %.2f B params, 16.11 GB W4 weights; %d layers = %d local "
                  "(window %d, RoPE theta %.0f) + %d global (NoPE); KV %.0f MB (bf16); context %lld; prefill chunk %d; open %.1f s\n",
                  st.parameters / 1e9, st.layers, st.local_layers, cfg.sliding_window, cfg.rope_theta, st.global_layers, st.kv_bytes / 1e6,
                  static_cast<long long>(context), m.prefill_chunk(), open_s);
      std::fflush(stdout);
    }
    for (const Job &job : jobs) {
      std::string out_file;
      if (!batch_path.empty()) {
        if (!out_dir.empty()) out_file = out_dir + "/" + job.name + ".json";
      } else {
        out_file = out_path;
      }
      if (job.teacher_force) run_tf(m, job, out_file, top_k, quiet, model, have_tok ? &tok : nullptr);
      else run_job(m, job, max_new, top_k, out_file, quiet, model, have_tok ? &tok : nullptr);
    }
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
