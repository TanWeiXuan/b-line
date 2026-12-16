// Xenithium · DeepSeek-V4.1 reasoning + DSML tool-call output parser (c360, ds41-ready).
// Generated text: [reasoning </think>] content ["\n\n<｜DSML｜ calls>\n" (<｜DSML｜ invoke name="N">\n (<｜DSML｜ parameter name="K" string="true|false">V</｜DSML｜ parameter>\n)* </｜DSML｜ invoke>\n)+ "</｜DSML｜ calls>"] <｜end▁of▁sentence｜>
// DeepSeek's own parse_message_from_completion_text asserts and gives up on anything that deviates; this parser is tolerant, from what the Qwen work found:
//  * a call written INSIDE the thinking block (no </think> before the calls block) ends the reasoning and is returned when the request has tools (rc4 363fdc3: those
//    calls were lost; every tool task failed on them),
//  * tool_choice "none" (raw): the call markup is dropped, nothing is returned, the text around it stays content; the format renders no tools then (template_dsv41.cpp)
//    and the caller warns when the reply ends up empty (issue #10),
//  * a request without tools: DSML text is plain content (the model was not told about it),
//  * a call cut off by the end of generation (no closing tags) is returned when its name and every parameter it announced are complete, else dropped,
//  * string="false" values are JSON (a value that is not valid JSON stays a string), string="true" values are text; arguments are coerced to the declared schema types
//    (fix_arg_types: "5" -> 5 for an integer parameter),
//  * every split of the input at any byte gives the same deltas (held tail = a proper prefix of a marker), as the Qwen parsers' Lexer guarantees.
// Our port on Niluthon's Xenithium (Apache-2.0); the format is DeepSeek's (MIT).
#include <algorithm>

#include "chat_internal.hpp"

namespace xenithium::text::chat::detail {

namespace {

constexpr std::string_view mThinkEnd = "</think>", mThinkStart = "<think>";
constexpr std::string_view mCalls = "<｜DSML｜ calls>", mCallsEnd = "</｜DSML｜ calls>";
constexpr std::string_view mInvoke = "<｜DSML｜ invoke name=\"", mInvokeEnd = "</｜DSML｜ invoke>";
constexpr std::string_view mParam = "<｜DSML｜ parameter name=\"", mParamEnd = "</｜DSML｜ parameter>";
constexpr std::string_view mEos = "<｜end▁of▁sentence｜>", mBos = "<｜begin▁of▁sentence｜>";

// length of the longest suffix of s that is a proper prefix of one of the markers (what must wait for the next chunk)
size_t held_tail(std::string_view s, std::initializer_list<std::string_view> marks) {
  size_t best = 0;
  for (std::string_view m : marks) {
    const size_t mx = std::min(s.size(), m.size() - 1);
    for (size_t n = mx; n > best; --n)
      if (s.substr(s.size() - n) == m.substr(0, n)) {
        best = n;
        break;
      }
  }
  return best;
}

class Dsv41Parser final : public text::OutputParser {
 public:
  Dsv41Parser(bool thinking, bool tools, const Value *schemas, bool raw) : tools_(tools), raw_(raw), schemas_(schemas), st_(thinking ? sReasoning : sContent) {}

  void feed(std::string_view t, std::vector<text::Delta> &out) override {
    out_ = &out;
    buf_.append(t);
    run(false);
  }
  void finish(std::vector<text::Delta> &out) override {
    out_ = &out;
    run(true);
    if (st_ == sCalls) {  // generation ended inside a calls block: a half-written invoke is dropped, a complete one was already returned
      buf_.clear();
    }
    if (!buf_.empty()) {
      if (st_ == sReasoning) reasoning_text(buf_);
      else if (st_ == sContent) emit_content(buf_);
      buf_.clear();
    }
    if (st_ == sReasoning) emit(text::Delta::reasoning, rnl_);
    rnl_.clear();
    if (st_ == sContent && !nl_.empty() && !seen_calls_) emit_content_raw(nl_);  // trailing newlines held for a calls block that never came
    nl_.clear();
    if (!after_text_.empty() && !all_space(after_text_)) emit_content_raw(after_text_);  // text after the calls survives only when it is not blank
    after_text_.clear();
  }
  int tool_calls() const override { return calls_; }
  bool tool_markup() const override { return seen_calls_; }

 private:
  enum State : uint8_t { sReasoning, sContent, sCalls };

  void run(bool final) {
    for (;;) {
      if (st_ == sReasoning) {
        // markers: </think>, <think> (dropped), the calls block (an implicit end of the reasoning when the request has tools), eos (dropped)
        const bool parse = tools_ || raw_;
        const size_t a = buf_.find(mThinkEnd), c = parse ? buf_.find(mCalls) : std::string::npos, e = buf_.find(mEos), s = buf_.find(mThinkStart);
        const size_t at = std::min({a, c, e, s});
        if (at == std::string::npos) {
          const size_t hold = final ? 0 : held_tail(buf_, {mThinkEnd, mThinkStart, mEos, parse ? mCalls : mEos});
          if (buf_.size() > hold) reasoning_text(buf_.substr(0, buf_.size() - hold)), buf_.erase(0, buf_.size() - hold);
          return;
        }
        reasoning_text(buf_.substr(0, at));
        if (at == a) {
          emit(text::Delta::reasoning, rnl_);  // newlines before </think> are the model's: kept
          rnl_.clear();
          buf_.erase(0, at + mThinkEnd.size());
          st_ = sContent;
        } else if (at == c) {  // the call in the thinking block: the reasoning ends here, the "\n\n" in front of the block belongs to it
          rnl_.clear();
          buf_.erase(0, at);
          st_ = sContent;
        } else if (at == s) {
          buf_.erase(0, at + mThinkStart.size());
        } else {  // eos inside the reasoning: generation is over
          buf_.erase(0, at + mEos.size());
        }
        continue;
      }
      if (st_ == sContent) {
        const bool parse = tools_ || raw_;
        const size_t c = parse ? buf_.find(mCalls) : std::string::npos, e = buf_.find(mEos), b = buf_.find(mBos), t = buf_.find(mThinkEnd);
        const size_t at = std::min({c, e, b, t});
        if (at == std::string::npos) {
          const size_t hold = final ? 0 : held_tail(buf_, {mEos, mBos, mThinkEnd, parse ? mCalls : mEos});
          if (buf_.size() > hold) content_text(buf_.substr(0, buf_.size() - hold)), buf_.erase(0, buf_.size() - hold);
          return;
        }
        content_text(buf_.substr(0, at));
        if (at == c) {
          buf_.erase(0, at + mCalls.size());
          nl_.clear();  // the "\n\n" in front of the block belongs to the block (the reference's tool_calls_start_token)
          st_ = sCalls;
          seen_calls_ = true;
        } else {
          const size_t n = at == e ? mEos.size() : at == b ? mBos.size() : mThinkEnd.size();
          buf_.erase(0, at + n);  // eos / bos / a stray </think>: special tokens are dropped wherever they appear
        }
        continue;
      }
      // mCalls: invokes until the closing tag
      {
        const size_t close = buf_.find(mCallsEnd), inv = buf_.find(mInvoke);
        if (inv != std::string::npos && (close == std::string::npos || inv < close)) {
          const size_t end = buf_.find(mInvokeEnd, inv);
          if (end == std::string::npos) {
            if (final) {  // cut off: take it when it is complete enough
              invoke(buf_.substr(inv + mInvoke.size()), true);
              buf_.clear();
            }
            return;
          }
          invoke(buf_.substr(inv + mInvoke.size(), end - inv - mInvoke.size()), false);
          buf_.erase(0, end + mInvokeEnd.size());
          continue;
        }
        if (close != std::string::npos) {
          buf_.erase(0, close + mCallsEnd.size());
          st_ = sContent;
          after_ = true;
          continue;
        }
        // nothing complete yet: keep everything (a call is returned whole), but cap what a broken stream can pile up
        return;
      }
    }
  }

  // body = `NAME">\n(<param...>)*` without the closing tag
  void invoke(std::string_view body, bool cut) {
    const size_t q = body.find("\">");
    if (q == std::string_view::npos) return;
    const std::string name(py_strip(body.substr(0, q)));
    std::string_view rest = body.substr(q + 2);
    Value args = Value::object();
    bool ok = !name.empty();
    for (;;) {
      const size_t p = rest.find(mParam);
      if (p == std::string_view::npos) break;
      rest = rest.substr(p + mParam.size());
      const size_t nq = rest.find("\" string=\"");
      if (nq == std::string_view::npos) {
        ok = !cut && ok;
        break;
      }
      const std::string key(rest.substr(0, nq));
      rest = rest.substr(nq + 10);
      const size_t gq = rest.find("\">");
      if (gq == std::string_view::npos) {
        ok = !cut && ok;
        break;
      }
      const std::string_view flag = rest.substr(0, gq);
      rest = rest.substr(gq + 2);
      const size_t pe = rest.find(mParamEnd);
      if (pe == std::string_view::npos) {  // a parameter cut off in its value: the call is not complete
        ok = false;
        break;
      }
      const std::string raw(rest.substr(0, pe));
      rest = rest.substr(pe + mParamEnd.size());
      Value v;
      if (flag == "true" || !py_json_loads(raw, v)) v = Value::string(raw);
      if (args.get(key)) {  // duplicate parameter name: the reference raises; the first value stays
        continue;
      }
      args.set(key, std::move(v));
    }
    if (!ok || name.empty()) return;
    fix_arg_types(args, schemas_, name);
    called_ = true;
    if (raw_ || !tools_) return;  // tool_choice "none" / no tools: parsed (it shapes the content), never returned
    out_->push_back({text::Delta::tool_start, name, calls_});
    out_->push_back({text::Delta::tool_args, json::dump(args, json::Style::python), calls_});
    ++calls_;
  }

  // reasoning: up to two trailing newlines wait (a calls block takes them; </think> or the end gives them back)
  void reasoning_text(std::string_view t) {
    if (t.empty()) return;
    rnl_.append(t);
    size_t end = rnl_.size();
    while (end > 0 && rnl_[end - 1] == '\n' && rnl_.size() - end < 2) --end;
    if (end == 0) return;
    emit(text::Delta::reasoning, std::string_view(rnl_).substr(0, end));
    rnl_.erase(0, end);
  }

  // content: trailing newlines wait (a calls block takes the "\n\n" before it); text after a call is kept only when it is not blank
  void content_text(std::string_view t) {
    if (t.empty()) return;
    if (after_ && !raw_) {
      after_text_.append(t);
      return;
    }
    nl_.append(t);
    size_t end = nl_.size();
    while (end > 0 && nl_[end - 1] == '\n' && nl_.size() - end < 2) --end;
    if (end == 0) return;
    emit_content_raw(std::string_view(nl_).substr(0, end));
    nl_.erase(0, end);
  }
  void emit_content(std::string_view t) { content_text(t); }
  void emit_content_raw(std::string_view t) {
    if (t.empty()) return;
    emitted_ = true;
    emit(text::Delta::content, std::string(t));
  }
  void emit(text::Delta::Kind k, std::string_view t) {
    if (t.empty()) return;
    if (!out_->empty() && out_->back().kind == k) out_->back().text += t;
    else out_->push_back({k, std::string(t), 0});
  }

  const bool tools_, raw_;
  const Value *schemas_;
  std::vector<text::Delta> *out_ = nullptr;
  State st_;
  std::string buf_, nl_, rnl_, after_text_;
  bool seen_calls_ = false, called_ = false, emitted_ = false, after_ = false;
  int calls_ = 0;

 public:
  ~Dsv41Parser() override = default;
};

}  // namespace

std::unique_ptr<text::OutputParser> make_dsv41_parser(bool thinking, bool tools, const Value *schemas, bool raw_content) {
  return std::make_unique<Dsv41Parser>(thinking, tools, schemas, raw_content);
}

}  // namespace xenithium::text::chat::detail
