// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#include "xenithium/text/json_constraint.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <unordered_map>

#include "xenithium/text/json_regex.hpp"
#include "xenithium/text/unicode.hpp"

namespace xenithium::text {

namespace {

constexpr int kMaxDepth = 24;  // frames per configuration (nesting)
constexpr int kMaxWs = 32;  // whitespace bytes per run
constexpr int kMaxNumDigits = 24;  // digits per number part
constexpr int kMaxLits = 64;  // literals per enum / const set, properties per object
constexpr size_t kMaxConfigs = 32;
constexpr size_t kMaxMasks = 2048;  // cached states per spec (~31 KB each at 248K tokens)
constexpr size_t kMaxSchemaRegexStates = 16384;  // all of a schema's pattern DFAs (1 KB each state: 16 MB at most)
constexpr size_t kMaxPatterns = 128;  // distinct patterns per schema
// all of a schema's pattern work: compiles (json_regex.hpp's units), the escape tables, and the length tables of a
// pattern with minLength / maxLength (states x maxLength); about 0.4 s at most
constexpr int64_t kSchemaRegexWork = 40000000;

// ---------------------------------------------------------------- the compiled schema

enum class K : uint8_t { object, array, string, number, integer, literals, union_ };

struct Prop {
  std::string name;
  int node = 0;
  bool required = false;
};

struct Node {
  K k = K::union_;
  // object
  std::vector<Prop> props;
  int additional = -1;  // node of additional property values; -1 = none allowed
  // array
  int items = -1;
  int64_t min_items = 0, max_items = -1;
  // string
  int64_t min_len = 0, max_len = -1;
  int re = -1;  // "pattern": its DFA in Grammar::pats
  // pattern with length bounds, so a string can never reach a state no allowed length can finish from (shared by the
  // nodes with the same pattern and bounds)
  struct LenTab {
    std::vector<uint64_t> fits;  // with maxLength: bit [state * (max_len + 1) + chars so far] = a match can end in bounds
    std::vector<int32_t> longest;  // minLength only: per state, the most characters a match can still add (INT32_MAX: any)
  };
  std::shared_ptr<const LenTab> len;
  // literals: raw bytes each (JSON text, or a guided_choice's text)
  std::vector<std::string> lits;
  // union
  std::vector<int> branches;
};

bool is_ws(uint8_t b) { return b == ' ' || b == '\n' || b == '\t' || b == '\r'; }

// May a string of node n in pattern state s, with `chars` characters so far, still end as a match within its length
// bounds? (Without bounds every state can: the DFA keeps only states a match can follow.)
bool fits(const Node &n, int32_t s, int64_t chars) {
  if (!n.len) return true;
  if (!n.len->fits.empty()) {
    const size_t i = static_cast<size_t>(s) * static_cast<size_t>(n.max_len + 1) + static_cast<size_t>(chars);
    return (n.len->fits[i >> 6] >> (i & 63)) & 1;
  }
  if (!n.len->longest.empty()) {
    const int32_t l = n.len->longest[static_cast<size_t>(s)];
    return l == INT32_MAX || (l >= 0 && l >= n.min_len - chars);
  }
  return true;
}

// A pattern's DFA and what the constraint needs besides it.
struct Pat {
  RegexDfa d;
  std::vector<int8_t> pend;  // per state: the UTF-8 continuation bytes still due (0 = between characters)
  std::vector<std::vector<int32_t>> bmp;  // per state: the states one BMP character (what \uXXXX writes) reaches; none mid-character
};

void pat_tables(Pat &p, int64_t &work) {
  const RegexDfa &d = p.d;
  const size_t n = d.states();
  p.pend.assign(n, -1);
  std::vector<int32_t> st{d.start};
  p.pend[static_cast<size_t>(d.start)] = 0;
  while (!st.empty()) {
    const int32_t s = st.back();
    st.pop_back();
    const int8_t k = p.pend[static_cast<size_t>(s)];
    for (int b = 0; b < 256; ++b) {
      const int32_t t = d.step(s, static_cast<uint8_t>(b));
      if (t < 0 || p.pend[static_cast<size_t>(t)] >= 0) continue;
      p.pend[static_cast<size_t>(t)] = static_cast<int8_t>((b & 0xC0) == 0x80 ? k - 1 : b >= 0xF0 ? 3 : b >= 0xE0 ? 2 : b >= 0xC0 ? 1 : 0);
      st.push_back(t);
    }
  }
  work -= static_cast<int64_t>(n) * 256;
  p.bmp.assign(n, {});
  auto uniq = [](auto &v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
  };
  for (size_t si = 0; si < n; ++si) {
    if (p.pend[si] != 0) continue;
    const int32_t s = static_cast<int32_t>(si);
    std::vector<int32_t> &out = p.bmp[si];
    std::vector<int32_t> one;  // after a lead byte or two: one continuation byte (80-BF) left
    std::vector<std::tuple<int32_t, int, int>> two;  // after a 3-byte lead: the second byte's range, then one more
    for (int b = 0; b < 0x80; ++b)
      if (const int32_t t = d.step(s, static_cast<uint8_t>(b)); t >= 0) out.push_back(t);
    for (int b = 0xC2; b <= 0xDF; ++b)
      if (const int32_t t = d.step(s, static_cast<uint8_t>(b)); t >= 0) one.push_back(t);
    for (int b = 0xE0; b <= 0xEF; ++b)  // E0: A0-BF (no overlong), ED: 80-9F (no surrogates)
      if (const int32_t t = d.step(s, static_cast<uint8_t>(b)); t >= 0) two.push_back({t, b == 0xE0 ? 0xA0 : 0x80, b == 0xED ? 0x9F : 0xBF});
    uniq(two);
    for (const auto &[t, lo, hi] : two)
      for (int c = lo; c <= hi; ++c)
        if (const int32_t u = d.step(t, static_cast<uint8_t>(c)); u >= 0) one.push_back(u);
    uniq(one);
    for (int32_t t : one)
      for (int c = 0x80; c <= 0xBF; ++c)
        if (const int32_t u = d.step(t, static_cast<uint8_t>(c)); u >= 0) out.push_back(u);
    uniq(out);
    work -= 0xC0 + static_cast<int64_t>(two.size() + one.size()) * 64;
  }
}

class Compiler {
 public:
  explicit Compiler(const json::Value &root) : root_(root) {
    // fixed nodes: 0 any, 1 any object, 2 any array, 3 any string, 4 any number, 5 true/false/null
    nodes_.resize(6);
    nodes_[1].k = K::object;
    nodes_[1].additional = 0;
    nodes_[2].k = K::array;
    nodes_[2].items = 0;
    nodes_[3].k = K::string;
    nodes_[4].k = K::number;
    nodes_[5].k = K::literals;
    nodes_[5].lits = {"true", "false", "null"};
    nodes_[0].k = K::union_;
    nodes_[0].branches = {1, 2, 3, 4, 5};
  }
  std::vector<Node> nodes_;
  std::vector<Pat> pats_;  // the patterns (Node::re), one per distinct text
  std::string err;

  int add(Node n) {
    nodes_.push_back(std::move(n));
    return static_cast<int>(nodes_.size()) - 1;
  }

  // pat: a pattern from an enclosing anyOf / oneOf / allOf (the same value: its strings must match it too), -1 = none
  int compile(const json::Value &s, int depth, int pat = -1) {
    if (!err.empty()) return 0;
    if (depth > kMaxDepth) return fail("the schema nests deeper than " + std::to_string(kMaxDepth));
    if (s.is_bool()) {
      if (!s.b) return fail("a false schema matches nothing");
      return pat >= 0 ? patterned_any(s, depth, pat) : 0;
    }
    if (!s.is_object()) return fail("a schema must be an object or a boolean");
    for (const char *k : {"patternProperties", "prefixItems", "not", "if", "then", "else"})
      if (s.get(k)) return fail(std::string("the schema keyword '") + k + "' is not supported");
    if (const std::string *ref = s.get_string("$ref")) {
      if (pat >= 0 || s.get("pattern")) return fail("pattern next to $ref (or around one, through anyOf / oneOf / allOf) is not supported");
      return compile_ref(*ref, depth);
    }
    if (const json::Value *pv = s.get("pattern")) {
      const int own = pattern(*pv);
      if (own < 0) return 0;
      if (pat >= 0 && own != pat)
        return fail("two different patterns on one string (one next to anyOf / oneOf / allOf, one in a branch) are not supported");
      pat = own;
    }
    // const / enum with a pattern: a string value must match it too (other types are not strings: kept)
    const RegexDfa *pd = pat >= 0 ? &pats_[static_cast<size_t>(pat)].d : nullptr;
    if (const json::Value *c = s.get("const")) {
      if (pd && c->is_string() && !regex_matches(*pd, c->str)) return fail("const does not match the schema's pattern");
      Node n;
      n.k = K::literals;
      n.lits.push_back(json::dump(*c));
      return add(std::move(n));
    }
    if (const json::Value *e = s.get_array("enum")) {
      if (e->arr.empty()) return fail("an empty enum matches nothing");
      if (e->arr.size() > kMaxLits) return fail("enum has more than " + std::to_string(kMaxLits) + " values");
      Node n;
      n.k = K::literals;
      for (const auto &v : e->arr)
        if (!pd || !v.is_string() || regex_matches(*pd, v.str)) n.lits.push_back(json::dump(v));
      if (n.lits.empty()) return fail("no enum value matches the schema's pattern");
      return add(std::move(n));
    }
    for (const char *k : {"anyOf", "oneOf"})
      if (const json::Value *a = s.get_array(k)) {
        if (a->arr.empty()) return fail(std::string(k) + " is empty");
        Node n;
        n.k = K::union_;
        for (const auto &b : a->arr) n.branches.push_back(compile(b, depth + 1, pat));
        return add(std::move(n));
      }
    if (const json::Value *a = s.get_array("allOf")) {
      if (a->arr.size() != 1) return fail("allOf with more than one schema is not supported");
      return compile(a->arr[0], depth + 1, pat);
    }
    const json::Value *t = s.get("type");
    if (!t) {
      if (s.get("properties") || s.get("additionalProperties") || s.get("required")) return compile_typed(s, "object", depth);
      if (s.get("items")) return compile_typed(s, "array", depth);
      if (pat >= 0) return patterned_any(s, depth, pat);
      return 0;  // no constraint: any value
    }
    if (t->is_string()) return compile_typed(s, t->str, depth, pat);
    if (t->is_array()) {
      if (t->arr.empty()) return fail("an empty type list matches nothing");
      Node n;
      n.k = K::union_;
      for (const auto &x : t->arr) {
        if (!x.is_string()) return fail("type must be a string or a list of strings");
        n.branches.push_back(compile_typed(s, x.str, depth, pat));
      }
      return add(std::move(n));
    }
    return fail("type must be a string or a list of strings");
  }

 private:
  const json::Value &root_;
  std::map<std::string, int> refs_;
  std::map<std::string, int> pat_ids_;  // pattern text -> pats_ index
  std::map<std::tuple<int, int64_t, int64_t>, std::shared_ptr<const Node::LenTab>> len_tabs_;  // (pattern, minLength, maxLength)
  size_t re_states_ = 0;
  int64_t work_ = kSchemaRegexWork;

  // pats_'s index for a "pattern" value, compiled once per schema; -1 = refused (err says why)
  int pattern(const json::Value &pv) {
    if (!pv.is_string()) return fail("pattern must be a string"), -1;
    if (const auto it = pat_ids_.find(pv.str); it != pat_ids_.end()) return it->second;
    if (pats_.size() >= kMaxPatterns) return fail("the schema has more than " + std::to_string(kMaxPatterns) + " different patterns"), -1;
    Pat p;
    std::string e;
    if (!compile_regex(pv.str, p.d, e, &work_)) return fail(e), -1;
    re_states_ += p.d.states();
    if (re_states_ > kMaxSchemaRegexStates)
      return fail("the schema's patterns need more than " + std::to_string(kMaxSchemaRegexStates) + " states together"), -1;
    pat_tables(p, work_);
    if (work_ < 0) return fail("the schema's patterns are too complex to compile together (more than the work budget)"), -1;
    pats_.push_back(std::move(p));
    return pat_ids_[pv.str] = static_cast<int>(pats_.size()) - 1;
  }

  // any value; a string must match pattern pat (and s's minLength / maxLength)
  int patterned_any(const json::Value &s, int depth, int pat) {
    Node n;
    n.k = K::union_;
    n.branches = {1, 2, compile_typed(s, "string", depth, pat), 4, 5};
    return add(std::move(n));
  }

  // A string node with a pattern and length bounds: the tables that keep it from a state no allowed length can finish
  // from (a match must also have a length in bounds). Characters count as the string's do: a UTF-8 lead byte (or an
  // escape) is one, continuation bytes none.
  bool length_tables(Node &n) {
    auto &memo = len_tabs_[{n.re, n.min_len, n.max_len}];
    if (memo) {  // the same pattern and bounds: the same tables (its start was checked when they were built)
      n.len = memo;
      return true;
    }
    auto tab = std::make_shared<Node::LenTab>();
    const Pat &p = pats_[static_cast<size_t>(n.re)];
    const RegexDfa &d = p.d;
    const size_t N = d.states();
    std::vector<std::vector<int32_t>> succ(N);
    int64_t edges = 0;
    for (size_t s = 0; s < N; ++s) {
      for (int b = 0; b < 256; ++b)
        if (const int32_t t = d.step(static_cast<int32_t>(s), static_cast<uint8_t>(b)); t >= 0) succ[s].push_back(t);
      std::sort(succ[s].begin(), succ[s].end());
      succ[s].erase(std::unique(succ[s].begin(), succ[s].end()), succ[s].end());
      edges += static_cast<int64_t>(succ[s].size());
    }
    work_ -= static_cast<int64_t>(N) * 256;
    if (n.max_len >= 0) {
      // has[L][s]: a match can end exactly L characters on from s; one layer at a time, states with continuation
      // bytes due after those they lead to (those steps add no character, so they stay in the layer)
      const size_t W = static_cast<size_t>(n.max_len) + 1;
      work_ -= (edges + static_cast<int64_t>(N)) * static_cast<int64_t>(W) * 2;
      if (work_ < 0) return fail("a pattern with maxLength " + std::to_string(n.max_len) + ": too much work to bound its lengths (a smaller maxLength or a simpler pattern fits)"), false;
      std::vector<int32_t> order(N);
      for (size_t i = 0; i < N; ++i) order[i] = static_cast<int32_t>(i);
      std::stable_sort(order.begin(), order.end(), [&](int32_t x, int32_t y) { return p.pend[static_cast<size_t>(x)] < p.pend[static_cast<size_t>(y)]; });
      std::vector<uint64_t> has((N * W + 63) / 64, 0);
      auto bit = [&](size_t s, size_t L) { return (has[(s * W + L) >> 6] >> ((s * W + L) & 63)) & 1; };
      for (size_t L = 0; L < W; ++L)
        for (int32_t s : order) {
          bool v = L == 0 && d.accept[static_cast<size_t>(s)];
          const bool boundary = p.pend[static_cast<size_t>(s)] <= 0;
          for (size_t k = 0; !v && k < succ[static_cast<size_t>(s)].size(); ++k) {
            const auto t = static_cast<size_t>(succ[static_cast<size_t>(s)][k]);
            v = boundary ? L > 0 && bit(t, L - 1) : bit(t, L);
          }
          if (v) has[(static_cast<size_t>(s) * W + L) >> 6] |= 1ull << ((static_cast<size_t>(s) * W + L) & 63);
        }
      // fits(s, a): some L with min_len <= a + L <= max_len
      tab->fits.assign((N * W + 63) / 64, 0);
      std::vector<int32_t> pre(W + 1);
      for (size_t s = 0; s < N; ++s) {
        for (size_t L = 0; L < W; ++L) pre[L + 1] = pre[L] + static_cast<int32_t>(bit(s, L));
        for (size_t a = 0; a < W; ++a) {
          const size_t lo = n.min_len > static_cast<int64_t>(a) ? static_cast<size_t>(n.min_len) - a : 0, hi = W - 1 - a;
          if (lo <= hi && pre[hi + 1] > pre[lo]) tab->fits[(s * W + a) >> 6] |= 1ull << ((s * W + a) & 63);
        }
      }
    } else {
      // the longest completion, in characters: no limit from a state that reaches a cycle (every state is live, and a
      // cycle adds at least one character); else the longest path through the DAG (an iterative DFS)
      tab->longest.assign(N, -1);
      std::vector<uint8_t> color(N, 0);  // 1 = on the stack, 2 = done
      struct It {
        int32_t s;
        size_t k;
      };
      std::vector<It> st;
      auto open = [&](int32_t s) {
        color[static_cast<size_t>(s)] = 1;
        tab->longest[static_cast<size_t>(s)] = d.accept[static_cast<size_t>(s)] ? 0 : -1;
        st.push_back({s, 0});
      };
      auto merge = [&](int32_t s, int32_t t) {
        int32_t &v = tab->longest[static_cast<size_t>(s)];
        const int32_t w = tab->longest[static_cast<size_t>(t)];
        if (w < 0) return;
        const int32_t c = p.pend[static_cast<size_t>(s)] <= 0 ? 1 : 0;
        v = std::max<int32_t>(v, w == INT32_MAX ? INT32_MAX : static_cast<int32_t>(std::min<int64_t>(int64_t{w} + c, INT32_MAX - 1)));
      };
      if (N) open(d.start);
      while (!st.empty()) {
        It &it = st.back();
        const auto &sc = succ[static_cast<size_t>(it.s)];
        if (it.k == sc.size()) {
          color[static_cast<size_t>(it.s)] = 2;
          const int32_t done = it.s;
          st.pop_back();
          if (!st.empty()) merge(st.back().s, done);
          continue;
        }
        const int32_t t = sc[it.k++];
        if (color[static_cast<size_t>(t)] == 1) tab->longest[static_cast<size_t>(it.s)] = INT32_MAX;  // a cycle
        else if (color[static_cast<size_t>(t)] == 2) merge(it.s, t);
        else open(t);
      }
    }
    if (work_ < 0) return fail("the schema's patterns are too complex to compile together (more than the work budget)"), false;
    n.len = memo = std::move(tab);
    if (!fits(n, d.start, 0)) return fail("no string matches both the pattern and minLength / maxLength"), false;
    return true;
  }

  int fail(const std::string &m) {
    if (err.empty()) err = m;
    return 0;
  }

  int compile_ref(const std::string &ref, int depth) {
    if (const auto it = refs_.find(ref); it != refs_.end()) return it->second;
    const json::Value *v = nullptr;
    for (const char *pre : {"#/$defs/", "#/definitions/"}) {
      const std::string p = pre;
      if (ref.rfind(p, 0) == 0) {
        const json::Value *defs = root_.get_object(p.substr(2, p.size() - 3));
        v = defs ? defs->get(ref.substr(p.size())) : nullptr;
      }
    }
    if (ref == "#") v = &root_;
    if (!v) return fail("$ref '" + ref + "' does not resolve (only #, #/$defs/X and #/definitions/X)");
    // a placeholder first, so a recursive reference resolves to this node
    const int id = add(Node{});
    refs_[ref] = id;
    const int body = compile(*v, depth + 1);
    Node n;
    n.k = K::union_;
    n.branches = {body};
    nodes_[static_cast<size_t>(id)] = std::move(n);
    return id;
  }

  static int64_t int_of(const json::Value *v, int64_t dflt) { return v && v->is_number() ? static_cast<int64_t>(v->num) : dflt; }

  int compile_typed(const json::Value &s, const std::string &type, int depth, int pat = -1) {
    Node n;
    if (type == "object") {
      n.k = K::object;
      const json::Value *props = s.get_object("properties");
      std::vector<std::string> req;
      if (const json::Value *r = s.get_array("required"))
        for (const auto &x : r->arr)
          if (x.is_string()) req.push_back(x.str);
      if (props) {
        if (props->obj.size() > kMaxLits) return fail("an object has more than " + std::to_string(kMaxLits) + " properties");
        for (const auto &[name, sub] : props->obj) {
          std::string esc;
          json::write_string(name, esc);
          if (esc.size() != name.size() + 2) return fail("property name '" + name + "' needs JSON escapes");
          Prop p;
          p.name = name;
          p.required = std::find(req.begin(), req.end(), name) != req.end();
          p.node = compile(sub, depth + 1);
          n.props.push_back(std::move(p));
        }
      }
      for (const auto &r : req) {
        bool found = false;
        for (const auto &p : n.props) found |= p.name == r;
        if (!found) return fail("required property '" + r + "' is not in properties");
      }
      const json::Value *ap = s.get("additionalProperties");
      if (ap && ap->is_bool()) n.additional = ap->b ? 0 : -1;
      else if (ap && ap->is_object()) n.additional = compile(*ap, depth + 1);
      else n.additional = props ? -1 : 0;  // strict: with "properties" (even empty) no other keys; without, any object
      return add(std::move(n));
    }
    if (type == "array") {
      n.k = K::array;
      const json::Value *it = s.get("items");
      n.items = it ? compile(*it, depth + 1) : 0;
      n.min_items = int_of(s.get("minItems"), 0);
      n.max_items = int_of(s.get("maxItems"), -1);
      if (n.max_items >= 0 && n.max_items < n.min_items) return fail("maxItems < minItems");
      if (n.min_items > 60000 || n.max_items > 60000) return fail("minItems / maxItems above 60000");
      return add(std::move(n));
    }
    if (type == "string") {
      n.k = K::string;
      n.min_len = int_of(s.get("minLength"), 0);
      n.max_len = int_of(s.get("maxLength"), -1);
      if (n.max_len >= 0 && n.max_len < n.min_len) return fail("maxLength < minLength");
      if (n.min_len > 60000 || n.max_len > 60000) return fail("minLength / maxLength above 60000");
      n.re = pat;
      if (n.re >= 0 && (n.min_len > 0 || n.max_len >= 0) && !length_tables(n)) return 0;
      return add(std::move(n));
    }
    if (type == "number") return 4;
    if (type == "integer") {
      n.k = K::integer;
      return add(std::move(n));
    }
    if (type == "boolean") {
      n.k = K::literals;
      n.lits = {"true", "false"};
      return add(std::move(n));
    }
    if (type == "null") {
      n.k = K::literals;
      n.lits = {"null"};
      return add(std::move(n));
    }
    return fail("unknown type '" + type + "'");
  }
};

// ---------------------------------------------------------------- the automaton

enum FT : uint8_t { F_VAL, F_OBJ, F_ARR, F_STR, F_NUM, F_LIT, F_KEY };
// object phases
enum : uint8_t { O_OPEN, O_KEY_DONE, O_VALUE, O_AFTER, O_COMMA };
// array phases
enum : uint8_t { A_OPEN, A_VALUE, A_AFTER, A_COMMA };
// string phases
enum : uint8_t { S_NORMAL, S_ESC, S_U1, S_U2, S_U3, S_U4 };
// number phases
enum : uint8_t { N_START, N_MINUS, N_ZERO, N_INT, N_DOT, N_FRAC, N_E, N_ESIGN, N_EXP };

struct Frame {
  uint32_t node = 0;
  uint8_t t = 0, ph = 0;
  uint16_t a = 0;  // obj: chosen property (O_KEY_DONE / O_VALUE), 0xffff = an additional key; arr: items; str: chars; num: digits; lit / key: position
  uint16_t b = 0;  // obj: next property index (ordered); str: 1 = a key string of the object below
  uint16_t u = 0;  // str with a pattern: the \uXXXX escape's digits so far
  uint32_t rs = 0;  // str with a pattern: the DFA state (no implicit padding: frames are compared and hashed as bytes)
  uint64_t m = 0;  // lit / key: candidate mask
};
static_assert(sizeof(Frame) == 24, "Frame has no padding bytes");

struct Config {
  uint8_t depth = 0, ws = 0, done = 0;
  Frame f[kMaxDepth];
  Frame &top() { return f[depth - 1]; }
  bool same(const Config &o) const {
    if (depth != o.depth || ws != o.ws || done != o.done) return false;
    return std::memcmp(f, o.f, sizeof(Frame) * depth) == 0;
  }
  void key(std::string &out) const {
    out.push_back(static_cast<char>(depth));
    out.push_back(static_cast<char>(ws));
    out.push_back(static_cast<char>(done));
    out.append(reinterpret_cast<const char *>(f), sizeof(Frame) * depth);
  }
};

struct Grammar {
  std::vector<Node> nodes;
  std::vector<Pat> pats;
  int root = 0;

  static void add(std::vector<Config> &out, const Config &c) {
    for (const auto &o : out)
      if (o.same(c)) return;
    if (out.size() < kMaxConfigs) out.push_back(c);
  }

  // The DFA state after code point cp's UTF-8 bytes from s, -1 = no match can follow.
  static int32_t re_step_cp(const RegexDfa &d, int32_t s, uint32_t cp) {
    std::string o;
    unicode::append_utf8(static_cast<char32_t>(cp), o);
    for (size_t i = 0; i < o.size() && s >= 0; ++i) s = d.step(s, static_cast<uint8_t>(o[i]));
    return s;
  }

  // A value of `node` starts with byte b at the top of c (the VAL frame there is replaced).
  void start_value(Config c, int node, uint8_t b, std::vector<Config> &out) const {
    const Node &n = nodes[static_cast<size_t>(node)];
    Frame &f = c.top();
    f = Frame{};
    f.node = static_cast<uint32_t>(node);
    switch (n.k) {
      case K::union_:
        for (int br : n.branches) start_value(c, br, b, out);
        return;
      case K::object:
        if (b != '{' || c.depth >= kMaxDepth) return;
        f.t = F_OBJ;
        f.ph = O_OPEN;
        c.ws = 0;
        add(out, c);
        return;
      case K::array:
        if (b != '[' || c.depth >= kMaxDepth) return;
        f.t = F_ARR;
        f.ph = A_OPEN;
        c.ws = 0;
        add(out, c);
        return;
      case K::string:
        if (b != '"') return;
        f.t = F_STR;
        f.ph = S_NORMAL;
        if (n.re >= 0) f.rs = static_cast<uint32_t>(pats[static_cast<size_t>(n.re)].d.start);
        c.ws = 0;
        add(out, c);
        return;
      case K::number:
      case K::integer:
        f.t = F_NUM;
        f.ph = N_START;
        c.ws = 0;
        feed(c, b, out);
        return;
      case K::literals:
        f.t = F_LIT;
        f.a = 0;
        f.m = n.lits.size() >= 64 ? ~0ull : (1ull << n.lits.size()) - 1;
        c.ws = 0;
        feed(c, b, out);
        return;
    }
  }

  // The top frame completed: pop it and let the parent advance.
  void complete(Config c, std::vector<Config> &out) const {
    --c.depth;
    if (c.depth == 0) {
      c.done = 1;
      c.ws = 0;
      add(out, c);
      return;
    }
    Frame &p = c.top();
    if (p.t == F_OBJ) {
      p.ph = O_AFTER;
    } else if (p.t == F_ARR) {
      const Node &n = nodes[p.node];
      p.ph = A_AFTER;
      if (n.min_items > 0 || n.max_items >= 0) p.a = static_cast<uint16_t>(std::min<int>(p.a + 1, 65535));
    }
    c.ws = 0;
    add(out, c);
  }

  // Candidate properties for the next key: index >= next, none required skipped.
  static uint64_t key_candidates(const Node &n, int next) {
    uint64_t m = 0;
    for (size_t i = static_cast<size_t>(next); i < n.props.size(); ++i) {
      m |= 1ull << i;
      if (n.props[i].required) break;
    }
    return m;
  }
  static bool required_left(const Node &n, int next) {
    for (size_t i = static_cast<size_t>(next); i < n.props.size(); ++i)
      if (n.props[i].required) return true;
    return false;
  }

  // A key starts (the opening quote was read) in object frame p of c.
  void start_key(Config c, std::vector<Config> &out) const {
    const Frame p = c.top();
    const Node &n = nodes[p.node];
    const uint64_t cand = key_candidates(n, p.b);
    c.ws = 0;
    if (cand) {  // a declared property
      Config k = c;
      Frame &f = k.f[k.depth++];
      f = Frame{};
      f.t = F_KEY;
      f.node = p.node;
      f.m = cand;
      add(out, k);
    }
    if (n.additional >= 0) {  // any other key: a free string
      Config k = c;
      k.top().a = 0xffff;
      Frame &f = k.f[k.depth++];
      f = Frame{};
      f.t = F_STR;
      f.node = 3;
      f.b = 1;
      add(out, k);
    }
  }

  bool ws_ok(Config &c) const {
    if (c.ws >= kMaxWs) return false;
    ++c.ws;
    return true;
  }

  // Can the configuration end here (end of input)? Numbers and literals at the top end on it.
  bool can_end(const Config &c) const {
    if (c.done) return true;
    if (c.depth != 1) return false;
    const Frame &f = c.f[0];
    if (f.t == F_NUM) return f.ph == N_ZERO || f.ph == N_INT || f.ph == N_FRAC || f.ph == N_EXP;
    if (f.t == F_LIT) return lit_complete(f);
    return false;
  }
  bool lit_complete(const Frame &f) const {
    const Node &n = nodes[f.node];
    for (size_t i = 0; i < n.lits.size(); ++i)
      if (((f.m >> i) & 1) && n.lits[i].size() == f.a) return true;
    return false;
  }

  // Feeds one byte to c; the configurations that accept it go to out.
  void feed(Config c, uint8_t b, std::vector<Config> &out) const {
    // No whitespace around the root value: the root rule is the value alone, so after </think> the
    // first token is the value's, not "\n\n". Whitespace inside the value is allowed.
    if (c.done) return;
    Frame &f = c.top();
    switch (f.t) {
      case F_VAL:
        if (is_ws(b)) {
          if (c.depth > 1 && ws_ok(c)) add(out, c);
          return;
        }
        start_value(c, static_cast<int>(f.node), b, out);
        return;
      case F_OBJ: {
        const Node &n = nodes[f.node];
        switch (f.ph) {
          case O_OPEN:
          case O_COMMA:
            if (is_ws(b)) {
              if (ws_ok(c)) add(out, c);
            } else if (b == '"') {
              start_key(c, out);
            } else if (b == '}' && f.ph == O_OPEN && !required_left(n, f.b)) {
              complete(c, out);
            }
            return;
          case O_KEY_DONE:
            if (is_ws(b)) {
              if (ws_ok(c)) add(out, c);
            } else if (b == ':' && c.depth < kMaxDepth) {
              const int vn = f.a == 0xffff ? n.additional : n.props[f.a].node;
              f.ph = O_VALUE;
              c.ws = 0;
              Frame &v = c.f[c.depth++];
              v = Frame{};
              v.t = F_VAL;
              v.node = static_cast<uint32_t>(vn);
              add(out, c);
            }
            return;
          case O_AFTER:
            if (is_ws(b)) {
              if (ws_ok(c)) add(out, c);
            } else if (b == ',') {
              if (key_candidates(n, f.b) || n.additional >= 0) {
                f.ph = O_COMMA;
                c.ws = 0;
                add(out, c);
              }
            } else if (b == '}' && !required_left(n, f.b)) {
              complete(c, out);
            }
            return;
          default:
            return;
        }
      }
      case F_ARR: {
        const Node &n = nodes[f.node];
        switch (f.ph) {
          case A_OPEN:
          case A_COMMA:
            if (is_ws(b)) {
              if (ws_ok(c)) add(out, c);
              return;
            }
            if (b == ']' && f.ph == A_OPEN && n.min_items <= 0) {
              complete(c, out);
              return;
            }
            if (f.ph == A_OPEN && n.max_items == 0) return;
            f.ph = A_VALUE;
            if (c.depth >= kMaxDepth) return;
            {
              Frame &v = c.f[c.depth++];
              v = Frame{};
              v.t = F_VAL;
              v.node = static_cast<uint32_t>(n.items);
              c.ws = 0;
              start_value(c, n.items, b, out);
            }
            return;
          case A_AFTER:
            if (is_ws(b)) {
              if (ws_ok(c)) add(out, c);
            } else if (b == ',') {
              if (n.max_items < 0 || f.a < n.max_items) {
                f.ph = A_COMMA;
                c.ws = 0;
                add(out, c);
              }
            } else if (b == ']' && f.a >= n.min_items) {
              complete(c, out);
            }
            return;
          default:
            return;
        }
      }
      case F_STR: {
        const Node &n = nodes[f.node];
        const bool bounded = n.min_len > 0 || n.max_len >= 0;
        // a pattern sees the decoded value: the bytes as they are, an escape's character once it is complete; with
        // length bounds, every state it reaches must still leave a match of an allowed length
        const Pat *pat = n.re >= 0 ? &pats[static_cast<size_t>(n.re)] : nullptr;
        const RegexDfa *re = pat ? &pat->d : nullptr;
        auto step = [&](uint8_t v) {
          const int32_t t = re->step(static_cast<int32_t>(f.rs), v);
          if (t < 0 || !fits(n, t, f.a)) return false;
          f.rs = static_cast<uint32_t>(t);
          return true;
        };
        // can an escape continue here: one BMP character (\uXXXX can write any; the short escapes are some of them)?
        // none mid-character, nor where no character keeps the match in bounds
        auto escapable = [&] {
          for (int32_t t : pat->bmp[f.rs])
            if (fits(n, t, f.a)) return true;
          return false;
        };
        switch (f.ph) {
          case S_NORMAL:
            if (b == '"') {
              if (bounded && f.a < n.min_len) return;
              if (re && !re->accept[f.rs]) return;
              if (f.b == 1) {  // a free key: the object below takes it
                --c.depth;
                c.top().ph = O_KEY_DONE;
                c.ws = 0;
                add(out, c);
                return;
              }
              complete(c, out);
              return;
            }
            if (b < 0x20) return;
            if (bounded && (b & 0xC0) != 0x80) {  // a new character
              if (n.max_len >= 0 && f.a >= n.max_len) return;
              f.a = static_cast<uint16_t>(std::min<int>(f.a + 1, 65535));
            }
            if (b == '\\') {
              if (re && !escapable()) return;
              f.ph = S_ESC;
            } else if (re && !step(b)) {
              return;
            }
            add(out, c);
            return;
          case S_ESC:
            if (b == 'u') {
              if (re && !escapable()) return;
              f.ph = S_U1;
              f.u = 0;
            } else if (std::strchr("\"\\/bfnrt", b) && b) {
              f.ph = S_NORMAL;
              if (re) {
                static const char from[] = "\"\\/bfnrt", to[] = "\"\\/\b\f\n\r\t";
                if (!step(static_cast<uint8_t>(to[std::strchr(from, b) - from]))) return;
              }
            } else {
              return;
            }
            add(out, c);
            return;
          default:  // \uXXXX
            if (!std::isxdigit(b)) return;
            if (re) {
              // the digits so far must leave a code point the pattern can take, in bounds (no surrogates: a pair is
              // not followed here); the last one steps the DFA by its UTF-8 bytes
              const int digits = f.ph - S_U1 + 1;
              const uint32_t v = (static_cast<uint32_t>(f.u) << 4) | static_cast<uint32_t>(std::isdigit(b) ? b - '0' : (b | 0x20) - 'a' + 10);
              const int rest = 4 - digits;
              const uint32_t lo = v << (4 * rest), hi = lo + (1u << (4 * rest)) - 1;
              int32_t to = -1;
              for (uint32_t cp = lo; cp <= hi && to < 0; ++cp) {
                if (cp >= 0xD800 && cp <= 0xDFFF) continue;
                to = re_step_cp(*re, static_cast<int32_t>(f.rs), cp);
                if (to >= 0 && !fits(n, to, f.a)) to = -1;
              }
              if (to < 0) return;
              f.u = static_cast<uint16_t>(v);
              if (digits == 4) {
                f.rs = static_cast<uint32_t>(to);
                f.u = 0;
              }
            }
            f.ph = f.ph == S_U4 ? static_cast<uint8_t>(S_NORMAL) : static_cast<uint8_t>(f.ph + 1);
            add(out, c);
            return;
        }
      }
      case F_NUM: {
        const bool integer = nodes[f.node].k == K::integer;
        const bool digit = b >= '0' && b <= '9';
        auto next = [&](uint8_t ph, bool count) {
          if (count) {
            if (f.a >= kMaxNumDigits) return;
            ++f.a;
          } else {
            f.a = 0;
          }
          f.ph = ph;
          add(out, c);
        };
        switch (f.ph) {
          case N_START:
            if (b == '-') next(N_MINUS, false);
            else if (b == '0') next(N_ZERO, true);
            else if (digit) next(N_INT, true);
            return;
          case N_MINUS:
            if (b == '0') next(N_ZERO, true);
            else if (digit) next(N_INT, true);
            return;
          case N_ZERO:
          case N_INT:
            if (digit && f.ph == N_INT) next(N_INT, true);
            else if (b == '.' && !integer) next(N_DOT, false);
            else if ((b == 'e' || b == 'E') && !integer) next(N_E, false);
            else if (!digit) end_then(c, b, out);
            return;
          case N_DOT:
            if (digit) next(N_FRAC, true);
            return;
          case N_FRAC:
            if (digit) next(N_FRAC, true);
            else if (b == 'e' || b == 'E') next(N_E, false);
            else end_then(c, b, out);
            return;
          case N_E:
            if (b == '+' || b == '-') next(N_ESIGN, false);
            else if (digit) next(N_EXP, true);
            return;
          case N_ESIGN:
            if (digit) next(N_EXP, true);
            return;
          case N_EXP:
            if (digit) next(N_EXP, true);
            else end_then(c, b, out);
            return;
          default:
            return;
        }
      }
      case F_LIT: {
        const Node &n = nodes[f.node];
        uint64_t keep = 0;
        bool whole = false;
        for (size_t i = 0; i < n.lits.size(); ++i) {
          if (!((f.m >> i) & 1)) continue;
          const std::string &l = n.lits[i];
          if (l.size() == f.a) whole = true;
          else if (static_cast<uint8_t>(l[f.a]) == b) keep |= 1ull << i;
        }
        if (whole) end_then(c, b, out);  // a complete literal ends at this byte (fork)
        if (keep) {
          Config k = c;
          Frame &g = k.top();
          g.m = keep;
          ++g.a;
          k.ws = 0;
          add(out, k);
        }
        return;
      }
      case F_KEY: {
        const Node &n = nodes[f.node];
        if (b == '"') {
          for (size_t i = 0; i < n.props.size(); ++i)
            if (((f.m >> i) & 1) && n.props[i].name.size() == f.a) {
              --c.depth;
              Frame &p = c.top();
              p.ph = O_KEY_DONE;
              p.a = static_cast<uint16_t>(i);
              p.b = static_cast<uint16_t>(i + 1);
              c.ws = 0;
              add(out, c);
              return;
            }
          return;
        }
        uint64_t keep = 0;
        for (size_t i = 0; i < n.props.size(); ++i)
          if (((f.m >> i) & 1) && n.props[i].name.size() > f.a && static_cast<uint8_t>(n.props[i].name[f.a]) == b) keep |= 1ull << i;
        if (!keep) return;
        f.m = keep;
        ++f.a;
        add(out, c);
        return;
      }
      default:
        return;
    }
  }

  // The top frame (a number or literal) ends before byte b: pop it, then feed b to what is below.
  void end_then(Config c, uint8_t b, std::vector<Config> &out) const {
    std::vector<Config> tmp;
    complete(c, tmp);
    for (auto &x : tmp) feed(x, b, out);
  }

  Config initial() const {
    Config c;
    c.depth = 1;
    c.f[0].t = F_VAL;
    c.f[0].node = static_cast<uint32_t>(root);
    return c;
  }

  // A plain string (no length bounds or pattern, not in an escape): every token without a quote, backslash or control
  // byte keeps it (the mask's fast path).
  bool plain_string(const Config &c) const {
    if (c.done || c.depth == 0) return false;
    const Frame &f = c.f[c.depth - 1];
    if (f.t != F_STR || f.ph != S_NORMAL) return false;
    const Node &n = nodes[f.node];
    return n.min_len == 0 && n.max_len < 0 && n.re < 0;
  }

  // The SpecT hooks
  using Cfg = Config;
  // 0 = walk the whole vocabulary, 1 = the plain tokens + a walk of the others (ConstraintVocab::Impl::plain / s_*)
  int fast(const std::vector<Config> &set) const { return set.size() == 1 && plain_string(set[0]) ? 1 : 0; }
  bool is_free(const std::vector<Config> &) const { return false; }  // c791: only the lazy DSML grammar has a no-mask state
};

// ---------------------------------------------------------------- c762: DeepSeek-V4.1 DSML calls (tool_choice required / named)
// The grammar of json_constraint.hpp's compile_dsml_call_constraint, byte by byte over the same vocabulary. A configuration is
// one position in the call block; inside a string="false" value it carries the JSON automaton's configuration (one Grammar per
// tool: the tool's "parameters" are the root its $refs resolve against). Nondeterminism (a JSON value that may end or go on, an
// enum text that is also a prefix of a longer one) is a set of configurations, as in the JSON automaton.

// No value may contain this (parser_dsv41.cpp cuts a value at the first "</｜DSML｜ parameter>" and an invoke at the first
// "</｜DSML｜ invoke>"); '<' is only at index 0, so a mismatch restarts the match at 1 on '<' and at 0 otherwise.
constexpr std::string_view kDsmlCut = "</｜DSML｜";

enum DP : uint8_t { D_LEAD, D_LSET, D_TNAME, D_PNAME, D_RAW, D_RLIT, D_JSON, D_DONE, D_FREE };
// c791: lazy mode (tool_choice auto): free text until the calls opener, then the grammar of the call block takes over
constexpr std::string_view kDsmlTrigger = "<｜DSML｜ calls>";
// literal sets (alternatives; none is a prefix of another in its set)
enum DL : uint8_t { L_OPEN, L_INVGT, L_BODY, L_STR, L_FLAG, L_TERM, L_AFTER, L_COUNT };
const std::vector<std::string> &dsml_set(int s) {
  static const std::vector<std::string> sets[L_COUNT] = {
      {"<｜DSML｜ calls>\n<｜DSML｜ invoke name=\""},                                       // L_OPEN (after the leading whitespace)
      {">\n"},                                                                             // L_INVGT (after the tool name's '"')
      {"<｜DSML｜ parameter name=\"", "</｜DSML｜ invoke>", "\n</｜DSML｜ invoke>"},        // L_BODY: a parameter or the invoke's end
      {" string=\""},                                                                      // L_STR (after the property name's '"')
      {"true\">", "false\">"},                                                             // L_FLAG
      {"</｜DSML｜ parameter>\n"},                                                         // L_TERM (the value's end)
      {"\n<｜DSML｜ invoke name=\"", "\n</｜DSML｜ calls>"},                                // L_AFTER: another invoke or the block's end
  };
  return sets[s];
}
constexpr int kDsmlLeadWs = 4;   // '\n' / ' ' bytes before the block
constexpr size_t kDsmlMaxProps = 64;  // properties per tool: DConfig::seen / DsmlTool::required are 64-bit sets
constexpr size_t kDsmlMaxName = 1024;  // bytes of a tool / property name or an enum text (DConfig::pos is 16-bit)
static_assert(kDsmlMaxProps <= 64, "seen / required are uint64_t bit sets");
constexpr int kDsmlFreeName = 64;  // bytes of a property name of a tool without "properties"

struct DConfig {
  uint8_t ph = D_LEAD, set = 0, cand = 0, ws = 0, k = 0;  // k: bytes of kDsmlCut matched at the end of the value so far
  uint16_t pos = 0, tool = 0, prop = 0, lo = 0, hi = 0;   // pos: in the literal / name; lo..hi: the names still matching
  uint64_t seen = 0;  // properties written in this invoke
  Config json;        // D_JSON only
  bool same(const DConfig &o) const {
    if (ph != o.ph || set != o.set || cand != o.cand || ws != o.ws || k != o.k || pos != o.pos || tool != o.tool || prop != o.prop ||
        lo != o.lo || hi != o.hi || seen != o.seen)
      return false;
    return ph != D_JSON || json.same(o.json);
  }
  void key(std::string &out) const {
    const uint8_t a[5] = {ph, set, cand, ws, k};
    const uint16_t b[5] = {pos, tool, prop, lo, hi};
    out.append(reinterpret_cast<const char *>(a), sizeof a);
    out.append(reinterpret_cast<const char *>(b), sizeof b);
    out.append(reinterpret_cast<const char *>(&seen), sizeof seen);
    if (ph == D_JSON) json.key(out);
  }
};

struct DsmlProp {
  std::string name;
  bool raw = false, js = false;  // string="true" / string="false" offered
  std::vector<std::string> lits;  // raw text restricted to these (sorted; an enum / const of strings); empty = any text
  int node = 0;                   // the value's node in the tool's Grammar
};
struct DsmlTool {
  std::string name;
  bool free = false;  // no "properties": any name, any value either way
  std::vector<DsmlProp> props;
  std::vector<uint16_t> by_name;  // props sorted by name
  uint64_t required = 0;
  Grammar g;
};

struct DsmlGrammar {
  using Cfg = DConfig;
  std::vector<DsmlTool> tools;
  std::vector<uint16_t> by_name;  // tools sorted by name
  bool single = false;
  bool lazy = false;  // c791: starts in D_FREE (see kDsmlTrigger)

  static void add(std::vector<DConfig> &out, const DConfig &c) {
    for (const auto &o : out)
      if (o.same(c)) return;
    if (out.size() < kMaxConfigs) out.push_back(c);
  }
  DConfig initial() const {
    DConfig c;
    if (lazy) c.ph = D_FREE;
    return c;
  }
  bool can_end(const DConfig &c) const { return c.ph == D_DONE || c.ph == D_FREE; }
  // c791: free text with no part of the opener matched: every token is allowed, no mask needed
  bool is_free(const std::vector<DConfig> &set) const { return set.size() == 1 && set[0].ph == D_FREE && set[0].k == 0; }
  int fast(const std::vector<DConfig> &set) const {
    if (set.size() != 1 || set[0].k != 0) return 0;
    const DConfig &c = set[0];
    if (c.ph == D_RAW) return 2;
    if (c.ph == D_JSON && tools[c.tool].g.plain_string(c.json)) return 2;
    return 0;
  }

  static uint8_t cut_step(uint8_t k, uint8_t b) {
    if (static_cast<uint8_t>(kDsmlCut[k]) == b) return static_cast<uint8_t>(k + 1);
    return b == '<' ? 1 : 0;
  }
  bool unused_left(const DConfig &c) const {
    const DsmlTool &t = tools[c.tool];
    if (t.free) return true;
    for (size_t i = 0; i < t.props.size(); ++i)
      if (!((c.seen >> i) & 1)) return true;
    return false;
  }
  bool required_done(const DConfig &c) const { return (c.seen & tools[c.tool].required) == tools[c.tool].required; }

  void enter(DConfig c, uint8_t set, uint16_t pos, std::vector<DConfig> &out) const {
    uint8_t cand = 1;
    if (set == L_BODY) cand = static_cast<uint8_t>((unused_left(c) ? 1 : 0) | (required_done(c) ? 6 : 0));
    else if (set == L_FLAG) {
      const DsmlTool &t = tools[c.tool];
      cand = t.free ? 3 : static_cast<uint8_t>((t.props[c.prop].raw ? 1 : 0) | (t.props[c.prop].js ? 2 : 0));
    } else if (set == L_AFTER) cand = single ? 2 : 3;
    if (!cand) return;
    c.ph = D_LSET;
    c.set = set;
    c.cand = cand;
    c.pos = pos;
    c.k = 0;
    c.lo = c.hi = 0;
    add(out, c);
  }
  // a finished literal of set s (alternative i)
  void done_lit(DConfig c, int s, int i, std::vector<DConfig> &out) const {
    c.cand = 0;
    c.pos = 0;
    switch (s) {
      case L_OPEN:
      case L_AFTER:
        if (s == L_AFTER && i == 1) {
          c.ph = D_DONE;
          c.set = 0;
          add(out, c);
          return;
        }
        c.ph = D_TNAME;
        c.set = 0;
        c.lo = 0;
        c.hi = static_cast<uint16_t>(by_name.size());
        add(out, c);
        return;
      case L_INVGT:
        c.seen = 0;
        enter(c, L_BODY, 0, out);
        return;
      case L_BODY:
        if (i == 0) {
          c.ph = D_PNAME;
          c.set = 0;
          c.lo = 0;
          c.hi = static_cast<uint16_t>(tools[c.tool].by_name.size());
          add(out, c);
        } else {
          enter(c, L_AFTER, 0, out);
        }
        return;
      case L_STR:
        enter(c, L_FLAG, 0, out);
        return;
      case L_FLAG: {
        const DsmlTool &t = tools[c.tool];
        c.set = 0;
        if (i == 0) {
          if (!t.free && !t.props[c.prop].lits.empty()) {
            c.ph = D_RLIT;
            c.lo = 0;
            c.hi = static_cast<uint16_t>(t.props[c.prop].lits.size());
          } else {
            c.ph = D_RAW;
          }
        } else {
          c.ph = D_JSON;
          c.json = Config{};
          c.json.depth = 1;
          c.json.f[0].t = F_VAL;
          c.json.f[0].node = static_cast<uint32_t>(t.free ? 0 : t.props[c.prop].node);  // node 0 = any JSON value (Compiler's fixed nodes)
        }
        c.k = 0;
        add(out, c);
        return;
      }
      case L_TERM:
        enter(c, L_BODY, 0, out);
        return;
      default:
        return;
    }
  }

  // Name bytes against a sorted list (names[order[lo..hi)] share their first pos bytes). '"' ends the name: the exact one is at lo
  // (a name sorts before the names it is a prefix of). ok(i) = original index i may be taken.
  template <class Name, class Ok>
  static bool name_step(uint16_t &lo, uint16_t &hi, uint16_t pos, uint8_t b, const std::vector<uint16_t> &order, Name name, Ok ok, int &chosen) {
    chosen = -1;
    if (b == '"') {
      if (lo < hi && name(order[lo]).size() == pos && ok(order[lo])) {
        chosen = order[lo];
        return true;
      }
      return false;
    }
    uint16_t nlo = hi, nhi = hi;
    bool any = false;
    for (uint16_t j = lo; j < hi; ++j) {
      const std::string &s = name(order[j]);
      if (s.size() > pos && static_cast<uint8_t>(s[pos]) == b) {
        if (nlo == hi) nlo = j;
        nhi = static_cast<uint16_t>(j + 1);
        any |= ok(order[j]);
      }
    }
    if (!any) return false;
    lo = nlo;
    hi = nhi;
    return true;
  }

  void feed(DConfig c, uint8_t b, std::vector<DConfig> &out) const {
    switch (c.ph) {
      case D_FREE:  // '<' occurs only at index 0 of the opener, so a mismatch restarts at 1 on '<' and at 0 otherwise
        if (static_cast<uint8_t>(kDsmlTrigger[c.k]) == b) {
          if (static_cast<size_t>(c.k) + 1 == kDsmlTrigger.size()) {
            c.k = 0;
            c.ph = D_LSET;
            c.set = L_OPEN;
            c.cand = 1;
            c.pos = static_cast<uint16_t>(kDsmlTrigger.size());
          } else {
            ++c.k;
          }
        } else {
          c.k = b == '<' ? 1 : 0;
        }
        add(out, c);
        return;
      case D_LEAD:
        if ((b == '\n' || b == ' ') && c.ws < kDsmlLeadWs) {
          ++c.ws;
          add(out, c);
          return;
        }
        c.ws = 0;
        c.ph = D_LSET;
        c.set = L_OPEN;
        c.cand = 1;
        c.pos = 0;
        [[fallthrough]];
      case D_LSET: {
        const auto &alts = dsml_set(c.set);
        uint8_t cand = 0;
        int fin = -1;
        for (size_t i = 0; i < alts.size(); ++i)
          if (((c.cand >> i) & 1) && alts[i].size() > c.pos && static_cast<uint8_t>(alts[i][c.pos]) == b) {
            cand |= static_cast<uint8_t>(1u << i);
            if (alts[i].size() == static_cast<size_t>(c.pos) + 1) fin = static_cast<int>(i);
          }
        if (!cand) return;
        if (fin >= 0) {
          done_lit(c, c.set, fin, out);
          return;
        }
        c.cand = cand;
        ++c.pos;
        add(out, c);
        return;
      }
      case D_TNAME: {
        int chosen = -1;
        if (!name_step(c.lo, c.hi, c.pos, b, by_name, [&](uint16_t i) -> const std::string & { return tools[i].name; }, [](uint16_t) { return true; }, chosen)) return;
        if (chosen >= 0) {
          c.tool = static_cast<uint16_t>(chosen);
          c.lo = c.hi = 0;
          enter(c, L_INVGT, 0, out);
          return;
        }
        ++c.pos;
        add(out, c);
        return;
      }
      case D_PNAME: {
        const DsmlTool &t = tools[c.tool];
        if (t.free) {
          if (b == '"') {
            if (c.pos == 0) return;
            c.prop = 0;
            enter(c, L_STR, 0, out);
            return;
          }
          if (b < 0x20 || b == '<' || c.pos >= kDsmlFreeName) return;
          ++c.pos;
          add(out, c);
          return;
        }
        int chosen = -1;
        const uint64_t seen = c.seen;
        if (!name_step(c.lo, c.hi, c.pos, b, t.by_name, [&](uint16_t i) -> const std::string & { return t.props[i].name; },
                       [seen](uint16_t i) { return !((seen >> i) & 1); }, chosen))
          return;
        if (chosen >= 0) {
          c.prop = static_cast<uint16_t>(chosen);
          c.seen |= 1ull << chosen;
          c.lo = c.hi = 0;
          enter(c, L_STR, 0, out);
          return;
        }
        ++c.pos;
        add(out, c);
        return;
      }
      case D_RAW:
        c.k = cut_step(c.k, b);
        if (c.k == kDsmlCut.size()) {
          enter(c, L_TERM, static_cast<uint16_t>(kDsmlCut.size()), out);
          return;
        }
        add(out, c);
        return;
      case D_RLIT: {
        const DsmlProp &p = tools[c.tool].props[c.prop];
        if (b == '<' && c.lo < c.hi && p.lits[c.lo].size() == c.pos) enter(c, L_TERM, 1, out);  // the text is one of the values: its end
        uint16_t nlo = c.hi, nhi = c.hi;
        for (uint16_t j = c.lo; j < c.hi; ++j)
          if (p.lits[j].size() > c.pos && static_cast<uint8_t>(p.lits[j][c.pos]) == b) {
            if (nlo == c.hi) nlo = j;
            nhi = static_cast<uint16_t>(j + 1);
          }
        if (nlo == nhi) return;
        c.lo = nlo;
        c.hi = nhi;
        ++c.pos;
        add(out, c);
        return;
      }
      case D_JSON: {
        const Grammar &g = tools[c.tool].g;
        if (b == '<' && g.can_end(c.json)) enter(c, L_TERM, 1, out);  // the value ends here
        const uint8_t k = cut_step(c.k, b);
        if (k == kDsmlCut.size()) return;  // the cut inside the value (a string): the parser would end the value there
        std::vector<Config> nx;
        g.feed(c.json, b, nx);
        for (auto &j : nx) {
          DConfig d = c;
          d.json = j;
          d.k = k;
          add(out, d);
        }
        return;
      }
      default:
        return;
    }
  }
};

}  // namespace

// ---------------------------------------------------------------- the vocabulary

struct ConstraintVocab::Impl {
  int64_t vocab = 0;
  std::vector<std::string> bytes;  // per id; empty = never allowed inside a document
  std::vector<int32_t> eos;
  // byte trie: node 0 = root; children as (byte, node) runs; ids ending at a node
  struct TNode {
    uint32_t child = 0, nchild = 0;  // into edges
    uint32_t ids = 0, nids = 0;  // into tok_ids
  };
  std::vector<TNode> nodes;
  std::vector<std::pair<uint8_t, uint32_t>> edges;
  std::vector<int32_t> tok_ids;
  // the tokens without a quote, backslash or control byte (free inside a plain string), as a mask,
  // and the trie of the others
  std::vector<uint64_t> plain;
  std::vector<TNode> s_nodes;
  std::vector<std::pair<uint8_t, uint32_t>> s_edges;
  std::vector<int32_t> s_tok_ids;
  // c762 (DSML values): the plain tokens without '<' as a mask (free in raw text and in a plain JSON string while no part of
  // "</｜DSML｜" is pending), and the trie of all the others
  std::vector<uint64_t> plain_nolt;
  std::vector<TNode> d_nodes;
  std::vector<std::pair<uint8_t, uint32_t>> d_edges;
  std::vector<int32_t> d_tok_ids;
  uint64_t fp = 0;  // fingerprint()

  static void build_trie(const std::vector<std::pair<std::string, int32_t>> &toks, std::vector<TNode> &nodes,
                         std::vector<std::pair<uint8_t, uint32_t>> &edges, std::vector<int32_t> &ids) {
    // toks sorted by bytes: build level by level with an explicit recursion over ranges
    nodes.assign(1, TNode{});
    edges.clear();
    ids.clear();
    struct Work {
      size_t lo, hi, depth;
      uint32_t node;
    };
    std::vector<Work> st{{0, toks.size(), 0, 0}};
    while (!st.empty()) {
      const Work w = st.back();
      st.pop_back();
      size_t i = w.lo;
      // ids ending exactly here
      TNode &tn = nodes[w.node];
      tn.ids = static_cast<uint32_t>(ids.size());
      while (i < w.hi && toks[i].first.size() == w.depth) ids.push_back(toks[i++].second);
      tn.nids = static_cast<uint32_t>(ids.size()) - tn.ids;
      // children
      std::vector<Work> kids;
      const uint32_t first_edge = static_cast<uint32_t>(edges.size());
      while (i < w.hi) {
        const uint8_t b = static_cast<uint8_t>(toks[i].first[w.depth]);
        size_t j = i;
        while (j < w.hi && static_cast<uint8_t>(toks[j].first[w.depth]) == b) ++j;
        const uint32_t child = static_cast<uint32_t>(nodes.size());
        nodes.push_back(TNode{});
        edges.push_back({b, child});
        kids.push_back({i, j, w.depth + 1, child});
        i = j;
      }
      nodes[w.node].child = first_edge;
      nodes[w.node].nchild = static_cast<uint32_t>(edges.size()) - first_edge;
      for (auto it = kids.rbegin(); it != kids.rend(); ++it) st.push_back(*it);
    }
  }
};

ConstraintVocab::ConstraintVocab() : impl_(std::make_unique<Impl>()) {}
ConstraintVocab::~ConstraintVocab() = default;
int64_t ConstraintVocab::vocab() const { return impl_->vocab; }
uint64_t ConstraintVocab::fingerprint() const { return impl_->fp; }
const std::vector<int32_t> &ConstraintVocab::eos() const { return impl_->eos; }

std::shared_ptr<const ConstraintVocab> ConstraintVocab::build(const Tokenizer &tok, int64_t model_vocab, const std::vector<int32_t> &eos) {
  std::shared_ptr<ConstraintVocab> v(new ConstraintVocab());
  Impl &m = *v->impl_;
  m.vocab = model_vocab;
  m.eos = eos;
  m.bytes.assign(static_cast<size_t>(model_vocab), {});
  m.plain.assign(static_cast<size_t>((model_vocab + 63) / 64), 0);
  m.plain_nolt.assign(m.plain.size(), 0);
  std::vector<std::pair<std::string, int32_t>> all, special, dsml;
  const int32_t n = std::min<int64_t>(tok.vocab_size(), model_vocab);
  for (int32_t id = 0; id < n; ++id) {
    if (tok.is_special(id)) continue;
    std::string s;
    tok.decode_piece(id, s, false);
    if (s.empty()) continue;
    bool plain = true, lt = false;
    for (unsigned char ch : s) plain &= ch != '"' && ch != '\\' && ch >= 0x20, lt |= ch == '<';
    if (plain) m.plain[static_cast<size_t>(id) >> 6] |= 1ull << (id & 63);
    else special.push_back({s, id});
    if (plain && !lt) m.plain_nolt[static_cast<size_t>(id) >> 6] |= 1ull << (id & 63);
    else dsml.push_back({s, id});
    all.push_back({s, id});
    m.bytes[static_cast<size_t>(id)] = std::move(s);
  }
  auto cmp = [](const auto &a, const auto &b) { return a.first < b.first || (a.first == b.first && a.second < b.second); };
  std::sort(all.begin(), all.end(), cmp);
  std::sort(special.begin(), special.end(), cmp);
  std::sort(dsml.begin(), dsml.end(), cmp);
  Impl::build_trie(all, m.nodes, m.edges, m.tok_ids);
  Impl::build_trie(special, m.s_nodes, m.s_edges, m.s_tok_ids);
  Impl::build_trie(dsml, m.d_nodes, m.d_edges, m.d_tok_ids);
  uint64_t h = 1469598103934665603ull;  // FNV-1a 64
  auto mix = [&h](const void *p, size_t len) {
    for (size_t i = 0; i < len; ++i) h = (h ^ static_cast<const uint8_t *>(p)[i]) * 1099511628211ull;
  };
  mix(&model_vocab, sizeof model_vocab);
  for (const std::string &b : m.bytes) {
    const uint32_t len = static_cast<uint32_t>(b.size());
    mix(&len, sizeof len);
    mix(b.data(), b.size());
  }
  for (int32_t e : m.eos) mix(&e, sizeof e);
  m.fp = h;
  return v;
}

// ---------------------------------------------------------------- spec + per-request constraint
// One template for both grammars (G = Grammar: JSON, G = DsmlGrammar: c762's DSML calls); G::Cfg is a configuration, G::fast()
// picks the mask's fast path.

namespace {

class ConstraintBase : public core::TokenConstraint {
 public:
  virtual bool complete() const = 0;
  int computed = 0;
};

template <class G>
class SpecT;

template <class G>
class ConstraintT final : public ConstraintBase {
 public:
  using Cfg = typename G::Cfg;
  ConstraintT(const SpecT<G> &s, int32_t start_after) : s_(s), wait_(start_after) { set_.push_back(s.grammar().initial()); }
  const uint64_t *allowed() override;
  void accept(int32_t token) override;
  bool complete() const override { return wait_ < 0 && !failed_ && s_.can_end(set_); }

 private:
  const SpecT<G> &s_;
  int32_t wait_;
  bool failed_ = false;
  std::vector<Cfg> set_;
  std::shared_ptr<const std::vector<uint64_t>> mask_;  // keeps the cached mask alive
};

template <class G>
class SpecT final : public core::ConstraintSpec {
 public:
  using Cfg = typename G::Cfg;
  SpecT(G g, std::shared_ptr<const ConstraintVocab> v, int32_t start_after, std::string wire)
      : g_(std::move(g)), v_(std::move(v)), start_after_(start_after), wire_(std::move(wire)) {}
  std::unique_ptr<core::TokenConstraint> start() const override { return std::make_unique<ConstraintT<G>>(*this, start_after_); }
  std::string wire() const override { return wire_; }
  const G &grammar() const { return g_; }
  const ConstraintVocab::Impl &vocab() const { return v_->impl(); }

  // The mask of a state, cached by its configurations.
  std::shared_ptr<const std::vector<uint64_t>> mask(const std::vector<Cfg> &set, bool &computed) const {
    std::string key;
    for (const auto &c : set) c.key(key);
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (const auto it = cache_.find(key); it != cache_.end()) {
        computed = false;
        return it->second;
      }
    }
    computed = true;
    auto m = std::make_shared<std::vector<uint64_t>>(compute(set));
    std::lock_guard<std::mutex> lk(mu_);
    if (cache_.size() >= kMaxMasks) cache_.clear();
    cache_.emplace(std::move(key), m);
    return m;
  }

  bool can_end(const std::vector<Cfg> &set) const {
    for (const auto &c : set)
      if (g_.can_end(c)) return true;
    return false;
  }

  void feed_all(const std::vector<Cfg> &in, uint8_t b, std::vector<Cfg> &out) const {
    out.clear();
    for (const auto &c : in) g_.feed(c, b, out);
  }

 private:
  std::vector<uint64_t> compute(const std::vector<Cfg> &set) const {
    const auto &V = vocab();
    std::vector<uint64_t> m(static_cast<size_t>((V.vocab + 63) / 64), 0);
    auto allow = [&](int32_t id) { m[static_cast<size_t>(id) >> 6] |= 1ull << (id & 63); };
    switch (g_.fast(set)) {
      case 1:  // a plain JSON string: every plain token keeps it; walk only the tokens with a quote / backslash / control byte
        m = V.plain;
        walk(set, V.s_nodes, V.s_edges, V.s_tok_ids, allow);
        break;
      case 2:  // c762: raw DSML text or a plain JSON string in a DSML value, no cut pending: also walk the tokens with '<'
        m = V.plain_nolt;
        walk(set, V.d_nodes, V.d_edges, V.d_tok_ids, allow);
        break;
      default:
        walk(set, V.nodes, V.edges, V.tok_ids, allow);
    }
    if (can_end(set))
      for (int32_t e : V.eos)
        if (e >= 0 && e < V.vocab) allow(e);
    return m;
  }

  template <class Allow>
  void walk(const std::vector<Cfg> &root, const std::vector<ConstraintVocab::Impl::TNode> &nodes,
            const std::vector<std::pair<uint8_t, uint32_t>> &edges, const std::vector<int32_t> &ids, Allow allow) const {
    if (nodes.empty()) return;
    std::vector<std::vector<Cfg>> level(2);
    level[0] = root;
    struct It {
      uint32_t node, e;
    };
    std::vector<It> st{{0, 0}};
    while (!st.empty()) {
      It &it = st.back();
      const auto &tn = nodes[it.node];
      if (it.e == tn.nchild) {
        st.pop_back();
        continue;
      }
      const auto [b, child] = edges[tn.child + it.e];
      ++it.e;
      const size_t d = st.size();
      if (level.size() <= d) level.resize(d + 1);
      feed_all(level[d - 1], b, level[d]);
      if (level[d].empty()) continue;
      const auto &cn = nodes[child];
      for (uint32_t k = 0; k < cn.nids; ++k) allow(ids[cn.ids + k]);
      if (cn.nchild) st.push_back({child, 0});
    }
  }

  G g_;
  std::shared_ptr<const ConstraintVocab> v_;
  int32_t start_after_;
  std::string wire_;
  mutable std::mutex mu_;
  mutable std::unordered_map<std::string, std::shared_ptr<const std::vector<uint64_t>>> cache_;
};

template <class G>
const uint64_t *ConstraintT<G>::allowed() {
  if (wait_ >= 0 || failed_ || s_.grammar().is_free(set_)) return nullptr;
  bool computed = false;
  mask_ = s_.mask(set_, computed);
  if (computed) ++this->computed;
  return mask_->data();
}

template <class G>
void ConstraintT<G>::accept(int32_t token) {
  if (wait_ >= 0) {
    if (token == wait_) wait_ = -1;
    return;
  }
  if (failed_) return;
  const auto &V = s_.vocab();
  if (std::find(V.eos.begin(), V.eos.end(), token) != V.eos.end()) return;
  if (token < 0 || token >= V.vocab || V.bytes[static_cast<size_t>(token)].empty()) {
    failed_ = true;
    return;
  }
  std::vector<Cfg> next;
  for (unsigned char b : V.bytes[static_cast<size_t>(token)]) {
    s_.feed_all(set_, b, next);
    set_.swap(next);
    if (set_.empty()) {
      failed_ = true;
      return;
    }
  }
}

using Spec = SpecT<Grammar>;
using DsmlSpec = SpecT<DsmlGrammar>;

// The vocabulary half of a wire text
void wire_vocab(const ConstraintVocab &v, json::Value &w) {
  w.set("vocab", json::Value::integer(v.vocab()));
  json::Value e = json::Value::array();
  for (int32_t x : v.eos()) e.push(json::Value::integer(x));
  w.set("eos", std::move(e));
  char fp[24];
  std::snprintf(fp, sizeof fp, "%016llx", static_cast<unsigned long long>(v.fingerprint()));
  w.set("fp", json::Value::string(fp));
}

}  // namespace

std::shared_ptr<const core::ConstraintSpec> compile_json_constraint(const json::Value &schema, bool raw_choice,
                                                                    std::shared_ptr<const ConstraintVocab> vocab, int32_t start_after,
                                                                    std::string &err) {
  Grammar g;
  if (raw_choice) {
    if (!schema.is_array() || schema.arr.empty()) {
      err = "guided_choice must be a non-empty list of strings";
      return nullptr;
    }
    if (schema.arr.size() > kMaxLits) {
      err = "guided_choice has more than " + std::to_string(kMaxLits) + " choices";
      return nullptr;
    }
    Compiler c(schema);
    Node n;
    n.k = K::literals;
    for (const auto &v : schema.arr) {
      if (!v.is_string() || v.str.empty()) {
        err = "guided_choice must be a list of non-empty strings";
        return nullptr;
      }
      n.lits.push_back(v.str);
    }
    g.nodes = std::move(c.nodes_);
    g.nodes.push_back(std::move(n));
    g.root = static_cast<int>(g.nodes.size()) - 1;
  } else {
    Compiler c(schema);
    const int root = c.compile(schema, 0);
    if (!c.err.empty()) {
      err = c.err;
      return nullptr;
    }
    g.nodes = std::move(c.nodes_);
    g.pats = std::move(c.pats_);
    g.root = root;
  }
  json::Value w = json::Value::object();  // c762: the wire form (WireConstraints::get compiles it again in an engine process)
  w.set("kind", json::Value::string("json"));
  w.set("schema", schema);
  w.set("raw", json::Value::boolean(raw_choice));
  w.set("start_after", json::Value::integer(start_after));
  wire_vocab(*vocab, w);
  return std::make_shared<Spec>(std::move(g), std::move(vocab), start_after, json::dump(w));
}

namespace {
// Which DSML forms a property's schema admits: string="true" (raw text; lits = the allowed texts when the schema is an enum /
// const of strings) and / or string="false" (a JSON value, checked against the schema). Raw text is offered only where nothing
// in the schema would check it: a string type without pattern / minLength / maxLength, an enum / const of strings, or no keyword
// at all. Everything else (a constrained string, anyOf / oneOf / allOf / $ref, any other type) takes the JSON form, which the
// JSON automaton checks (as the JSON tool_choice form does).
void dsml_forms(const json::Value &s, DsmlProp &p) {
  p.raw = p.js = false;
  p.lits.clear();
  if (s.is_bool() && !s.b) {  // false (nothing): the JSON form, whose compile refuses it as the JSON tool_choice form does
    p.js = true;
    return;
  }
  if (!s.is_object()) {  // true (anything)
    p.raw = p.js = true;
    return;
  }
  const json::Value *c = s.get("const");
  const json::Value *e = s.get_array("enum");
  if (c || e) {
    std::vector<const json::Value *> vals;
    if (c) vals.push_back(c);
    else
      for (const auto &v : e->arr) vals.push_back(&v);
    bool any_str = false;
    for (const json::Value *v : vals) {
      if (!v->is_string()) {
        p.js = true;
        continue;
      }
      any_str = true;
      if (v->str.find(kDsmlCut) == std::string::npos) p.lits.push_back(v->str);
    }
    std::sort(p.lits.begin(), p.lits.end());
    p.lits.erase(std::unique(p.lits.begin(), p.lits.end()), p.lits.end());
    // c783 fix: an enum next to ANY other checking keyword (pattern, length bounds, anyOf / oneOf / allOf / $ref / not / if) takes the JSON form, which checks all of them
    bool other = s.get("pattern") || s.get("minLength") || s.get("maxLength");
    for (const char *k : {"anyOf", "oneOf", "allOf", "$ref", "not", "if"}) other = other || s.get(k);
    p.raw = any_str && !p.lits.empty() && !other;
    if (!p.raw) p.js = true;
    return;
  }
  for (const char *k : {"anyOf", "oneOf", "allOf", "$ref", "not", "if"})
    if (s.get(k)) {
      p.js = true;
      return;
    }
  const bool checked_string = s.get("pattern") || s.get("minLength") || s.get("maxLength");
  const json::Value *t = s.get("type");
  if (t && t->is_string()) {
    if (t->str == "string" && !checked_string) p.raw = true;
    else p.js = true;
    return;
  }
  if (t && t->is_array()) {
    for (const auto &x : t->arr)
      if (x.is_string()) (x.str == "string" && !checked_string ? p.raw : p.js) = true;
    if (!p.raw && !p.js) p.js = true;
    return;
  }
  if (checked_string || s.get("properties") || s.get("additionalProperties") || s.get("required") || s.get("items")) {
    p.js = true;  // an object / array / checked string without "type" (the JSON automaton reads it so too)
    return;
  }
  p.raw = p.js = true;  // no keyword that checks anything: any value either way
}
}  // namespace

std::shared_ptr<const core::ConstraintSpec> compile_dsml_call_constraint(const json::Value &tools, bool single_call,
                                                                         std::shared_ptr<const ConstraintVocab> vocab, int32_t start_after,
                                                                         std::string &err, bool lazy) {
  if (!vocab) {
    err = "no vocabulary";
    return nullptr;
  }
  if (!tools.is_array() || tools.arr.empty()) {
    err = "tool_choice needs a non-empty tools list";
    return nullptr;
  }
  if (tools.arr.size() > 4096) {
    err = "more than 4096 tools";
    return nullptr;
  }
  DsmlGrammar g;
  g.single = single_call;
  g.lazy = lazy;
  for (const json::Value &t : tools.arr) {
    const json::Value *f = t.get_object("function");
    const std::string *nm = f ? f->get_string("name") : nullptr;
    if (!nm || nm->empty()) continue;  // as the JSON form: a tool without a name is never offered
    if (nm->size() > kDsmlMaxName) {
      err = "a tool name is longer than " + std::to_string(kDsmlMaxName) + " bytes";
      return nullptr;
    }
    if (nm->find('"') != std::string::npos || nm->find(kDsmlCut) != std::string::npos) {
      err = "tool name '" + *nm + "' cannot be written in a DSML call (a '\"' or \"</｜DSML｜\" in it)";
      return nullptr;
    }
    DsmlTool dt;
    dt.name = *nm;
    json::Value params;
    if (const json::Value *ps = f->get("parameters"); ps && ps->is_object()) {
      params = *ps;
    } else {  // no parameters: an empty object (as the JSON form's params_of)
      params = json::Value::object();
      params.set("type", json::Value::string("object"));
      params.set("properties", json::Value::object());
    }
    Compiler c(params);
    const json::Value *props = params.get_object("properties");
    if (!props) {  // c783 fix: "required" without "properties": the required names become unconstrained properties so they must appear (any other name is then refused)
      if (const json::Value *r = params.get_array("required")) {
        json::Value synth = json::Value::object();
        for (const auto &x : r->arr)
          if (x.is_string() && !x.str.empty()) synth.set(x.str, json::Value::object());
        if (!synth.obj.empty()) {
          params.set("properties", std::move(synth));
          props = params.get_object("properties");
        }
      }
    }
    if (!props) {
      dt.free = true;  // any parameter name, any value (an object schema without "properties" accepts any object)
    } else {
      if (props->obj.size() > kDsmlMaxProps) {
        err = "tool '" + dt.name + "' has more than " + std::to_string(kDsmlMaxProps) + " parameters";
        return nullptr;
      }
      for (const auto &[pname, psch] : props->obj) {
        if (pname.empty() || pname.size() > kDsmlMaxName || pname.find('"') != std::string::npos || pname.find('<') != std::string::npos) {
          err = "tool '" + dt.name + "': parameter name '" + pname + "' cannot be written in a DSML call";
          return nullptr;
        }
        DsmlProp p;
        p.name = pname;
        dsml_forms(psch, p);
        for (const std::string &l : p.lits)
          if (l.size() > kDsmlMaxName) {
            err = "tool '" + dt.name + "', parameter '" + pname + "': an enum value is longer than " + std::to_string(kDsmlMaxName) + " bytes";
            return nullptr;
          }
        p.node = c.compile(psch, 1);
        if (!c.err.empty()) {
          err = "tool '" + dt.name + "', parameter '" + pname + "': " + c.err;
          return nullptr;
        }
        dt.props.push_back(std::move(p));
      }
      if (const json::Value *r = params.get_array("required"))
        for (const auto &x : r->arr) {
          if (!x.is_string()) continue;
          bool found = false;
          for (size_t i = 0; i < dt.props.size(); ++i)
            if (dt.props[i].name == x.str) dt.required |= 1ull << i, found = true;
          if (!found) {
            err = "tool '" + dt.name + "': required property '" + x.str + "' is not in properties";
            return nullptr;
          }
        }
      for (size_t i = 0; i < dt.props.size(); ++i) dt.by_name.push_back(static_cast<uint16_t>(i));
      std::sort(dt.by_name.begin(), dt.by_name.end(), [&](uint16_t a, uint16_t b) { return dt.props[a].name < dt.props[b].name; });
    }
    dt.g.nodes = std::move(c.nodes_);
    dt.g.pats = std::move(c.pats_);
    dt.g.root = 0;
    g.tools.push_back(std::move(dt));
  }
  if (g.tools.empty()) {
    err = "no tool in the request has a name";
    return nullptr;
  }
  for (size_t i = 0; i < g.tools.size(); ++i) g.by_name.push_back(static_cast<uint16_t>(i));
  std::sort(g.by_name.begin(), g.by_name.end(), [&](uint16_t a, uint16_t b) { return g.tools[a].name < g.tools[b].name; });
  json::Value w = json::Value::object();
  w.set("kind", json::Value::string("dsml"));
  w.set("tools", tools);
  w.set("single", json::Value::boolean(single_call));
  if (lazy) w.set("lazy", json::Value::boolean(true));
  w.set("start_after", json::Value::integer(start_after));
  wire_vocab(*vocab, w);
  return std::make_shared<DsmlSpec>(std::move(g), std::move(vocab), start_after, json::dump(w));
}

std::shared_ptr<const core::ConstraintSpec> WireConstraints::get(const json::Value &wire, std::string &err) {
  const std::string *kind = wire.is_object() ? wire.get_string("kind") : nullptr;
  const json::Value *vv = kind ? wire.get("vocab") : nullptr, *ev = kind ? wire.get_array("eos") : nullptr, *sa = kind ? wire.get("start_after") : nullptr;
  const std::string *fp = kind ? wire.get_string("fp") : nullptr;
  if (!kind || !vv || !vv->is_int() || vv->num <= 0 || vv->num > (1 << 24) || !ev || !sa || !sa->is_int() || !fp) {
    err = "constraint: expected {kind, vocab, eos, fp, start_after, ...}";
    return nullptr;
  }
  std::vector<int32_t> eos;
  for (const auto &x : ev->arr)
    if (x.is_int()) eos.push_back(static_cast<int32_t>(x.num));
  const std::string key = json::dump(wire);
  std::lock_guard<std::mutex> lk(mu_);
  for (size_t i = 0; i < specs_.size(); ++i)
    if (specs_[i].first == key) {
      auto hit = specs_[i];
      specs_.erase(specs_.begin() + static_cast<std::ptrdiff_t>(i));
      specs_.push_back(hit);
      return hit.second;
    }
  std::shared_ptr<const ConstraintVocab> v;
  for (const auto &x : vocabs_)
    if (x->vocab() == static_cast<int64_t>(vv->num) && x->eos() == eos) v = x;
  if (!v) {
    v = ConstraintVocab::build(tok_, static_cast<int64_t>(vv->num), eos);
    vocabs_.push_back(v);
  }
  char mine[24];
  std::snprintf(mine, sizeof mine, "%016llx", static_cast<unsigned long long>(v->fingerprint()));
  if (*fp != mine) {
    err = "constraint: this engine's tokenizer differs from the server's (vocabulary fingerprint " + std::string(mine) + ", the server's " + *fp + ")";
    return nullptr;
  }
  const int32_t start_after = static_cast<int32_t>(sa->num);
  std::shared_ptr<const core::ConstraintSpec> spec;
  if (*kind == "json") {
    const json::Value *schema = wire.get("schema");
    const json::Value *raw = wire.get("raw");
    if (!schema) {
      err = "constraint: json without a schema";
      return nullptr;
    }
    spec = compile_json_constraint(*schema, raw && raw->is_bool() && raw->b, v, start_after, err);
  } else if (*kind == "dsml") {
    const json::Value *tools = wire.get_array("tools");
    const json::Value *single = wire.get("single");
    if (!tools) {
      err = "constraint: dsml without tools";
      return nullptr;
    }
    const json::Value *lazy = wire.get("lazy");
    spec = compile_dsml_call_constraint(*tools, single && single->is_bool() && single->b, v, start_after, err, lazy && lazy->is_bool() && lazy->b);
  } else {
    err = "constraint: unknown kind '" + *kind + "'";
    return nullptr;
  }
  if (!spec) return nullptr;
  specs_.emplace_back(key, spec);
  if (specs_.size() > 16) specs_.erase(specs_.begin());
  return spec;
}

WalkResult walk_constraint(const core::ConstraintSpec &spec, const std::vector<int32_t> &ids) {
  WalkResult r;
  auto c = spec.start();
  auto *k = static_cast<ConstraintBase *>(c.get());
  for (size_t i = 0; i < ids.size(); ++i) {
    const uint64_t *m = k->allowed();
    if (m && !((m[static_cast<size_t>(ids[i]) >> 6] >> (ids[i] & 63)) & 1)) {
      r.first_rejected = static_cast<int>(i);
      break;
    }
    k->accept(ids[i]);
  }
  r.complete = k->complete();
  r.masks_computed = k->computed;
  return r;
}

}  // namespace xenithium:text
