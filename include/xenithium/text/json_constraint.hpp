// Structured output: a JSON schema (response_format json_schema / json_object, guided_json)
// or a list of choices (guided_choice) compiled into a token-level constraint for the engine.
// The grammar is a byte-level pushdown automaton over JSON, specialised by the schema. A state is a
// small set of configurations (anyOf / type lists / literal prefixes fork it); each configuration is
// a stack of frames (object, array, string, number, literal) plus the current whitespace run. The
// allowed tokens of a state are found by walking the vocabulary's byte trie from that state and
// keeping every token whose bytes the automaton accepts; masks are cached per state in the compiled
// spec, which the server shares between requests with the same schema.
// Where the semantics differ from plain JSON
// Schema: object properties appear in schema order (each optional one may be skipped, every
// required one must appear), and additionalProperties defaults to false; an object schema without
// a "properties" keyword accepts any object. Whitespace is allowed between tokens inside the value, at
// most 32 bytes per run (a greedy model would otherwise emit whitespace until max_tokens), and not
// before or after the root value. A string's "pattern" (json_regex.hpp) is matched on its decoded value; there a
// \uXXXX escape may not be a surrogate (a character outside the BMP is written as its UTF-8 bytes), and the bytes
// must be valid UTF-8. With minLength / maxLength too, every byte must leave a match of an allowed length, and an
// escape is offered only where one can continue, so a patterned string never reaches a state with no way out. A
// pattern next to anyOf / oneOf / allOf applies to the strings of their branches (the same value).
// Not supported (400 at compile): patternProperties, prefixItems, not, if/then/else, a pattern json_regex.hpp
// refuses, a pattern next to (or around) $ref, two different patterns on one string, a pattern no string of the
// allowed lengths matches, more than 128 different patterns or 16384 DFA states in one schema (enum / const
// patterns count), more pattern work than a budget (~0.4 s), enum/const sets over 64 values, more than 64
// properties in one object, property names that need JSON escapes, nesting over 24.
// Changed in 2026 by nxtlvltech for an unofficial Qwen4-35B-A3B / Arc Pro B70 port (not upstream; see NOTICE, CHANGES.md).
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "xenithium/core/engine.hpp"
#include "xenithium/text/tokenizer.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::text {

// The vocabulary as bytes, with its trie; built once per tokenizer and shared by every grammar.
class ConstraintVocab {
 public:
  // model_vocab: the logits row length (may exceed the tokenizer's ids; those are never allowed).
  // eos: the ids that may end a complete document. Special tokens are never allowed inside one.
  static std::shared_ptr<const ConstraintVocab> build(const Tokenizer &tok, int64_t model_vocab, const std::vector<int32_t> &eos);
  ~ConstraintVocab();
  int64_t vocab() const;
  // c762: FNV-1a over the vocabulary size, every id's bytes and the EOS ids: an engine process compiling a sent constraint
  // checks its own tokenizer gives the same vocabulary (WireConstraints).
  uint64_t fingerprint() const;
  const std::vector<int32_t> &eos() const;
  struct Impl;
  const Impl &impl() const { return *impl_; }

 private:
  ConstraintVocab();
  std::unique_ptr<Impl> impl_;
};

// Compiles a schema (raw_choice: `schema` is a JSON array of strings, matched as raw text:
// guided_choice). start_after >= 0: the constraint starts after this token id has been
// emitted (the reasoning end, `</think>, for a thinking chat); every token is allowed before it.
// nullptr + err (a message for a 400) when the schema uses something the grammar cannot express.
std::shared_ptr<const core::ConstraintSpec> compile_json_constraint(const json::Value &schema, bool raw_choice,
                                                                    std::shared_ptr<const ConstraintVocab> vocab, int32_t start_after,
                                                                    std::string &err);

// c762: tool_choice "required" / a named function for DeepSeek-V4.1, in the model's OWN call format (DSML, what the dsv41
// template renders for an assistant's calls and parser_dsv41.cpp reads), not as JSON: after up to 4 bytes of '\n' / ' ' the
// output is exactly
//   <｜DSML｜ calls>\n (<｜DSML｜ invoke name="TOOL">\n (<｜DSML｜ parameter name="P" string="true|false">VALUE</｜DSML｜ parameter>\n)*
//   ["\n"]</｜DSML｜ invoke>\n)+ </｜DSML｜ calls>  then an EOS id,
// with invokes joined by "\n". TOOL is one of `tools` (the request's list; a named function = a one-tool list), P one of that tool's
// properties (each at most once, any order; every "required" one before the invoke closes; a tool without "properties" takes any
// name). string="true" (raw text) is offered only where nothing in the schema would check it (a plain string type, an enum / const
// of strings: then only its values, a schema with no keyword); string="false" (a JSON value, checked by the JSON automaton above
// against the property's schema) for everything else. No VALUE contains "</｜DSML｜" (the parser cuts at the first one). single_call: one invoke
// (named function, parallel_tool_calls false); else one or more. start_after as compile_json_constraint.
// nullptr + err (a message for a 400): no usable tool, a property name with '"' or '<', a name / enum text over 1024 bytes, a schema
// c791 lazy (tool_choice auto): the output is free text (every token allowed, no mask) until "<｜DSML｜ calls>" is written; from there the
// call block is constrained as above; a reply that never opens one is unconstrained and may end anywhere.
// the JSON automaton refuses (a false schema, a required name not in properties, as the JSON form), > 64 properties in one tool.
std::shared_ptr<const core::ConstraintSpec> compile_dsml_call_constraint(const json::Value &tools, bool single_call,
                                                                         std::shared_ptr<const ConstraintVocab> vocab, int32_t start_after,
                                                                         std::string &err, bool lazy = false);

// c762: the receiving side of core::ConstraintSpec::wire() (an engine in its own process, the DeepSeek one): compiles the same
// grammar against this process's tokenizer, after checking the vocabulary is the sender's (size, EOS ids, fingerprint); specs
// are cached by their wire text (their token masks with them), vocabularies by (size, EOS ids). Thread-safe.
class WireConstraints {
 public:
  explicit WireConstraints(const Tokenizer &tok) : tok_(tok) {}
  std::shared_ptr<const core::ConstraintSpec> get(const json::Value &wire, std::string &err);

 private:
  const Tokenizer &tok_;
  std::mutex mu_;
  std::vector<std::shared_ptr<const ConstraintVocab>> vocabs_;
  std::vector<std::pair<std::string, std::shared_ptr<const core::ConstraintSpec>>> specs_;  // most recent last (16 kept)
};

// For the gates: walk `text` through a fresh constraint of `spec` token by token (the tokenizer's
// ids), checking at each token that it is in the allowed set. Returns the index of the first token
// that was not allowed, or -1 when every token was; `complete` = the document may end there (EOS
// allowed). Also counts the states whose mask had to be computed.
struct WalkResult {
  int first_rejected = -1;
  bool complete = false;
  int masks_computed = 0;
};
WalkResult walk_constraint(const core::ConstraintSpec &spec, const std::vector<int32_t> &ids);

}  // namespace xenithium:text
