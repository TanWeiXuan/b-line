#!/usr/bin/env python3
"""c681: golden token ids of DeepSeek-V4.1-Flash-1214's tokenizer (Hugging Face `tokenizers`, the checkpoint's own tokenizer.json) for the text cases of
tests/test_ds41_bridge_e2e.cpp's tokenizer section.   python3 gen_tokenizer_golden.py /path/to/tokenizer.json > tokenizer_golden_dsv41.json
Plain text only (added_tokens off: the chat template's control tokens are covered by chat_spans_golden_dsv41.json); the texts are written here, no private data."""
import json, sys
from tokenizers import Tokenizer, pre_tokenizers
tk = Tokenizer.from_file(sys.argv[1])
TEXTS = [
 "Hello, world!", "  leading spaces and trailing spaces  ", "tabs\tand\nnewlines\r\nand\n\n\nblank lines", "x=1+2*3;  y = f(a, b)  # comment",
 "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n", "#include <vector>\nint main() { std::vector<int> v{1,2,3}; return v.size(); }",
 "1234567890 12345 123 1,234.56 3.14159 0x7fffffff 2026-12-14", "The year 2026 had 365 days; version 4.1.2-rc1.",
 '"quoted"lookup (parens)ok [brackets]word {braces}text <tag>name </tag>after', "a.b.c a_b_c a-b-c a/b/c a:b a;b a?b a!b a@b a#b $a %a ^a &a *a ~a `a |a",
 "don't can't I'm we're they've she'll he'd it's", "CamelCaseWord camelCaseWord SNAKE_CASE snake_case HTTPServer parseHTTPResponse",
 "你好，世界！这是一个测试。日本語のテキストです。ひらがなカタカナ", "한국어 텍스트 입니다 — 한글", "Привет, мир! Это тест.", "مرحبا بالعالم", "नमस्ते दुनिया",
 "café naïve résumé Zürich señor Ångström", "emoji 😀🎉 and symbols ©®™ → ← ≤ ≥ ∑ √ ∞", "é combining é̂ marks and क्ष virama",
 "<tool_result>sunny</tool_result>\n\n<tool_result>rainy</tool_result>", '<｜DSML｜ invoke name="get_weather">', "</think>answer after thinking", "<think>reasoning</think>",
 "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}", "SELECT * FROM users WHERE id = 42 AND name LIKE '%bob%';",
 "https://example.com/path/to/page?x=1&y=2#frag user@example.com", "  \n  \n", "", " ", "a", "\n", "......", "!!!???", "word,word;word", "word. Word! Word?",
 "Line one.\nLine two.\n\nParagraph two with  double  spaces.\n\n\n",
]
out = {"source": "tokenizers.Tokenizer.from_file(tokenizer.json).encode(text, add_special_tokens=False) of DeepSeek-V4.1-Flash-1214 (MIT)", "cases": []}
for t in TEXTS:
    out["cases"].append({"text": t, "ids": tk.encode(t, add_special_tokens=False).ids})
json.dump(out, sys.stdout, ensure_ascii=False, indent=0)
print()
