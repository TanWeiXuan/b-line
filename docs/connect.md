# Connect your tools

<sub>Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see [LICENSE](../LICENSE), [NOTICE](../NOTICE)).</sub>

B-Line exposes a standard OpenAI-compatible HTTP API (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, and
`/v1/models`) with streaming, tool calling, reasoning output, and optional vision input (`XEN_VISION=1`), plus the
Anthropic Messages API (`/v1/messages`). Any OpenAI- or Anthropic-compatible coding agent, editor plugin, or chat UI
can talk to it directly.

## The three values every client needs

| Setting | Default (`scripts/install.sh`) | Notes |
| --- | --- | --- |
| **Base URL** | `http://127.0.0.1:8000/v1` | Uses your `--port`. For another computer on your LAN, see [Reach the API from another computer](install.md#reach-the-api-from-another-computer). |
| **API key file** | `~/.local/share/bline/api-key` | Mode `600`, random, never printed (`./api-key` with `scripts/docker.sh`). Send as `Authorization: Bearer <key>`. Never put the key in URLs, git-tracked files, or logs. |
| **Model ID** | `qwen4-35b-a3b` | `qwen4-35b-a3b-w8` with `--bits 8`; `qwen38-flash-next-w4a16-intel` with `--model qwen38`; or your `XEN_SERVED_NAME`. |

You can also view your live `api_base_url`, `key_file_path`, and active model ID in the built-in web UI (`/ui` -> **Setup** tab: `http://127.0.0.1:8000/ui` by default, `/` redirects to `/ui`, or your `--ui-port` if split).

### Quick check (key stays off the command line)

```bash
# Confirm the server answers and print the active model ID
curl -s http://127.0.0.1:8000/v1/models \
  -H @<(printf 'Authorization: Bearer %s\n' "$(cat ~/.local/share/bline/api-key)")
```

For CLI tools that read the key from an environment variable, load it from the file in the shell that launches the tool
(never hardcode the key in a config file):

```bash
export BLINE_API_KEY="$(cat ~/.local/share/bline/api-key)"
```

---

## Quick CLI (`bline-ctl.sh connect`)

One command prints the exact snippet and the launch line for a tool, reading your live `layout` (base URL, served
model ID, key file) instead of the defaults in the table above. It works before `install.sh` has written a layout
too (then it uses the defaults and says so).

```bash
scripts/bline-ctl.sh connect list               # every supported tool, and whether --write applies to it
scripts/bline-ctl.sh connect codex              # dry run (the default): snippet + launch command, no file touched
scripts/bline-ctl.sh connect opencode --dry-run
scripts/bline-ctl.sh connect continue --write   # back up the old file, then replace it atomically
scripts/bline-ctl.sh connect codex --check      # live /health + authenticated /v1/models check
scripts/bline-ctl.sh connect aider --json       # machine-readable output (never contains the key)
```

`--write` applies only to the file-backed tools: `codex` (`~/.codex/config.toml`), `opencode`
(`~/.config/opencode/opencode.json`) and `continue` (`~/.continue/config.yaml`). `cline`, `aider` and `openwebui`
are UI/environment setups: they print the values to paste or run, and say so instead of writing anything.

Security properties you can rely on:

- Every generated config references the key **by name** (`env_key = "BLINE_API_KEY"`, `"{env:BLINE_API_KEY}"`,
  `${{ secrets.BLINE_API_KEY }}`) or reads the key file at launch time (`$(cat <keyfile>)`). The raw API key is
  never printed, never logged, never put in a URL, and never written into a config file.
- `--write` creates missing parent folders, **refuses a symlink target**, and saves a timestamped
  `<target>.bak-<YYYYMMDDTHHMMSSZ>` backup before the atomic `tmp` + rename replace.
- `opencode` merges `provider.bline` into your existing `opencode.json`, keeps every other provider and top-level
  key, and fails loudly rather than clobbering a corrupt file. `codex` rewrites only its own
  `# --- bline-connect begin ---` / `# --- bline-connect end ---` managed block, so your other providers and
  profiles survive, and re-running is idempotent. `continue` inserts its model entry under `models:` the same way.
- `--check` talks to the running server (`GET /health`, then `GET /v1/models` with `Authorization: Bearer <key>`),
  confirms the model ID is actually served, exits non-zero with a plain fix when it is not, and still never prints
  the key.
- `--target PATH` writes a specific file instead of the tool's default, and `--bline-home DIR` reads another
  install's layout (handy for a second B-Line home or a test folder).

---

## Codex CLI

B-Line implements the stateless OpenAI Responses API (`/v1/responses`), which Codex CLI uses directly. Add a provider and
profile in `~/.codex/config.toml` (the file stores only the variable *name*, not the key):

```toml
[model_providers.bline]
name = "B-Line (local)"
base_url = "http://127.0.0.1:8000/v1"
env_key = "BLINE_API_KEY"
wire_api = "responses"

[profiles.bline]
model_provider = "bline"
model = "qwen4-35b-a3b"
```

Start Codex CLI with the key loaded from the file:

```bash
BLINE_API_KEY="$(cat ~/.local/share/bline/api-key)" codex --profile bline
```

## OpenCode

Add a custom OpenAI-compatible provider to `~/.config/opencode/opencode.json` (or your project's `opencode.json`). The
`{env:BLINE_API_KEY}` placeholder reads the key from your environment so no secret sits in JSON:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "bline": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "B-Line (local)",
      "options": {
        "baseURL": "http://127.0.0.1:8000/v1",
        "apiKey": "{env:BLINE_API_KEY}"
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4-35B-A3B (B-Line)"
        }
      }
    }
  },
  "model": "bline/qwen4-35b-a3b"
}
```

Launch OpenCode with:

```bash
BLINE_API_KEY="$(cat ~/.local/share/bline/api-key)" opencode
```

## Cline (VS Code / Cursor)

In the Cline settings panel:

1. **API Provider:** `OpenAI Compatible`
2. **Base URL:** `http://127.0.0.1:8000/v1`
3. **API Key:** copy the contents of `~/.local/share/bline/api-key` into Cline's key field (stored in VS Code SecretStorage, not in your project files)
4. **Model ID:** `qwen4-35b-a3b` (or your active ID from `/v1/models`)

## Continue (`~/.continue/config.yaml`)

Point Continue at B-Line's OpenAI endpoint and supply `BLINE_API_KEY` through Continue's secrets or your shell
environment (never commit a raw key):

```yaml
name: B-Line Local
version: 1.0.0
schema: v1
models:
  - name: B-Line Qwen4-35B-A3B
    provider: openai
    model: qwen4-35b-a3b
    apiBase: http://127.0.0.1:8000/v1
    apiKey: ${{ secrets.BLINE_API_KEY }}
    roles:
      - chat
      - edit
      - apply
```

## Open WebUI

If Open WebUI runs on the same machine:

- **Environment variables:**
  ```bash
  export OPENAI_API_BASE_URL="http://127.0.0.1:8000/v1"
  export OPENAI_API_KEY="$(cat ~/.local/share/bline/api-key)"
  ```
- **Or in the UI:** **Admin Panel -> Settings -> Connections -> OpenAI API**, set URL to `http://127.0.0.1:8000/v1` and
  paste the key from `~/.local/share/bline/api-key`.
- **Docker note:** if Open WebUI runs inside its own container, `127.0.0.1` inside the container is the container itself,
  not the host. Either run Open WebUI with `--network host` or bind B-Line to your LAN/bridge IP (`--host`, see
  [install.md](install.md#reach-the-api-from-another-computer)). Never expose plain HTTP to the internet.

## Aider

```bash
OPENAI_API_BASE="http://127.0.0.1:8000/v1" \
OPENAI_API_KEY="$(cat ~/.local/share/bline/api-key)" \
  aider --model openai/qwen4-35b-a3b
```

## Claude Code

Claude Code speaks the Anthropic Messages API (`/v1/messages`), which B-Line serves directly (since 1.1; stateless,
over the same chat path as `/v1/chat/completions`), so no proxy is needed. Point it at the server root (not `/v1`) and
name the served model for every model slot Claude Code uses:

```bash
ANTHROPIC_BASE_URL="http://127.0.0.1:8000" \
ANTHROPIC_AUTH_TOKEN="$(cat ~/.local/share/bline/api-key)" \
ANTHROPIC_MODEL="qwen4-35b-a3b" \
ANTHROPIC_DEFAULT_HAIKU_MODEL="qwen4-35b-a3b" \
ANTHROPIC_DEFAULT_SONNET_MODEL="qwen4-35b-a3b" \
ANTHROPIC_DEFAULT_OPUS_MODEL="qwen4-35b-a3b" \
  claude
```

The key goes in `ANTHROPIC_AUTH_TOKEN` (sent as `Authorization: Bearer`) or `ANTHROPIC_API_KEY` (sent as `x-api-key`);
B-Line accepts both. Thinking blocks, tool use, streaming and `/v1/messages/count_tokens` work; Claude Code's web search
uses an Anthropic-hosted tool and is refused (400). Clients' fixed `max_tokens` is shortened to the context room left;
a conversation past the context gets the API's "prompt is too long", which Claude Code answers by compacting. Older
B-Line versions (1.0.x) have no `/v1/messages`: there, use a local Anthropic-to-OpenAI translation proxy (such as
LiteLLM) pointed at `http://127.0.0.1:8000/v1`, or Codex CLI, OpenCode, Cline, Continue, or Aider above.

## Python (`openai` SDK) and `curl`

Read the key file at call time — never hardcode it or pass it in a URL:

```python
from pathlib import Path
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key=Path("~/.local/share/bline/api-key").expanduser().read_text(encoding="utf-8").strip(),
)

resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Write a 3-line Python Fibonacci generator."}],
)
print(resp.choices[0].message.content)
```

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H @<(printf 'Authorization: Bearer %s\n' "$(cat ~/.local/share/bline/api-key)") \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}],"max_tokens":128}'
```

---

## Tips for coding tools on B-Line

- **404 on model name:** B-Line refuses unknown model IDs. Check `GET /v1/models` for the active name, or add
  `XEN_SERVED_NAME=<expected-id>` to `~/.local/share/bline/copies.env` and restart (`scripts/bline-ctl.sh stop &&
  scripts/bline-ctl.sh start`) when a client expects a specific ID.
- **Reasoning and `max_tokens`:** Reasoning streams in `delta.reasoning` (`message.reasoning`) and counts toward
  `max_tokens`. Give coding agents enough `max_tokens` so long reasoning does not leave `content` empty (B-Line's
  serve scripts also cap runaway thinking at `XEN_THINKING_BUDGET=8192`). For best coding accuracy send
  `"reasoning_effort": "xhigh"`; to turn thinking off send `"enable_thinking": false` or `"reasoning_effort": "off"`
  ([qwen4-best-answers.md](qwen4-best-answers.md)).
- **Multi-copy router (`bline-router.py`):** Conversations with the same system prompt and first user message stick to
  one copy for prefix-cache reuse. Request bodies must send `Content-Length` (`Transfer-Encoding: chunked` request
  uploads return `411`).
- **Keep the key out of URLs and logs:** Always pass the key in the `Authorization: Bearer` header (or environment
  variable loaded from `~/.local/share/bline/api-key`). Never append it as a query parameter, never print it in CI logs,
  and never commit it to a repository.
