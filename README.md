# Mofu

**A local, open-source fusion router for AI coding agents. Configure models once. Use them everywhere.**

Mofu is *not* an agent. It's the model/fusion/account/router layer **underneath**
agents. Configure your providers, keys, and model preferences once, then point any
OpenAI-compatible client (OpenClaw, Pi, Cursor, Continue, Aider, Codex-like and
Claude-like CLIs, …) at a single local endpoint:

```txt
Base URL: http://localhost:8787/v1
API key:  mofu-local
Model:    mofu/fusion-coder
```

Behind that one model name, Mofu runs **Fusion**: several models solve your task
independently, a judge compares them, and a synthesizer writes the best final
answer — all through one stable OpenAI-compatible API.

The next step is **Fusion Graph**: user-defined model collaboration graphs with
panels, judges, synthesizers, groups, cascades, debates, and meta-judges. See
[`docs/fusion-graph.md`](docs/fusion-graph.md).

```txt
Coding agent / client
  -> Mofu OpenAI-compatible API
  -> virtual model / fusion planner
  -> model/channel registry
  -> LiteLLM provider layer
  -> OpenAI / Anthropic / Gemini / DeepSeek / Qwen / Kimi / GLM / Ollama / local / …
```

## Install & run

Mofu uses [`uv`](https://docs.astral.sh/uv/). Python 3.11+ (pinned to 3.12).

```bash
uv sync                      # create the venv and install deps
uv run mofu init             # write ~/.mofu/config.yaml
# add provider API keys to .env, or export them in your shell
uv run mofu doctor           # check config, keys, trace store, port
uv run mofu serve            # start http://127.0.0.1:8787
```

Then from any agent/client use the values printed by:

```bash
uv run mofu export generic-openai
```

## CLI

| Command | What it does |
|---|---|
| `mofu init` | Create `~/.mofu/config.yaml`. |
| `mofu serve` | Start the local router. |
| `mofu doctor` | Diagnose config, deps, keys, trace store, port. |
| `mofu models` | Show virtual models and their resolved backends. |
| `mofu export generic-openai` | Print generic OpenAI client setup. |
| `mofu export openclaw` | Print OpenClaw provider setup. |
| `mofu export pi` | Print Pi Agent provider setup. |

## Endpoints

```txt
GET  /health
GET  /v1/models
POST /v1/chat/completions     # OpenAI-compatible (direct or fusion, streaming or not)
POST /v1/fusion               # always runs fusion
GET  /mofu/traces             # recent trace metadata
GET  /mofu/registry           # alias map + resolved channels
```

## Virtual models

| Model | What it is |
|---|---|
| `mofu/fast` | One fast backend model, latency optimized. |
| `mofu/fusion-coder` | Flagship fusion: frontier + chinese + fast panel → strong judge → synthesis. |
| `mofu/fusion-architect` | Heavier panel for architecture / multi-file reasoning. |
| `mofu/fusion-budget` | **Cheapest working fusion — start here.** |
| `mofu/local-private` | Local models only; never leaves your machine. |

You can also request **any** LiteLLM model id directly (e.g.
`anthropic/claude-sonnet-4-5`) and Mofu acts as a thin proxy.
For OpenCode Go models, use `opencode/<model-id>` plus `OPENCODE_API_KEY`.
Mofu routes OpenAI-compatible Go models through `https://opencode.ai/zen/go/v1`
and Anthropic-style Go models like MiniMax M3 through `/messages`.

## Config

`~/.mofu/config.yaml` is human- and agent-readable. Channels are ordered,
provider-agnostic candidate lists — Mofu picks the first candidate whose API key
is present. Drop in **any** model string: native (`deepseek/deepseek-chat`),
OpenRouter (`openrouter/z-ai/glm-4.6`), or local (`ollama/qwen2.5-coder`). Mofu
aliases like `openai/gpt-latest` resolve to concrete ids via the living registry
and can be overridden under `registry.aliases`.

Mofu auto-loads `.env` from your current project tree and `~/.mofu/.env` before
resolving config or provider keys. Real shell environment variables win over
`.env` values. The local `.env` file is gitignored.

Example OpenCode Go override for the Chinese coder channel:

```yaml
registry:
  aliases:
    deepseek/latest: opencode/deepseek-v4-pro
    kimi/latest: opencode/kimi-k2.7-code
    minimax/latest: opencode/minimax-m3
```

See [`examples/config.yaml`](examples/config.yaml).

> The seeded "latest" model ids are current as of June 2026 (Claude Opus 4.8 /
> Sonnet 4.6 / Haiku 4.5, GPT-5.5 / GPT-5.3-Codex / GPT-5.4-mini, Gemini 3.1 Pro /
> 3.5 Flash, DeepSeek V4, Kimi K2.6, GLM-5, …) and resolve via the registry. Edit
> them freely under `registry.aliases`; Mofu deliberately avoids stale defaults.

## Fusion

```txt
1. Send the prompt to panel models in parallel.
2. Collect successful outputs (one slow/failing model never blocks the rest).
3. Judge compares outputs and returns structured JSON.
4. Synthesizer writes the final answer.
5. Return it in OpenAI-compatible form.
```

Graceful degradation: a failed panel model is skipped; a failed/garbled judge
falls back to raw panel text; a failed synthesizer returns the best panel answer.

## Privacy

Local-first. Prompts and outputs are **not** logged by default. Traces store
metadata only (model names, status, latency, usage, approx cost) — never prompts,
outputs, or API keys. Provider keys are read from environment variables.

## Development

```bash
uv run pytest
```

Mofu talks to providers only through the `LLMBackend` abstraction (LiteLLM today),
so native adapters can be added later without touching the rest of the system.
