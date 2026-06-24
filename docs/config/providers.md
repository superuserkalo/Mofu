# Providers and gateways

Mofu uses LiteLLM as its backend provider layer. Any model string LiteLLM
understands can appear in a direct model, fusion panel, fusion synthesizer, judge,
channel candidate, or registry alias.

Provider keys come from the shell environment, a local `.env`, or
`~/.mofu/.env`.

## Provider config

The only provider block in the current config schema is:

```yaml
providers:
  litellm:
    enabled: true
```

`enabled` defaults to `true`. Mofu's current runtime backend is LiteLLM.

## Model ids

Use concrete model ids directly:

```yaml
models:
  mofu/sonnet:
    type: direct
    model: anthropic/claude-sonnet-latest

  mofu/openrouter-glm:
    type: direct
    model: openrouter/z-ai/glm-5

  mofu/local:
    type: direct
    model: ollama/qwen-coder
```

Common families:

- Native providers supported by LiteLLM, such as `anthropic/...`, `openai/...`,
  `google/...`, `deepseek/...`, and `gemini/...` ids.
- OpenRouter ids such as `openrouter/z-ai/glm-5`, with `OPENROUTER_API_KEY`.
- Local ids such as `ollama/...` and `lmstudio/...`.
- OpenCode Go ids such as `opencode/deepseek-v4-pro`, with
  `OPENCODE_API_KEY` or `OPENCODE_GO_API_KEY`.

Run `mofu doctor` to see which configured concrete models have visible keys.

## OpenCode Go

OpenCode models use the `opencode/` prefix:

```yaml
channels:
  chinese_coder:
    strategy: best_recent_coding_eval
    candidates:
      - opencode/deepseek-v4-pro
      - opencode/kimi-k2.7-code
      - opencode/minimax-m3
```

Environment variables:

- `OPENCODE_API_KEY` or `OPENCODE_GO_API_KEY` for the key.
- `OPENCODE_API_BASE`, `OPENCODE_BASE_URL`, or `OPENCODE_GO_API_BASE` to
  override the default base URL.

Mofu routes most `opencode/...` models as OpenAI-compatible calls through the
configured OpenCode base. The MiniMax and Qwen Go models listed in
`mofu/backend.py` use Anthropic-style message routing.

## Aliases

Aliases let a stable config name resolve to a concrete model id.

```yaml
registry:
  aliases:
    openai/gpt-latest: openai/gpt-5.5
    deepseek/latest: opencode/deepseek-v4-pro
    glm/latest: openrouter/z-ai/glm-5
```

Channels can use aliases, and agents can update aliases when the preferred
underlying model changes.

## Nested fusion

A panel, judge, or synthesizer member can be an external fusion endpoint if it is
reachable through LiteLLM or an OpenAI-compatible model id, for example an
OpenRouter fusion model.

Internal `mofu/...` recursion is not a current config primitive; see
`docs/fusion-graph.md` for the broader design direction.

## Trade-off

Concrete ids are explicit and easy to diagnose. Channels and aliases are better
for long-lived agent configs because the config can keep stable role names while
the underlying provider choice changes over time.
