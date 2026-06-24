# Prompt Caching

Provider prompt caching reuses a repeated prompt prefix server-side, cutting cost
and latency on multi-turn loops. LiteLLM reports that OpenAI-compatible providers
may cache automatically, while Anthropic-routed calls need `cache_control` markers.

## OpenCode Proxy Finding

Status as of 2026-06-24: live-probed with the local `OPENCODE_API_KEY`.

- `opencode/deepseek-v4-flash` (OpenAI-routed): prompt-cache read confirmed.
  The repeated call reported `prompt_tokens_details.cached_tokens=3200`,
  `prompt_cache_hit_tokens=3200`, and `prompt_cache_miss_tokens=92`.
- `opencode/qwen3.7-plus` (Anthropic-routed, with `cache_control` enabled):
  cache-control pass-through and cache creation confirmed. The first call
  reported `cache_creation_input_tokens=3210` and
  `cache_creation_token_details.ephemeral_5m_input_tokens=3210`. A cache-read
  result was not confirmed: the second call timed out at 60s, and a later
  120s retry timed out before returning usage.

Run the probe with:

```bash
uv run python scripts/probe_caching.py opencode/deepseek-v4-flash
uv run python scripts/probe_caching.py --prompt-caching --timeout 120 opencode/qwen3.7-plus
```

On the second call, inspect usage for `cached_tokens`,
`prompt_tokens_details.cached_tokens`, `cache_creation_input_tokens`, or
`cache_read_input_tokens`.

## Enabling

Backend cache-control injection is implemented as an opt-in transformation:
`LiteLLMBackend(prompt_caching=True)`. It marks the last system message block with
`{"cache_control": {"type": "ephemeral"}}` only for Anthropic-routed OpenCode
models.

No config-level enablement has been wired yet. OpenAI-routed OpenCode caching is
confirmed automatically, while Anthropic-routed cache-control creation is
confirmed but cache-read behavior was inconclusive due Qwen timeouts.
