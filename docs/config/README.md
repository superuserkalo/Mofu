# Mofu config reference

Mofu is config-driven: the live config lives in `~/.mofu/config.yaml` by default.
Set `MOFU_CONFIG` to point Mofu at a different YAML file.

These pages document the config primitives an agent can safely edit when asked to
change routing, model choice, speed, cost, or provider coverage.

## For a connected agent

Edit `~/.mofu/config.yaml`, then restart `mofu serve`. Mofu reads config at
startup, so a running server will not pick up file changes by itself.

Use:

```bash
mofu doctor
mofu models
```

`mofu doctor` validates the config, dependency import, provider key visibility,
trace store, and server port. `mofu models` shows each configured virtual model
and the concrete backends it resolves to.

## Primitives

- [Channels](channels.md) - provider-agnostic candidate lists.
- [Judges](judges.md) - named judge model references.
- [Output modes](output-modes.md) - the fusion `output` field: `synthesize`, `merged`, or `pick`.
- [Options](options.md) - per-model and per-stage temperature, thinking, and provider passthrough.
- [Quorum](quorum.md) - `min_panel` early termination for slow stragglers.
- [Timeouts](timeouts.md) - per-call and whole-request caps.
- [Providers and gateways](providers.md) - LiteLLM ids, OpenCode, OpenRouter,
  local models, and aliases.
- [Prompt caching](caching.md) - provider prompt-cache probe and opt-in markers.

## Recipes at a glance

- Faster first response: set a fusion model's `output` to `pick` or `merged`, use
  `min_panel`, and keep its `panel` short.
- Lower cost: route through cheaper channel candidates, reduce
  `max_panel_tokens` and `max_final_tokens`, or use `mofu/fusion-budget`.
- Higher quality: use `output: synthesize`, a strong `synthesizer`, and a
  stronger `judge`.
- Model-specific tuning: set Kimi's `temperature: 1.0` while keeping DeepSeek
  and judge calls at `temperature: 0.0`.
- Hard cap latency: set `request_timeout_seconds` on the fusion model.

## Top-level shape

```yaml
server: {}
privacy: {}
providers: {}
channels: {}
models: {}
judges: {}
fallbacks: {}
registry: {}
```

The concrete schema is defined by `mofu/config.py`.
