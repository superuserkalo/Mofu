"""The default Mofu config, written by ``mofu init``.

This is a *living* registry seed, not a set of stale hardcoded models. Channel
candidates use Mofu aliases (``anthropic/claude-opus-latest`` …) that the
registry resolves to concrete LiteLLM model ids. Everything here is meant to be
edited — drop in any model string LiteLLM understands (native provider,
``openrouter/...``, or local ``ollama/...``) to build your own fusion combo.

The cheapest path to a working fusion is ``mofu/fusion-budget``: small/cheap
panel, cheap judge, cheap synthesizer. Start there, then scale up.
"""

from __future__ import annotations

DEFAULT_CONFIG_YAML = """\
# Mofu config — a local fusion router for coding agents.
# Edit freely. Channel candidates can be ANY model string LiteLLM understands:
#   native:     anthropic/claude-sonnet-4-6, openai/gpt-5.5, gemini/gemini-3.5-flash
#   openrouter: openrouter/deepseek/deepseek-v4-flash, openrouter/z-ai/glm-5
#   local:      ollama/qwen3-coder, ollama/deepseek-coder
# Mofu aliases (e.g. openai/gpt-latest) resolve to concrete ids via the registry;
# override them under `registry.aliases` below or just use concrete ids directly.

server:
  host: 127.0.0.1
  port: 8787
  api_key: mofu-local

privacy:
  log_prompts: false      # never store prompts in traces by default
  log_outputs: false      # never store model outputs in traces by default
  local_first: true

providers:
  litellm:
    enabled: true

# --- Channels: curated, ordered candidate lists per role -------------------
# Mofu picks the first candidate whose provider key is set (and not in cooldown).
# So you only need ONE of these keys per channel for it to resolve.
channels:
  frontier_coder:
    strategy: latest_best_available
    candidates:
      - anthropic/claude-opus-latest
      - anthropic/claude-sonnet-latest
      - openai/gpt-latest
      - openai/codex-latest
      - google/gemini-pro-latest

  frontier_fast:
    strategy: latest_fast_available
    candidates:
      - openai/gpt-mini-latest
      - anthropic/claude-haiku-latest
      - google/gemini-flash-latest

  chinese_coder:
    strategy: best_recent_coding_eval
    candidates:
      - deepseek/latest
      - qwen/latest
      - kimi/latest
      - minimax/latest
      - glm/latest

  local_private:
    strategy: local_preferred
    candidates:
      - ollama/qwen-coder
      - ollama/deepseek-coder
      - lmstudio/local-default

# --- Virtual models: what your agents actually request ---------------------
models:
  # Single backend model, latency optimized.
  mofu/fast:
    type: direct
    model: channel:frontier_fast

  # The flagship fusion model. Multiple panel models -> judge -> synthesizer.
  mofu/fusion-coder:
    type: fusion
    preset: quality
    panel:
      - channel:frontier_coder
      - channel:chinese_coder
      - channel:frontier_fast
    judge: judge:best
    synthesizer: channel:frontier_coder
    max_panel_tokens: 4096
    max_final_tokens: 8192
    timeout_seconds: 120

  # Heavier panel for architecture / multi-file reasoning.
  mofu/fusion-architect:
    type: fusion
    preset: quality
    panel:
      - channel:frontier_coder
      - channel:chinese_coder
      - google/gemini-pro-latest
      - anthropic/claude-opus-latest
    judge: judge:best
    synthesizer: channel:frontier_coder
    max_panel_tokens: 8192
    max_final_tokens: 12000
    timeout_seconds: 180

  # CHEAPEST working fusion — start here for your first live test.
  mofu/fusion-budget:
    type: fusion
    preset: budget
    panel:
      - channel:chinese_coder
      - channel:frontier_fast
    judge: judge:balanced
    synthesizer: channel:chinese_coder
    max_panel_tokens: 2048
    max_final_tokens: 4096
    timeout_seconds: 90

  # Local-only, never leaves your machine.
  mofu/local-private:
    type: direct
    model: channel:local_private

# --- Judges: strong/balanced/cheap tiers -----------------------------------
judges:
  judge:best:
    model: channel:frontier_coder
    use_for:
      - hard coding
      - architecture
      - security
      - debugging
      - multi-file reasoning

  judge:balanced:
    model: channel:frontier_fast
    use_for:
      - normal coding
      - budget fusion
      - quick comparisons

  judge:cheap:
    model: channel:frontier_fast
    use_for:
      - routing
      - classification
      - JSON repair
      - simple ranking

# --- Fallbacks --------------------------------------------------------------
fallbacks:
  allow: true
  on:
    - rate_limit
    - timeout
    - provider_error
  max_attempts_per_model: 1

# --- Registry alias overrides (optional) ------------------------------------
# Point Mofu aliases at whatever concrete model you want. Uncomment & edit:
# registry:
#   aliases:
#     openai/gpt-latest: openai/gpt-5.5
#     anthropic/claude-opus-latest: anthropic/claude-opus-4-8
#     deepseek/latest: deepseek/deepseek-v4-flash
"""
