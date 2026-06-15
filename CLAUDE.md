# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What Mofu is

A local, provider-agnostic **fusion router** for AI coding agents. It exposes one
OpenAI-compatible endpoint; behind a single virtual model name (e.g.
`mofu/fusion-coder`) it runs **Fusion**: several models answer in parallel, a
judge compares them, and a synthesizer writes the final answer. Mofu is *not* an
agent - it's the model/router/account layer underneath agents.

`handoff_spec.md` is the product spec and source of intent; consult it before
making product-shaping decisions.

## Commands

Uses `uv` (Python is pinned to 3.12 via `.python-version`; bare `python` is not on
PATH - always go through `uv run`).

```bash
uv sync --extra dev                 # install deps (incl. pytest)
uv run pytest -q                    # full test suite (no API keys needed; mocked backend)
uv run pytest tests/test_fusion.py::test_one_panel_failure_still_completes  # single test
uv run python -m compileall -q mofu # fast syntax/compile check

uv run mofu init                    # write ~/.mofu/config.yaml
uv run mofu serve                   # start http://127.0.0.1:8787
uv run mofu doctor                  # check config, keys, trace store, port
uv run mofu models                  # show virtual models + their resolved backends
uv run mofu export generic-openai   # print client setup values
```

Provider keys are read from the environment by LiteLLM (`ANTHROPIC_API_KEY`,
`OPENAI_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, ...).
`MOFU_CONFIG` overrides the config path (useful for throwaway/test configs).

## Architecture: the request path

A request to `/v1/chat/completions` flows:

```text
server.py  ->  routing.py  ->  backend.py (LLMBackend)  ->  LiteLLM
  (HTTP)       (name -> plan)       (the only provider seam)
```

- **`Resolver.resolve(name)`** turns a virtual model name into a `DirectPlan` or
  `FusionPlan` of *concrete* backend ids. Direct plans go through
  `_execute_direct` (with candidate fallback); fusion plans go through `fusion.py`.
- **All model calls go through the `LLMBackend` abstraction** (`backend.py`);
  nothing else imports `litellm` except `LiteLLMBackend` and the env-validation
  used by `doctor`/availability. Preserve this seam - it's what allows future
  native adapters.
- A single `Resolver` + `HealthTracker` + backend are created once in
  `create_app` and shared across requests (so cooldowns and key-presence caches
  persist).
- The MVP layout is intentionally flat: one cohesive module per concern
  (`config.py`, `registry.py`, `routing.py`, `backend.py`, `fusion.py`,
  `server.py`, `traces.py`, `exporters.py`, `cli.py`). Do not reintroduce small
  subpackages without a concrete maintainability need.

## Architecture: the registry (names are not dumb strings)

`registry.py` is the part most likely to trip up edits. Three kinds of reference,
all resolved at request time:

1. **Mofu alias** (`openai/gpt-latest`) -> concrete id via `registry.py`
   `ALIASES`, overridable by users under config `registry.aliases`. Unknown ids
   pass through unchanged, so any LiteLLM-supported string works and Mofu can
   proxy `provider/model` names that aren't in the config.
2. **`channel:NAME`** -> an ordered candidate list (`config.channels`). The
   resolver picks the first candidate whose provider key is present
   (`backend.keys_present` -> `litellm.validate_environment`) and not in cooldown.
   This is why partial-key setups still resolve and why channels are
   provider-agnostic. A `channel:` entry in a panel contributes exactly **one**
   model (its best available).
3. **`judge:NAME`** -> looks up `config.judges[NAME].model` - note the dict key
   **includes the `judge:` prefix** (`resolve_ref` matches the full ref first).

Do **not** reintroduce stale hardcoded model defaults; the `ALIASES` seed is the
single place to refresh "latest" model ids (currently June 2026 ids).

## Architecture: fusion + its failure ladder

`fusion.py` is the core. The degradation contract (don't weaken it):

- one panel model fails -> continue with the rest;
- **all** panel models fail -> `AllPanelFailedError`;
- judge call fails or returns non-JSON -> synthesize from raw panel text;
- synthesizer fails -> return the best panel answer, `final_status="degraded"`.

`prepare_fusion` (panel + judge) is deliberately split from synthesis so the
streaming path runs `prepare_fusion` eagerly **before** committing the SSE
response - keep that ordering, or an all-panel failure during streaming becomes a
broken `200` body instead of a clean `502`. Panel members are anonymized as
"Model A/B/..." before the judge sees them, to reduce brand bias.

## Invariants to keep

- **Privacy**: `traces.py` stores metadata only (model names, status, latency,
  usage, approx cost) - never prompts, outputs, or keys. The `privacy` config and
  trace store must stay metadata-only by default.
- **Tooling**: per spec, client tools are passed through only for *direct* models;
  Fusion panels must not forward arbitrary client tools.
- Config is the source of truth (`config.py` pydantic models;
  `DirectModelConfig` vs `FusionModelConfig` discriminated by `type`). The default
  YAML lives in `config.py` and is mirrored in `examples/config.yaml`.

## Tests

`tests/conftest.py` provides a `FakeBackend` (no network) that infers the stage
(panel/judge/synth/direct) from the system prompt text, plus a `TEST_CONFIG_DICT`
whose `test/*` model ids are always "available". Use these rather than real
providers; the suite must pass with zero API keys set. When changing fusion
behavior, exercise the failure ladder (panel fail, bad judge JSON, synth fail) -
those paths have dedicated tests.
