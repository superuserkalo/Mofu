# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What Mofu is

A local, provider-agnostic **fusion router** for AI coding agents. It exposes one
OpenAI-compatible endpoint; behind a single virtual model name (e.g.
`mofu/fusion-coder`) it runs **Fusion**: several models answer in parallel, a
judge compares them, and a synthesizer writes the final answer. Mofu is *not* an
agent - it's the model/router/account layer underneath agents.

`docs/fusion-graph.md` is the product spec and source of intent (the planned
Fusion Graph: user-defined model-collaboration graphs); consult it before making
product-shaping decisions.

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
Mofu auto-loads `.env` from the current project tree and `~/.mofu/.env`; shell
environment variables win over `.env` values.
OpenCode Go models use Mofu's `opencode/...` prefix and require
`OPENCODE_API_KEY`; Mofu routes OpenAI-compatible Go models through
`/chat/completions` and MiniMax/Qwen Go models through `/messages`.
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
  `server.py`, `traces.py`, `exporters.py`, `env.py`, `cli.py`). Do not
  reintroduce small subpackages without a concrete maintainability need.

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

`prepare_fusion` (panel + judge/action-selection) is deliberately split from
synthesis so the streaming path runs `prepare_fusion` eagerly **before**
committing the SSE response - keep that ordering, or an all-panel failure during
streaming becomes a broken `200` body instead of a clean `502`. Panel members are
anonymized as "Model A/B/..." before the judge sees them, to reduce brand bias.

## Architecture: fusion over tools (action turns)

When a request carries `tools` (a coding agent driving a loop), fusion forks by
turn type inside `prepare_fusion`:

- **answer turn** (no panel member proposed a tool call) -> panel -> judge ->
  synthesize prose, exactly as before.
- **action turn** (>=1 successful member returned `tool_calls`) -> *select* one
  proposal **verbatim** via `select_action`; **no prose synthesis** (an LLM
  rewriting tool args would corrupt them). The judge never runs the answer path.

`select_action`'s contract: `find_consensus` returns the highest-priority
proposer whose canonical action (`canonical_key`: tool name + arg *values*,
JSON-key-order-insensitive) a strict **majority** share -> short-circuit, no judge
call. A single-model panel trivially has consensus (the "single coherent driver"
case). On divergence, the **action judge** picks among anonymized "Option A/B/..."
proposals; if it fails or no judge is configured, fall back to the top proposer
(`final_status="degraded"` only when a configured judge failed). Returned
`tool_calls` are always the member's **original** calls, never canonicalized.

The action response sets `content=null` + `finish_reason="tool_calls"`; streaming
emits one buffered tool-call chunk via `stream_tool_calls` (per-token tool-call
deltas are out of scope). Future patterns (fusion-on-demand, sticky-driver) live
in `docs/fusion-graph.md`.

## Invariants to keep

- **Privacy**: `traces.py` stores metadata only (model names, status, latency,
  usage, approx cost) - never prompts, outputs, keys, or **tool-call arguments**
  (paths/code). If action-turn details are ever added to traces, limit them to the
  tool *name* + selection method - never the args. The `privacy` config and trace
  store must stay metadata-only by default.
- **Tooling**: client `tools` are forwarded to *direct* models and, as of
  fusion-over-tools, to *fusion panels* too (so panels can propose tool calls on
  an action turn). What fusion must never do is *synthesize* a tool call as prose
  - action turns return a selected proposal verbatim. The `/v1/fusion` endpoint
  stays answer-only (no tools forwarded).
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
