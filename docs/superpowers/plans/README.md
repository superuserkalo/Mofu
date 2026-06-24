# Batteries-included fusion — implementation roadmap

Phases from `docs/superpowers/specs/2026-06-23-batteries-included-fusion-design.md`.
Each phase is independently shippable and test-first. Build in order.

| # | Phase | Plan | Status |
|---|---|---|---|
| 1 | Output-stage primitive (`synthesize`/`merged`/`pick`) | [output-stage-primitive](2026-06-23-output-stage-primitive.md) | **DONE** |
| 2 | Quorum / early-termination (`min_panel`) | [quorum-early-termination](2026-06-23-quorum-early-termination.md) | **DONE** |
| 3 | docs/config self-configuration pages | [config-docs](2026-06-23-config-docs.md) | **DONE** |
| 4 | Provider prompt-caching probe + opt-in | [provider-caching-probe](2026-06-23-provider-caching-probe.md) | **DONE** (backend opt-in only; no config flag yet) |
| — | Model-call options (`temperature`, thinking/reasoning, passthrough) | [config options](../../config/options.md) | **DONE** for current `fusion`; reused by future `fusion_graph` |
| — | Global request timeout (`request_timeout_seconds`) | — | **DONE** (shipped, commit d3938e8) |
| 5 | Eval harness | needs its own spec | not planned — see below |
| 6 | Future primitives (cascades, meta-judges, recursive, Sakana-search) | needs own specs | not planned — see below |

## Phase 4 probe outcome

Live probe on 2026-06-24:

- `opencode/deepseek-v4-flash` confirmed provider prompt-cache reads through the
  OpenCode OpenAI-compatible route.
- `opencode/qwen3.7-plus` confirmed Anthropic-style `cache_control` creation
  through the OpenCode messages route, but cache-read usage was inconclusive
  because repeated calls timed out.

Mofu keeps config-level prompt caching disabled for now. The backend
transformation remains available as `LiteLLMBackend(prompt_caching=True)` for
explicit experiments.

## Why phases 5–6 aren't planned yet

Writing-plans requires concrete, no-placeholder steps. Phases 5 and 6 aren't
*designed* enough to plan honestly:

- **Phase 5 (eval harness):** `docs/eval.md` fixes the *methodology and benchmark
  set*, but the harness itself has open design decisions — the `mofu eval` CLI
  shape, the task-runner/grader split, how to drive external agents (DeepSWE's
  `Pier` already runs `opencode`), and result storage. That deserves its own
  brainstorm → spec → plan. It's also orthogonal to the runtime (it consumes Mofu,
  doesn't change it), so it can proceed in parallel later.
- **Phase 6 (future primitives):** cascades (confidence→escalate), meta-judges,
  recursive/layered fusion, and Sakana-style adaptive search are named in
  `docs/fusion-graph.md` as direction, not designed. Each is a substantial feature
  needing its own brainstorm. Planning them now would be guessing.

When we reach them, run the brainstorming skill → writing-plans for each.

## Recommended build order

1–4 landed the user-facing batteries with defaults unchanged. The first smaller
Fusion Graph step also landed: per-model and per-stage call options for current
`fusion`, designed to be reused by `fusion_graph`. Next, revisit 5/6 with fresh
specs: eval harness, then full Fusion Graph v1.
