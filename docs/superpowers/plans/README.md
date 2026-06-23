# Batteries-included fusion — implementation roadmap

Phases from `docs/superpowers/specs/2026-06-23-batteries-included-fusion-design.md`.
Each phase is independently shippable and test-first. Build in order.

| # | Phase | Plan | Status |
|---|---|---|---|
| 1 | Output-stage primitive (`synthesize`/`merged`/`pick`) | [output-stage-primitive](2026-06-23-output-stage-primitive.md) | ready |
| 2 | Quorum / early-termination (`min_panel`) | [quorum-early-termination](2026-06-23-quorum-early-termination.md) | ready |
| 3 | docs/config self-configuration pages | [config-docs](2026-06-23-config-docs.md) | ready |
| 4 | Provider prompt-caching probe + opt-in | [provider-caching-probe](2026-06-23-provider-caching-probe.md) | ready (Task 2 gated on the probe) |
| — | Global request timeout (`request_timeout_seconds`) | — | **DONE** (shipped, commit d3938e8) |
| 5 | Eval harness | needs its own spec | not planned — see below |
| 6 | Future primitives (cascades, meta-judges, recursive, Sakana-search) | needs own specs | not planned — see below |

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

1–2–3 land the user-facing batteries (output modes, quorum, docs) with the default
unchanged. 4 is research-gated and independent. Then revisit 5/6 with fresh specs.
