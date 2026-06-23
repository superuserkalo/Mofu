# Batteries-included fusion — design

**Status:** drafted 2026-06-23, awaiting review
**Depends on / supersedes parts of:** `docs/fusion-graph.md` (north star),
`2026-06-18-fusion-over-tools-design.md` (shipped)

## Context & positioning

The landscape now has two proprietary "multi-model behind one API" products:
**OpenRouter Fusion** (a fixed, configurable panel→judge→synthesizer pipeline —
*identical to Mofu's architecture*) and **Sakana Fugu** (a *trained* orchestrator
LLM that routes a swappable pool and self-synthesizes recursively). Both claim
frontier parity.

**Mofu's position:** the open-source, **config-driven, batteries-included**
counterpart. Not trained — transparent and hackable. The differentiator is that
*every* collaboration approach is an opt-in config primitive, documented in
`docs/` so a connected agent (pi/Codex/Claude Code) can reconfigure Mofu by
editing config — the way pi/hermes ship their own harness docs.

Key empirical anchors (see `docs/eval.md` for sources):
- OpenRouter: **~75% of fusion's gain comes from the synthesizer** (the aggregator
  is the quality ceiling), ~25% from model diversity.
- MoA: a merged strong aggregator (no separate judge) beat GPT-4o on AlpacaEval.
- Fusion's edge is largest on open-ended/breadth tasks; on hard single-correct
  coding/reasoning, a cheap ensemble does **not** beat a frontier model — model
  strength (esp. the aggregator) matters more than topology.

## Goals

1. Make the **output stage** a configurable primitive, not a fixed shape — without
   changing the current default.
2. Add **quorum / early-termination** (`min_panel`) as a latency lever, off by
   default.
3. Keep everything **off-by-default**: the simplest correct behavior ships;
   advanced primitives are opt-in and documented.
4. Establish the `docs/` convention so an agent can self-configure Mofu.

## Non-goals (named as future primitives, not built here)

Cascades (confidence→escalate), meta-judges, recursive/layered fusion (MoA
multi-layer, Fugu-style recursion), Sakana-style adaptive search (AB-MCTS), and a
trained orchestrator. These are documented in `docs/fusion-graph.md` and gated
behind later specs.

## Decision: default output stage

**Default stays `panel → structured judge (JSON) → synthesizer`** (OpenRouter
shape, today's behavior — no migration). Batteries-included *adds* alternatives:

| `output` mode | shape | when |
|---|---|---|
| `synthesize` (**default**) | panel → judge(JSON) → synth | quality + the cascade/measurement signal. **Default because OpenRouter ships this and the synth is ~75% of the gain — there is likely a reason.** |
| `merged` | panel → one aggregator (the `synthesizer` slot) that compares **and** authors (MoA-style, 1 call) | cheaper, simpler, no JSON signal needed |
| `pick` | panel → return the **highest-priority successful panel member verbatim**; **no judge call, no authoring** | fastest/cheapest. (On tool turns, consensus/action-selection still applies as today.) |

So the **judge becomes structurally optional**: required for `synthesize`, fused
into the author for `merged`, and **skipped entirely for `pick`** (returns the top
panel member — no judge, no synth).

### Config surface

Per fusion model:
```yaml
mofu/example:
  type: fusion
  output: synthesize        # synthesize (default) | merged | pick
  panel: [...]
  judge: ...                # ignored when output: merged
  synthesizer: ...          # ignored when output: pick
  min_panel: 1.0            # quorum: fraction of panel to wait for (default 1.0 = all)
  straggler_grace_seconds: 0
  request_timeout_seconds:  # global cap (DONE — shipped); null = off
```

## Providers & composition

**Goal: any provider can be a panel/judge/synth member** — frontier labs
(Anthropic/OpenAI/Gemini), Chinese labs (DeepSeek/GLM/Kimi/Qwen/MiniMax, incl.
OpenCode Go), *and* aggregators/gateways (**OpenRouter** incl. its `fusion`
endpoint, **Vercel AI Gateway**, etc.). Channels are already provider-agnostic and
LiteLLM passes through any `provider/model` id, so most of this works today; the
gateway work is mainly **verify + document**, with Vercel AI Gateway likely needing
a custom `api_base` (like the OpenCode seam). No model id is hardcoded.

**Composition / nested fusion.** A panel/judge/synth member can itself be a *fusion
endpoint*:
- **Today (external):** point a panel member at `openrouter/fusion`, or at a second
  Mofu instance's OpenAI-compatible base. So "fuse three fusion models" works now
  via external endpoints — a panel of three fusion APIs, synthesized by a fourth. :)
- **Future (internal):** a `mofu/...` ref that resolves to another local fusion plan
  and recurses in-process (Fugu calls itself recursively; `fusion-graph.md` calls
  this recursive fusion). This is a later primitive — keep the resolver able to
  grow into it, but don't build it here.

This composability is an invariant to preserve: nothing in the output-stage or
quorum work may assume a panel member is a "leaf" single model.

## Quorum / early-termination (`min_panel`)

Proceed once `ceil(min_panel * panel_size)` panel members **succeed**; cancel the
rest (saves tokens). Off by default (`1.0` = wait for all). Hard rules from the
debugging analysis (these are the test cases):

- **Count successes, not completions** (a failed member must not satisfy quorum).
- **`math.ceil`**, not `int` (so `0.66 * 3` = 2, not 1).
- **Preserve panel order** in the returned list — `find_consensus` and "top
  proposer" depend on panel order = priority; completion order would silently
  change tool-turn selection.
- **Floor:** never proceed with fewer than `min(2, panel_size)` successes — fusion
  needs ≥2 to compare; a slow straggler is waited on if dropping it would breach
  the floor.
- **Non-deterministic drop:** quorum drops *whoever is slowest this request*, not
  a fixed weak model — so the floor + success-counting are what protect quality.
- Integrate, don't replace, the existing per-call `timeout` / cooldown.
- `straggler_grace_seconds` (optional): after quorum is met, wait up to this long
  for the rest before cancelling (captures "almost done"; default 0 = cut now).

## Global request timeout — DONE

Shipped: `request_timeout_seconds` on a fusion model caps the whole pipeline,
returns a clean `504`, off by default. A ceiling only — never adds latency to a
normal request.

## Provider prompt caching — gated on a probe (research-first)

LiteLLM supports prompt caching: OpenAI/DeepSeek/xAI auto-cache; Anthropic/Gemini
need `cache_control` markers (LiteLLM can auto-inject via
`cache_control_injection_points`). The win is multi-turn agent loops: the stable
conversation prefix is cached per model.

**Open question:** Mofu's OpenCode models go through a proxy
(`opencode.ai/zen/go`) on a custom base — unknown whether it honors caching.
**Action:** probe first (inspect the `usage` object for `cached_tokens` /
`cache_creation_input_tokens`); only then add an opt-in cache-control injection.
Do not blindly inject markers. Off by default regardless.

## docs/ for agent self-configuration

A `docs/config/` page per primitive (output modes, channels, judges, quorum,
timeouts, caching), each: what it does, the exact YAML, the trade-off. Goal: a
connected agent asked "make Mofu faster" can read these and edit
`~/.mofu/config.yaml` correctly.

## Eval harness

Separate sub-project (see `docs/eval.md`): a `mofu eval` task runner + LLM-judge
grader over the 2026 frontier set (SWE-bench Verified, **DeepSWE**, LiveCodeBench,
Aider Polyglot, τ-bench; GPQA Diamond, HLE, AIME, ARC-AGI-2). Reports win-rate
**vs the recipe's own best single panel member** + cost-per-win. The trace store
already gives latency/cost. This is its own spec → plan.

## Invariants preserved

- **Privacy:** metadata-only traces; never prompts/outputs/keys/tool-args.
- **Failure ladder:** all-panel-fail → 502; degraded paths unchanged; quorum adds
  an *early-exit*, never a new failure mode.
- **Backend seam:** only `LiteLLMBackend` touches litellm.
- **Tool turns:** `pick`/action selection returns calls verbatim; never synthesize
  a tool call.

## Phased decomposition (too big for one plan)

1. **Output-stage primitive** — `output: synthesize|merged|pick`; make judge
   optional/mergeable. (Default unchanged; pure addition.)
2. **Quorum** — `min_panel` + grace + floor, with the hard rules above.
3. **docs/config/** — the self-configuration pages for the above.
4. **Caching probe** — verify OpenCode behavior, then opt-in injection.
5. **Eval harness** — separate spec.
6. **Future primitives** — cascades, meta-judges, recursive, Sakana-search
   (separate specs, later).

Each phase is independently shippable and test-first.
