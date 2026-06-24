# Fusion Graph

Mofu is a router, not a coding agent.

It sits underneath coding agents and OpenAI-compatible clients. Its job is to
compose model calls, route requests, compare answers, synthesize outputs, and
return one response through a stable API. It should not become the editor, shell,
test runner, planner, or autonomous coding loop. Those belong to the host agent.

Fusion Graph is the next version of that idea: a programmable model
collaboration graph for experimenting with how intelligence gets composed.

## Product Position

Mofu should be:

- A local, OpenAI-compatible model router.
- A fusion and orchestration layer for model collaboration.
- A recipe system for users to define their own model graphs.
- A measurement surface for comparing recipes.
- A thin layer that agents can plug into without changing how they work.

Mofu should not be:

- A coding agent.
- A benchmark authority.
- A hardcoded opinion about which models users are allowed to run.
- A business-plan-style quota manager.

The user owns their keys, models, spend, latency, and experiments. Mofu should
make powerful patterns easy, then get out of the way.

## Core Principle

Presets are examples, not limits.

Mofu can ship useful starter recipes like `chinese-coder` and
`chinese-coder-pro`, but users should be free to put as many models, judges,
synthesizers, groups, and stages into a graph as they want.

There should be no artificial panel cap.

## Axes Of Composition

### Horizontal

Run many models or prompt variants in parallel.

Examples:

- GLM 5.2, Kimi K2.7 Code, DeepSeek V4 Pro, Qwen Max, MiMo Pro.
- One strong model called five times with different roles.
- A cheap panel first, then a pro panel only if needed.

Horizontal scaling explores breadth.

### Vertical

Run multiple passes over the same work.

Examples:

- Answer -> critique -> revise.
- Draft -> security review -> repair -> final.
- Candidate -> judge analysis -> synthesis -> final review.

Vertical scaling explores depth.

### Parallel

Run multiple groups with different strategies.

Examples:

- A pro group optimized for quality.
- An efficient group optimized for cost and speed.
- A security group optimized for adversarial review.
- A minimalist group optimized for small, practical answers.

Parallel scaling explores strategy diversity.

### Meta

Evaluate outputs from other groups.

Examples:

- Group outputs -> meta judges -> final synthesizer.
- Multiple final candidates -> tradeoff judge -> final answer.
- Disagreement map -> escalation path.

Meta scaling turns multiple collaboration patterns into one decision.

## Graph Primitives

### Panels

A panel is a list of model calls that run independently.

Panels can contain different models or the same model with different roles,
prompts, temperatures, or options.

```yaml
panel:
  - model: opencode/glm-5.2
  - model: opencode/kimi-k2.7-code
  - model: opencode/deepseek-v4-pro
```

### Roles

Roles shape model behavior without requiring different providers.

Examples:

- architect
- implementer
- debugger
- security reviewer
- performance reviewer
- edge-case finder
- test strategist
- minimalist
- adversary

```yaml
panel:
  - model: opencode/deepseek-v4-pro
    role: implementer
  - model: opencode/deepseek-v4-pro
    role: security_reviewer
  - model: opencode/deepseek-v4-pro
    role: edge_case_finder
```

### Judges

Judges compare candidate outputs. A graph can have zero, one, or many judges.

Judges can be general or specialized:

- correctness judge
- security judge
- performance judge
- simplicity judge
- API compatibility judge
- cost/latency judge

```yaml
judges:
  - model: opencode/deepseek-v4-pro
    role: correctness
  - model: opencode/glm-5.2
    role: tradeoff_judge
```

### Synthesizers

Synthesizers write final or intermediate answers.

A graph can have one synthesizer, multiple synthesizers, or synthesizers inside
groups. A synthesizer can also be followed by another judge or repair pass.

```yaml
synthesizers:
  - model: opencode/glm-5.2
```

### Groups

A group is a self-contained mini-fusion flow.

```yaml
groups:
  pro:
    panel: [...]
    judges: [...]
    synthesizers: [...]

  efficient:
    panel: [...]
    judges: [...]
    synthesizers: [...]
```

Group outputs can be fed into meta judges, another panel, or final synthesis.

### Contracts

Stages should be able to ask for structured output. This makes graph composition
more reliable and inspectable.

```yaml
contract:
  answer: string
  assumptions: list
  risks: list
  confidence: number
  suggested_checks: list
```

Contracts are especially useful for judges, disagreement maps, and evals.

### Options

Different models need different options. Temperature is the first obvious one.
Reasoning or thinking effort is another: when a provider exposes controllable
thinking levels, users should be able to set them per model, per role, and per
stage.

Mofu should not invent one universal enum and pretend every provider supports it
the same way. It can offer friendly aliases like `low`, `medium`, `high`,
`xhigh`, `max`, or `ultra`, but the config must preserve provider-specific
passthrough options for models that expose their own controls.

**Implemented compatibility slice:** current `type: fusion` already supports the
same model-call primitive that `fusion_graph` should reuse. Any model reference
can still be a string, or it can be an object with `model` and `options`.

```yaml
panel:
  - model: opencode/kimi-k2.7-code
    options:
      temperature: 1.0
  - model: opencode/deepseek-v4-pro
    options:
      temperature: 0.0
      thinking: high
  - opencode/glm-5.2
```

Current `fusion` also supports model defaults and stage defaults:

```yaml
options:
  opencode/kimi-k2.7-code:
    temperature: 1.0
stages:
  panel:
    top_p: 0.95
  judge:
    temperature: 0.0
    thinking: max
  synth:
    temperature: 0.2
    thinking: high
```

Options should be overridable per stage and per model.

Examples of option categories Mofu should support:

- sampling: `temperature`, `top_p`, `stop`
- reasoning effort: `thinking`, `reasoning_effort`, provider-specific effort
  fields
- output shape: `response_format`, structured contracts, JSON mode
- performance: timeout, max tokens, retries
- privacy/cost controls: local-only, max estimated spend, provider allowlists

## Collaboration Patterns

### Simple Fusion

```text
panel -> judge -> synthesizer
```

This is the current Mofu shape.

### Multi-Judge Fusion

```text
panel -> correctness judge
      -> security judge
      -> simplicity judge
      -> synthesizer
```

Useful when no single judge should dominate all tradeoffs.

### Debate

```text
model A answers
model B critiques A
model C critiques B
model A revises
judge compares
synthesizer finalizes
```

Useful for subtle reasoning, design tradeoffs, and complex debugging.

### Red Team / Blue Team

```text
builders -> candidate
breakers -> critique
repairers -> fixed candidate
judges -> final decision
synthesizer -> final answer
```

Useful for security, edge cases, and reliability.

### Cascades

```text
cheap panel -> confidence high -> synthesize
cheap panel -> confidence low -> pro panel -> synthesize
```

Useful for cost control without hard-coded business logic. The user chooses the
cascade policy.

### Recursive Fusion

```text
panel -> synth A
panel -> synth B
synth A + synth B -> second-level panel
second-level panel -> final synth
```

Useful for deep tasks where first-pass synthesis may still be incomplete.

### Fusion Lattice

```text
group A -> group output A
group B -> group output B
group C -> group output C

outputs A/B/C -> meta judges -> final synthesizer
```

This is the high-end version of Fusion Graph.

## Fusion over tools (implemented baseline)

When a coding agent drives Mofu and sends a `tools` array, fusion forks by turn:

```text
answer turn (no proposed call) -> panel -> judge -> synthesize prose
action turn (>=1 proposed call) -> panel -> select one tool call verbatim
```

A tool call is **selected**, never synthesized, so arguments stay byte-exact.
Selection is consensus-first (a strict majority proposing the identical
canonical call short-circuits with no judge), judge-tiebreak on divergence, and
falls back to the highest-priority proposer if the judge is absent or fails. A
**1-model panel** trivially has consensus, which is how a user gets a single
coherent driver ("Claude Code feel") purely by config.

### Future tool patterns (not yet built)

- **Fusion-on-demand.** One model drives the loop like a normal agent (fast,
  coherent), and the full panel is consulted only on *hard* turns - planning, a
  nasty bug, "which approach". Gets fusion's intelligence where it pays without
  paying N-times latency on every `read_file`.
- **Sticky-driver.** Bias action selection toward keeping the *same* model across
  consecutive turns unless the judge strongly prefers switching, preserving one
  coherent plan across a session instead of three models taking turns at one
  keyboard.
- **Streaming tool-call deltas.** Currently an action turn streams one buffered
  tool-call chunk; true per-token tool-call streaming is a later refinement.

## Router Boundary

Fusion Graph must preserve the router boundary.

Mofu can:

- Ask models to produce suggested tests.
- Accept external signals from the host agent.
- Include those signals in later model calls.
- Report metadata about model success, latency, cost, warnings, and confidence.

Mofu should not:

- Edit files by itself.
- Run shell commands as an autonomous coding agent.
- Decide when a coding task is done outside the request/response contract.

If a host agent runs tests, Mofu can consume the test results as context in a
follow-up request or graph stage. That keeps Mofu composable with any coding
agent instead of competing with it.

## OpenRouter Fusion Baseline

OpenRouter's Fusion docs are a useful reference shape for Mofu's simple fusion
mode:

```text
outer model -> fusion tool
fusion tool -> panel in parallel -> judge analysis
outer model -> final answer
```

Their documented pipeline has these important properties:

- A panel of models answers the prompt in parallel.
- A judge compares panel responses and returns structured analysis.
- The judge compares; it does not simply merge.
- The final answer is written from the judge analysis and panel responses.
- Panel and judge tools can be configured independently.
- Inner fusion calls are bounded so fusion cannot recursively call fusion.

That maps cleanly to Mofu's current compatibility shape:

```text
panel -> judge -> synthesizer
```

The difference is that Mofu returns one OpenAI-compatible response directly,
because Mofu is the router layer under an agent. The host coding agent remains
the outer loop.

Sources:

- https://openrouter.ai/docs/guides/routing/routers/fusion-router
- https://openrouter.ai/docs/guides/features/server-tools/fusion
- https://openrouter.ai/docs/guides/features/plugins/fusion

## Latency Model

Mofu should keep its own overhead small and predictable. The user owns the
latency created by choosing more models, more stages, larger contexts, web tools,
or deeper graphs. Mofu owns the overhead of planning, dispatching, tracing, and
serialization.

For the standard OpenRouter-style route:

```text
3 panel models + 1 judge + 1 synthesizer
```

Expected wall-clock latency is:

```text
max(panel model latency) + judge latency + synthesizer latency + small Mofu overhead
```

It should not be:

```text
panel A + panel B + panel C + judge + synthesizer
```

because the panel stage must run in parallel.

Low-latency rules:

- Run independent panel calls concurrently.
- Do not add retries by default; retries and fallbacks are user-configured graph
  behavior.
- Keep route resolution, key checks, health checks, and config lookup in memory
  on the hot path.
- Put slow observability work behind best-effort writes or background tasks.
- Stream only the synthesis stage for OpenAI-compatible streaming unless a future
  debug/events endpoint exposes panel progress separately.
- Keep the default recipe simple: panel, optional judge, one synthesizer.
- Let advanced users build wider or taller graphs, but make the latency tradeoff
  visible in traces.

## Caching Strategy

Caching has to be explicit because Mofu handles coding-agent traffic, where fresh
context matters and prompts may contain private code. The default should be no
prompt/output response cache.

Mofu should support four cache layers:

### Resolver Cache

Cache cheap internal facts that do not contain user prompts:

- loaded config
- alias resolution
- key-presence checks
- per-model health and cooldowns
- model capability metadata

This should be on by default because it reduces router overhead without storing
user content.

### Provider Prompt Cache

Some providers support prompt or KV caching for repeated long prefixes. Mofu
should pass provider-specific prompt caching controls through rather than trying
to normalize them too aggressively.

Examples:

- OpenAI-style implicit prompt caching where supported.
- Anthropic-style `cache_control` breakpoints.
- Provider or router sticky-session fields such as `session_id`, when available.

This is the best cache for repeated long system prompts or repository context,
because the provider can reuse prefix computation without Mofu storing full
responses.

Source:

- https://openrouter.ai/docs/guides/best-practices/prompt-caching

### Response Cache

Response caching means exact request in, exact response out. LiteLLM supports
response caching backends such as in-memory, Redis, disk, S3, GCS, Azure Blob,
and semantic caches. It can be enabled through LiteLLM cache settings, but Mofu
should keep it off by default.

Good uses:

- eval replays
- deterministic test prompts
- demos
- repeated identical requests

Risky uses:

- normal coding-agent requests
- prompts with changing file context
- any request where a stale answer would be worse than a slower fresh answer

If enabled, the cache key must include at least model, messages, tools, sampling
options, reasoning options, max tokens, graph recipe version, and provider
passthrough options.

### Stage Output Cache

For evals, Mofu can optionally cache intermediate graph stage outputs:

- panel result
- judge analysis
- synthesizer result

This is useful for replaying the same graph while swapping one stage, such as
testing a new judge against stored panel outputs. It should be disabled for
normal serving unless the user explicitly opts in.

## Example Recipes

### Chinese Coder Pro

High-quality Chinese-model fusion for hard coding tasks.

```yaml
mofu/chinese-coder-pro:
  type: fusion_graph
  groups:
    pro:
      panel:
        - model: opencode/glm-5.2
        - model: opencode/kimi-k2.7-code
        - model: opencode/deepseek-v4-pro
        - model: opencode/qwen3.7-max
      judges:
        - model: opencode/glm-5.2
        - model: opencode/deepseek-v4-pro
      synthesizers:
        - model: opencode/glm-5.2
```

### Chinese Coder

Efficient, high-throughput Chinese-model fusion.

```yaml
mofu/chinese-coder:
  type: fusion_graph
  groups:
    efficient:
      panel:
        - model: opencode/deepseek-v4-flash
        - model: opencode/qwen3.7-plus
        - model: opencode/mimo-v2.5
      judges:
        - model: opencode/deepseek-v4-flash
      synthesizers:
        - model: opencode/qwen3.7-plus
```

### Paranoid Security

```yaml
mofu/paranoid-security:
  type: fusion_graph
  groups:
    builders:
      panel:
        - model: opencode/deepseek-v4-pro
          role: implementer
        - model: opencode/kimi-k2.7-code
          role: implementer

    breakers:
      panel:
        - model: opencode/glm-5.2
          role: security_reviewer
        - model: opencode/qwen3.7-max
          role: adversary

  meta_judges:
    - model: opencode/deepseek-v4-pro
      role: correctness
    - model: opencode/glm-5.2
      role: security

  final_synthesizers:
    - model: opencode/glm-5.2
```

## Measurement

Mofu should support evals without becoming the agent.

Eval harness goals:

- Run the same prompt set through multiple recipes.
- Capture latency, model success, warnings, token usage, and approximate cost.
- Compare recipe outputs with model judges or external human ratings.
- Accept host-agent signals, such as test results, when available.

Metrics:

- final answer quality
- panel success rate
- judge disagreement
- latency
- approximate cost
- degradation rate
- user preference
- external pass/fail signals supplied by the host agent

## Implementation Direction

1. Remove artificial panel caps.
2. Add per-model and per-stage options, starting with temperature and
   reasoning/thinking effort. **DONE for current `fusion`; reuse this
   model-call primitive in `fusion_graph`.**
3. Add resolver/model metadata caching that never stores prompts or outputs.
4. Add provider prompt-cache passthrough controls.
5. Add opt-in response and stage-output caching for eval/replay.
6. Allow multiple judges.
7. Allow multiple synthesizers.
8. Introduce `fusion_graph` config alongside existing `fusion`.
9. Add groups.
10. Add meta judges and final synthesizers.
11. Add structured contracts for judge and synthesis outputs.
12. Add recipe/eval tooling.

The existing `fusion` model type can stay as a simple compatibility layer:

```text
fusion = one group with one panel, optional judge, one synthesizer
```

Fusion Graph becomes the expressive version.

## Open Questions

- Should graph execution be YAML-only, or should advanced users be able to define
  graph recipes in Python?
- How should graph stages reference prior outputs?
- Should retries/fallbacks be per model, per stage, or per group?
- How should Mofu expose disagreement maps in OpenAI-compatible responses?
- Should graph metadata be returned by default or only when requested?
- How do we keep traces private while still making graph runs debuggable?

## North Star

Mofu is a programmable router for composing intelligence.

Users bring the agent. Users bring the models. Users bring the keys. Mofu gives
them a local, inspectable way to wire those models together into collaboration
patterns that are wider, deeper, more parallel, and more measurable than a single
model call.
