# Fusion over tools — design

**Status:** approved 2026-06-18
**Goal:** make Mofu's fusion virtual models (e.g. `mofu/chinese-coder-pro`) usable
as the model behind a native tool-calling coding agent (Claude Code, Codex, Pi),
so an agent can point at one OpenAI-compatible endpoint + one API key and drive a
real tool loop through fusion.

## Motivation

Agentic harnesses use **native** structured tool calling: the request carries a
`tools` array, and the model's reply carries `tool_calls` (with
`finish_reason="tool_calls"`). Today Mofu drops both halves on the fusion path —
panels are never given tools, and the response builder only emits text. So a
fusion model cannot drive an agent loop. This design closes that gap.

## Core principle

**A tool call is selected verbatim, never synthesized.** Tool arguments (file
paths, exact edit strings, shell commands) must stay byte-exact and valid; an LLM
synthesizer writing them as free text would corrupt them. Therefore fusion forks
by turn type and the existing answer pipeline is untouched.

## Turn-type detection

After the panel runs, inspect the **successful** members:

- **≥1 member returned `tool_calls`** → **action turn**.
- **none did** (all text) → **answer turn** → existing panel → judge →
  synthesize prose. Unchanged.

On an action turn, members that returned plain text are ignored for action
selection (a model "answering" while others act counts as no proposed action).

## Action selection: consensus → judge tiebreak

Among members that returned `tool_calls`:

1. **Canonicalize** each proposal: for every call,
   `(name, json.loads(arguments) → sort keys → re-dump)`. A member's proposal is
   its full ordered list of calls.
2. **Consensus** = the largest group of *identical* canonical proposals has size
   **> half** of the action-proposing members.
   - 1 member → trivially consensus (single-driver case → "Claude Code feel").
   - 2 agree → consensus. 2 differ → no majority → judge.
   - 3 with 2 alike → consensus.
3. Consensus hit → return that group's **original** `tool_calls` verbatim. No
   judge call.
4. No consensus → **judge** sees the distinct proposals anonymized as
   "Option A/B/…" (tool name + args rendered as text) and returns the winning
   label; return that member's **original** `tool_calls`.

## Response shape

- Action turn → OpenAI response with `message.content = null`,
  `message.tool_calls = [...]`, `finish_reason = "tool_calls"`.
- Streaming: `prepare_fusion` already runs panel+judge eagerly before the stream
  commits. On an action turn we do **not** stream — emit one chunk carrying
  `tool_calls` + `finish_reason="tool_calls"`, then `[DONE]`. Answer turns stream
  prose exactly as today. (Streaming tool-call *deltas* is out of scope; agents
  parse the full `tool_calls` either way.)

## Plumbing (built first, needed in all cases)

- `CompletionResult` gains `tool_calls: list[dict] | None`.
- `LiteLLMBackend.complete` extracts `choice.message.tool_calls`.
- Panels are **called with** the client's `tools` / `tool_choice`
  (forwarded `run_panel` → `backend.complete`).
- `build_chat_completion` learns to emit `tool_calls` + null content.
- Direct path also gains tool-call passthrough (it already forwards `tools`).

## Failure ladder (extends the existing one)

- All panels fail → `AllPanelFailedError` (unchanged).
- Action turn, judge needed but fails / returns an unusable pick → fall back to
  the **highest-priority successful member's** `tool_calls`,
  `final_status="degraded"`.
- Answer turn → existing ladder unchanged.

## Invariant + privacy changes (deliberate)

- **Reverses a documented invariant.** CLAUDE.md currently states "Fusion panels
  must not forward arbitrary client tools." This design forwards tools to panels
  for fusion-over-tools; CLAUDE.md and the spec are updated to the new contract.
- **Privacy preserved.** Traces may record tool **name**, the winning member, and
  consensus-vs-judge, but **never tool arguments** (paths/code). The trace store
  stays metadata-only.

## Out of scope → documented as future patterns in `docs/fusion-graph.md`

- **Fusion-on-demand:** one model drives the loop, consulting the panel only on
  hard turns (planning, nasty bugs). The "feels like Claude Code, fuses where it
  pays" architecture.
- **Sticky-driver:** bias toward keeping one model across consecutive action
  turns for cross-turn coherence.
- Streaming tool-call deltas.

Note: the base already degrades to a single coherent driver when the user
configures a 1-model panel — no separate mode required.

## Testing (TDD, `FakeBackend`)

Extend `FakeBackend` to emit tool calls per stage. New cases:

- single-model panel returns its call directly (no judge);
- 2-model exact consensus skips the judge;
- 2-model divergence invokes the judge and returns the picked member's calls;
- judge failure on a divergent action turn degrades to the top member's calls;
- mixed text/tool panel classified as an action turn;
- answer turn still synthesizes prose (regression);
- `tool_calls` round-trips through `/v1/chat/completions` (direct and fusion).
