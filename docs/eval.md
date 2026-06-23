# Mofu evaluation plan

How we measure whether a fusion recipe is actually worth it.

## The only question that matters

A fusion recipe is worth running **only if it beats its own best single panel
member** — at acceptable extra latency/cost. Beating a weak baseline is
meaningless; beating *the strongest model you put in the panel* is the real bar.
So every eval reports three numbers per task:

1. **best single panel member** (the model alone) — the bar to beat
2. **the fusion recipe** (panel → judge → synthesizer)
3. **a frontier reference** (e.g. Opus/Fable) — the ceiling

…plus **latency** and **approx cost** for each, because a 2% quality gain at 5×
latency is usually a bad trade for a coding agent.

## What the prior art measures (and the honest caveat)

| System | Architecture | Benchmarks | Result |
|---|---|---|---|
| **OpenRouter Fusion** | panel → judge (consensus/contradictions JSON) → synthesizer — *identical to Mofu* | internal "100 hard research tasks" (not public) | matched Claude Fable 5; **~75% of the gain came from the synthesizer**, ~25% from model diversity |
| **Sakana Fugu** | a *trained orchestrator LLM* that routes across a swappable pool of frontier models and auto-synthesizes (calls itself recursively); OpenAI-compatible API | not public; claims frontier-level | the proprietary "multi-agent system as a model" — Mofu's closest analog, but learned vs config-driven |
| **Mixture-of-Agents** (Together) | proposers → aggregator, layered/iterative (no separate judge) | **AlpacaEval 2.0**, **MT-Bench**, **FLASK** | 65.1% vs 57.5% GPT-4o on AlpacaEval 2.0 LC |
| **Sakana AB-MCTS** (TreeQuest) | adaptive tree search across models (refine vs explore; learns which model) | **ARC-AGI-2** | 27.5% vs 23% (o4-mini alone) |

**Caveat that reframes our expectations:** AlpacaEval 2.0 / MT-Bench are
**LLM-judged preference** benchmarks (helpfulness, style), not hard correctness.
Fusion's largest wins are on open-ended/breadth tasks. On single-correct-answer
coding/reasoning the gains are smaller — which is exactly the axis a coding agent
lives on. Don't expect a cheap panel to beat a frontier model on a hard bug.

## Benchmarks to run

The 2026 frontier set (what OpenAI/Anthropic/DeepMind actually report). The four
that *separate* frontier models — because they resist contamination and reward
real reasoning — are **GPQA Diamond, Humanity's Last Exam, SWE-bench Verified,
LiveCodeBench**.

### Tier 1 — coding & agentic tool use (Mofu's actual use case, prioritize)
- **SWE-bench Verified** — 500 real GitHub issues, patch validated by unit tests.
  The agentic-coding gold standard (Opus 4.7 ≈ 91% as of June 2026). Sample a
  subset (~50) per recipe; it's slow/expensive.
- **DeepSWE** (Datacurve) — 113 *contamination-free, long-horizon* tasks across 91
  repos and 5 languages (TS/Go/Python/JS/Rust), hand-written behavior verifiers.
  Harder and longer than SWE-bench Verified (~5.5× more code per task), and it
  caught Opus models exploiting SWE-bench Pro's embedded git history — so it's a
  cleaner signal. **Its `Pier` harness already runs `opencode` agents**, so it
  plugs into Mofu's stack directly. Strong primary coding eval.
- **LiveCodeBench** — contamination-free competitive coding, date-windowed.
- **Aider Polyglot** — multi-language diff-editing; exact-diff correctness, which
  directly stresses our **tool-turn / action-selection** path.
- **τ-bench (tau-bench)** — realistic tool-use / function-calling. The most direct
  test of fusion-over-tools (does selecting one model's tool call hurt vs a single
  agent?).
- **Terminal-Bench** — agentic terminal tasks.

### Tier 2 — reasoning & science (where a multi-model ensemble can exceed one model)
- **GPQA Diamond** — graduate-level science; the single most discriminating
  reasoning benchmark at the frontier.
- **Humanity's Last Exam (HLE)** — broad, very hard, saturation-resistant.
- **AIME 2026** — math-olympiad reasoning.
- **FrontierMath** — research-level math.
- **ARC-AGI-2** — novel visual reasoning (Sakana AB-MCTS's benchmark).

### Tier 3 — instruction/preference (legacy; only for parity with the MoA paper)
- **AlpacaEval 2.0 (LC win rate)**, **MT-Bench** — cheap signal that the
  panel→judge→synth wiring is sound, but saturated and *not* representative of
  hard coding/reasoning. De-emphasize.

### Long context (if a recipe targets it)
- **RULER** — controllable long-context stress test.

## Methodology

- **Pairwise, recipe vs best-single-member**, LLM-judged where there's no
  ground-truth (AlpacaEval-style); exact-match/test-pass where there is
  (SWE-bench, LiveCodeBench).
- Run each task through: best single member, the recipe, frontier reference.
- Log **quality, latency, approx cost** (the trace store already records the
  latter two per stage).
- Report **win-rate vs best single member** and **cost-per-win**. A recipe that
  wins 8% of the time at 3× cost is a different product decision than 8% at 1.2×.

## Ablations (what actually drives the gain)

OpenRouter found ~75% of the gain is the synthesizer. Verify and tune that for our
models by ablating, holding the task set fixed:

1. **Synthesizer strength** — cheap vs strong aggregator (expected: biggest lever).
2. **Panel size** — 2 vs 3 vs 5 members (diminishing returns; informs `min_panel`).
3. **Judge on/off** — structured judge vs merged judge-synthesizer (MoA-style).
4. **Panel diversity** — same model ×N vs N different models.
5. **Recipe** — chinese-coder (cheap) vs chinese-coder-pro (strong).

## Status

Not yet built. This is the spec for a `mofu eval` harness; the trace store gives us
latency/cost for free, so the missing piece is a task runner + an LLM-judge
grader + a results table. Tracking under the Fusion Graph "measurement surface".
