# Config Docs for Agent Self-Configuration Plan (Phase 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `docs/config/` set that fully documents Mofu's config primitives so a
connected agent (pi/Codex/Claude Code) can reconfigure `~/.mofu/config.yaml` on
request ("make Mofu faster", "add an OpenRouter model").

**Architecture:** Documentation only — one focused page per primitive, plus an
index that frames how an agent edits the live config. `output-modes.md` (Phase 1)
and `quorum.md` (Phase 2) already exist; this fills the rest and ties them together.

**Tech Stack:** Markdown. No code; no tests beyond link/compile sanity.

## Global Constraints

- Each page: what it does, the exact YAML, the trade-off. Copy-paste-ready.
- Reference real config fields only (verify against `mofu/config.py`).
- Commit per task.

---

### Task 1: `docs/config/` index + self-configuration framing

**Files:**
- Create: `docs/config/README.md`

- [ ] **Step 1: Write the index**

Create `docs/config/README.md`:
```markdown
# Mofu config reference

Mofu is config-driven: everything lives in `~/.mofu/config.yaml` (override with
`MOFU_CONFIG`). These pages document each primitive so a connected agent can edit
the config on request.

## For a connected agent

To change Mofu's behaviour, edit `~/.mofu/config.yaml` and restart `mofu serve`
(config is read once at startup). Validate with `mofu doctor` and `mofu models`.

## Primitives
- [Channels](channels.md) — provider-agnostic candidate lists.
- [Judges](judges.md) — named judge models.
- [Output modes](output-modes.md) — `synthesize | merged | pick`.
- [Quorum](quorum.md) — `min_panel` early termination.
- [Timeouts](timeouts.md) — per-call and global caps.
- [Providers & gateways](providers.md) — native labs, OpenCode, OpenRouter,
  Vercel AI Gateway, and nested fusion.

## Recipes at a glance
- Fast/cheap: `output: pick` or `merged`, `min_panel: 0.66`, flash-tier models.
- Max quality: `output: synthesize`, strong synthesizer (the ~75% lever), full panel.
```

- [ ] **Step 2: Commit**

```bash
git add docs/config/README.md
git commit -m "docs(config): add config reference index"
```

---

### Task 2: channels + judges pages

**Files:**
- Create: `docs/config/channels.md`, `docs/config/judges.md`

- [ ] **Step 1: Write `channels.md`**

Create `docs/config/channels.md`:
```markdown
# Channels

A channel is an ordered candidate list for a role. Mofu picks the first candidate
whose provider key is present and not in cooldown — so partial-key setups still
resolve. A `channel:NAME` in a panel contributes exactly one model (its best
available). Candidates may be any LiteLLM id or a Mofu alias.

```yaml
channels:
  frontier_coder:
    strategy: latest_best_available
    candidates: [anthropic/claude-opus-latest, openai/gpt-latest, opencode/glm-5.2]
```
Reference a channel anywhere a model is expected: `channel:frontier_coder`.
```

- [ ] **Step 2: Write `judges.md`**

Create `docs/config/judges.md`:
```markdown
# Judges

A named judge model, referenced as `judge:NAME`. The dict key includes the
`judge:` prefix. Used by `output: synthesize` fusion models; ignored by `merged`
and `pick` (see [output modes](output-modes.md)).

```yaml
judges:
  judge:best:
    model: channel:frontier_coder   # may be a channel, alias, or concrete id
    use_for: [hard]
```
A fusion model selects one with `judge: judge:best`.
```

- [ ] **Step 3: Commit**

```bash
git add docs/config/channels.md docs/config/judges.md
git commit -m "docs(config): channels + judges pages"
```

---

### Task 3: timeouts + providers/gateways pages

**Files:**
- Create: `docs/config/timeouts.md`, `docs/config/providers.md`

- [ ] **Step 1: Write `timeouts.md`**

Create `docs/config/timeouts.md`:
```markdown
# Timeouts

| field | scope | default |
|---|---|---|
| `timeout_seconds` | per model call (panel / judge / synth each) | 120 |
| `request_timeout_seconds` | whole panel+judge+synth pipeline (clean 504) | none (off) |

`request_timeout_seconds` is a ceiling — it only fires on a runaway and never adds
latency to a normal request. Worst case without it ≈ 3× `timeout_seconds`.

```yaml
mofu/fusion-coder:
  type: fusion
  timeout_seconds: 45
  request_timeout_seconds: 90   # fail fast past 90s total
```
```

- [ ] **Step 2: Write `providers.md`**

Create `docs/config/providers.md`:
```markdown
# Providers & gateways

Any model string LiteLLM understands works as a candidate, panel/judge/synth
member. Provider keys come from the environment or `.env` / `~/.mofu/.env`.

- **Native labs:** `anthropic/...`, `openai/...`, `gemini/...`, `deepseek/...`.
- **OpenCode Go:** `opencode/<model>` + `OPENCODE_API_KEY` (OpenAI-compatible Go
  models route via `/chat/completions`; MiniMax/Qwen Go via `/messages`).
- **OpenRouter:** `openrouter/<vendor>/<model>` + `OPENROUTER_API_KEY` — including
  `openrouter/fusion` as a panel member (a fusion endpoint inside your fusion).
- **Vercel AI Gateway / other OpenAI-compatible gateways:** add as a concrete id
  with a custom `api_base` (same pattern as the OpenCode seam in `backend.py`).

## Nested fusion
A panel/judge/synth member can itself be a fusion endpoint — `openrouter/fusion`,
or a second Mofu instance's OpenAI-compatible base. So you can fuse three fusion
models and synthesize with a fourth. (Internal `mofu/...` recursion is a future
primitive — see `docs/fusion-graph.md`.)
```

- [ ] **Step 3: Verify links resolve, then commit**

Run: `ls docs/config/` (expect: README, channels, judges, output-modes, quorum,
timeouts, providers).
```bash
git add docs/config/timeouts.md docs/config/providers.md
git commit -m "docs(config): timeouts + providers/gateways pages"
```

---

## Self-Review

- **Spec coverage:** Implements the spec's "docs/ for agent self-configuration"
  section — one page per primitive plus an index framed for an editing agent.
- **Placeholder scan:** none; every page is complete copy-paste content.
- **Consistency:** field names (`output`, `min_panel`, `timeout_seconds`,
  `request_timeout_seconds`, `judge:`/`channel:` prefixes) match `mofu/config.py`
  and the Phase 1/2 docs. Cross-links point at real files (output-modes.md,
  quorum.md created in earlier phases).
```
