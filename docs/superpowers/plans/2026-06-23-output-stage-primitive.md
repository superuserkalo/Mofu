# Output-Stage Primitive Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make a fusion model's answer-turn output a configurable primitive —
`output: synthesize | merged | pick` — without changing the current default.

**Architecture:** Add an `output` field to `FusionModelConfig` → `FusionPlan`.
`synthesize` (default) keeps today's panel→judge→synth. `merged` skips the
structured judge and lets the synthesizer aggregate raw candidates (MoA-style).
`pick` skips judge *and* synth, returning the highest-priority successful panel
member verbatim. Tool/action turns are unaffected.

**Tech Stack:** Python 3.12, pydantic v2, FastAPI, pytest (via `uv run`).

## Global Constraints

- Always run through `uv run` (no bare `python`).
- TDD: write the failing test, watch it fail, minimal code, watch it pass, commit.
- Default behavior must not change: `output` defaults to `"synthesize"`.
- Preserve invariants: tool turns return tool calls verbatim; failure ladder
  unchanged; metadata-only traces; only `LiteLLMBackend` imports litellm.
- Panel order = priority; `ctx.successes[0]` is the top-priority successful member.
- Full suite must stay green: `uv run pytest -q`.

---

### Task 1: `output` config + plan plumbing

**Files:**
- Modify: `mofu/config.py` (`FusionModelConfig`)
- Modify: `mofu/routing.py` (`FusionPlan`, `_fusion_plan`)
- Test: `tests/test_routing.py`

**Interfaces:**
- Produces: `FusionModelConfig.output: Literal["synthesize","merged","pick"]`
  (default `"synthesize"`); `FusionPlan.output: str` (default `"synthesize"`).

- [ ] **Step 1: Write the failing test**

Add to `tests/test_routing.py`:
```python
def test_fusion_plan_carries_output_mode():
    from mofu.config import MofuConfig
    from mofu.routing import Resolver
    from tests.conftest import FakeBackend, TEST_CONFIG_DICT

    cfg_dict = {**TEST_CONFIG_DICT}
    cfg_dict["models"] = {**cfg_dict["models"]}
    cfg_dict["models"]["mofu/merged"] = {
        "type": "fusion", "preset": "quality", "output": "merged",
        "panel": ["channel:alpha", "test/delta"], "judge": "judge:best",
        "synthesizer": "channel:alpha",
    }
    cfg = MofuConfig.model_validate(cfg_dict)
    backend = FakeBackend()
    resolver = Resolver(cfg, backend)
    assert resolver.resolve("mofu/merged").output == "merged"
    assert resolver.resolve("mofu/fusion").output == "synthesize"  # default
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_routing.py::test_fusion_plan_carries_output_mode -v`
Expected: FAIL — `FusionModelConfig` has no `output` / `FusionPlan` has no `output`.

- [ ] **Step 3: Add the config field**

In `mofu/config.py`, in `class FusionModelConfig`, after `synthesizer: str = ""`:
```python
    output: Literal["synthesize", "merged", "pick"] = "synthesize"
```
(`Literal` is already imported in `config.py`.)

- [ ] **Step 4: Add the plan field and thread it**

In `mofu/routing.py`, in `class FusionPlan`, after `synthesizer: str | None`:
```python
    output: str = "synthesize"
```
In `_fusion_plan`, in the `return FusionPlan(...)`, add the argument:
```python
            output=spec.output,
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/test_routing.py::test_fusion_plan_carries_output_mode -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add mofu/config.py mofu/routing.py tests/test_routing.py
git commit -m "feat(fusion): add output mode config (synthesize|merged|pick)"
```

---

### Task 2: non-streaming output modes (merged skips judge; pick skips judge+synth)

**Files:**
- Modify: `mofu/fusion.py` (`prepare_fusion` judge gating; `_run_fusion` answer branch)
- Test: `tests/test_fusion_tools.py`

**Interfaces:**
- Consumes: `FusionPlan.output` (Task 1); `FusionContext.successes` (priority order);
  `FakeBackend.calls` records `(stage, model)` where stage ∈ {panel, judge, synth, ...}.
- Produces: `run_fusion` honoring `plan.output` on answer turns — `merged` runs no
  judge; `pick` runs neither judge nor synth and returns `ctx.successes[0].content`.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_fusion_tools.py`:
```python
async def test_merged_mode_skips_judge_and_synthesizes(test_config):
    backend = FakeBackend()
    plan = _fusion_plan(test_config, backend)
    plan.output = "merged"
    result = await run_fusion(backend, plan, MESSAGES)
    assert result.final_status == "ok"
    assert result.content.startswith("FINAL")          # synthesizer ran
    assert result.context.judge is None                # judge skipped
    assert not any(stage == "judge" for stage, _ in backend.calls)


async def test_pick_mode_returns_top_member_no_judge_no_synth(test_config):
    backend = FakeBackend()
    plan = _fusion_plan(test_config, backend)
    plan.output = "pick"
    result = await run_fusion(backend, plan, MESSAGES)
    assert result.final_status == "ok"
    assert result.content.startswith("PANEL")          # a raw panel answer
    assert result.synth is None
    assert not any(stage in ("judge", "synth") for stage, _ in backend.calls)


async def test_synthesize_mode_unchanged(test_config):
    backend = FakeBackend()
    plan = _fusion_plan(test_config, backend)
    assert plan.output == "synthesize"
    result = await run_fusion(backend, plan, MESSAGES)
    assert result.content.startswith("FINAL")
    assert result.context.judge is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_fusion_tools.py -k "merged_mode or pick_mode or synthesize_mode" -v`
Expected: FAIL — `merged`/`pick` currently run the judge and synthesizer anyway.

- [ ] **Step 3: Gate the answer-turn judge in `prepare_fusion`**

In `mofu/fusion.py`, in `prepare_fusion`, change the judge block condition from:
```python
    judge: JudgeResult | None = None
    if plan.judge:
```
to:
```python
    judge: JudgeResult | None = None
    if plan.output == "synthesize" and plan.judge:
```
(This block is *after* the action-turn early return, so tool turns and their
action-judge are unaffected.)

- [ ] **Step 4: Add the `pick` branch in `_run_fusion`**

In `mofu/fusion.py`, in `_run_fusion`, immediately after the action-turn block
(the `if ctx.action is not None:` return) and before the `synth = await
run_synthesis(...)` call, insert:
```python
    # pick: no authoring — return the highest-priority panel member verbatim.
    if plan.output == "pick":
        best = ctx.successes[0]
        return FusionResult(
            content=best.content or "", context=ctx, synth=None,
            usage=best.usage or empty_usage(), warnings=list(ctx.warnings),
            final_status="ok",
        )
```
(`merged` needs no branch here: with the judge skipped in Step 3, `ctx.judge_text`
is `None`, so the existing `run_synthesis` aggregates the raw candidates — exactly
MoA-style.)

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_fusion_tools.py -k "merged_mode or pick_mode or synthesize_mode" -v`
Expected: PASS

- [ ] **Step 6: Run the full suite**

Run: `uv run pytest -q`
Expected: all pass (no regressions in existing fusion/openai tests).

- [ ] **Step 7: Commit**

```bash
git add mofu/fusion.py tests/test_fusion_tools.py
git commit -m "feat(fusion): merged + pick output modes (non-streaming)"
```

---

### Task 3: streaming output modes (pick streams top member; merged via synthesis)

**Files:**
- Modify: `mofu/server.py` (`_handle_fusion` streaming branch)
- Test: `tests/test_fusion_tools.py`

**Interfaces:**
- Consumes: `FusionContext.successes`, `FusionPlan.output`, `stream_completion`,
  `prepare_fusion`, `stream_synthesis` (all in `mofu/server.py` scope already).
- Produces: streaming responses for `pick` (one-shot top-member body) and `merged`
  (existing `stream_synthesis`, judge already skipped).

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_fusion_tools.py`:
```python
def test_pick_mode_streaming_emits_top_member(test_config):
    backend = FakeBackend()
    app = create_app(test_config, backend=backend, trace_store=False)
    # force pick on the resolved model
    app.state.mofu.resolver.resolve("mofu/fusion")  # warm
    client = TestClient(app)
    # patch the config's model to pick via a fresh app:
    cfg = test_config.model_copy(deep=True)
    cfg.models["mofu/fusion"].output = "pick"
    client = TestClient(create_app(cfg, backend=FakeBackend(), trace_store=False))
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": MESSAGES, "stream": True},
    )
    assert resp.status_code == 200
    assert "PANEL" in resp.text
    assert "[DONE]" in resp.text


def test_merged_mode_streaming_emits_synthesis(test_config):
    cfg = test_config.model_copy(deep=True)
    cfg.models["mofu/fusion"].output = "merged"
    backend = FakeBackend()
    client = TestClient(create_app(cfg, backend=backend, trace_store=False))
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": MESSAGES, "stream": True},
    )
    assert resp.status_code == 200
    assert "FINAL" in resp.text
    assert "[DONE]" in resp.text
    assert not any(stage == "judge" for stage, _ in backend.calls)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_fusion_tools.py -k "pick_mode_streaming or merged_mode_streaming" -v`
Expected: FAIL — `pick` currently streams the synthesizer (no "PANEL" text), and
`merged` may still call the judge before this task.

- [ ] **Step 3: Handle `pick` in the streaming branch**

In `mofu/server.py`, in `_handle_fusion`, inside the `if stream:` block, after the
`if ctx.action is not None:` return and before the existing
`return StreamingResponse(stream_completion(... stream_synthesis ...))`, insert:
```python
        if plan.output == "pick":
            async def _one() -> AsyncIterator[str]:
                yield ctx.successes[0].content or ""
            return StreamingResponse(
                stream_completion(plan.virtual_model, _one()),
                media_type="text/event-stream",
            )
```
(`merged` needs no streaming change: the judge is already skipped in
`prepare_fusion`, so the existing `stream_synthesis` aggregates raw candidates.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_fusion_tools.py -k "pick_mode_streaming or merged_mode_streaming" -v`
Expected: PASS

- [ ] **Step 5: Run the full suite**

Run: `uv run pytest -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add mofu/server.py tests/test_fusion_tools.py
git commit -m "feat(fusion): streaming for merged + pick output modes"
```

---

### Task 4: docs + example config

**Files:**
- Create: `docs/config/output-modes.md`
- Modify: `examples/config.yaml` (comment)
- Modify: `mofu/config.py` (`DEFAULT_CONFIG_YAML` comment)

**Interfaces:** none (documentation only).

- [ ] **Step 1: Write the config doc**

Create `docs/config/output-modes.md`:
```markdown
# Output modes

A fusion model's `output` controls its answer-turn behavior. Default keeps the
OpenRouter-style pipeline; the others trade quality for cost/latency. Tool/action
turns are unaffected (they always select a tool call verbatim).

| `output` | shape | trade-off |
|---|---|---|
| `synthesize` (default) | panel → judge (JSON) → synthesizer | best quality; the synthesizer is ~75% of fusion's gain |
| `merged` | panel → synthesizer aggregates raw candidates (no judge) | one fewer call (MoA-style); no structured-judge signal |
| `pick` | panel → return the best panel member verbatim (no judge, no synth) | fastest/cheapest; no fusion authoring |

```yaml
mofu/fast-fusion:
  type: fusion
  output: pick            # or: merged, synthesize
  panel: [opencode/deepseek-v4-flash, opencode/kimi-k2.7-code]
  synthesizer: opencode/deepseek-v4-flash   # used by synthesize/merged; ignored by pick
  judge: opencode/deepseek-v4-flash         # used by synthesize; ignored by merged/pick
```
```

- [ ] **Step 2: Note the field in the example config**

In `examples/config.yaml`, add a comment line above the first fusion model
(`mofu/fusion-coder:` block):
```yaml
  # Optional: output: synthesize (default) | merged | pick  (see docs/config/output-modes.md)
```
Mirror the same comment in `mofu/config.py`'s `DEFAULT_CONFIG_YAML` above its first
fusion model.

- [ ] **Step 3: Verify nothing broke**

Run: `uv run python -m compileall -q mofu && uv run pytest -q`
Expected: compile OK; all tests pass.

- [ ] **Step 4: Commit**

```bash
git add docs/config/output-modes.md examples/config.yaml mofu/config.py
git commit -m "docs(fusion): document output modes + example config"
```

---

## Self-Review

- **Spec coverage:** Implements the spec's "Decision: default output stage" table
  (`synthesize`/`merged`/`pick`) and "judge becomes structurally optional." Quorum,
  caching, future primitives are *out of scope* (later phases) per the spec's
  phased decomposition — not gaps.
- **Placeholder scan:** none; every step has concrete code/commands.
- **Type consistency:** `output` is `Literal[...]` on the config and `str` on the
  plan (default `"synthesize"`) in every reference; `ctx.successes[0]` used
  consistently for the top-priority member; `FusionResult(..., synth=None)` matches
  the existing action-turn construction.
- **Known minor follow-up (not a blocker):** `pick` sets `synth=None`, so
  `result.synthesizer_model` is `None` in traces (the picked member isn't recorded
  as author). Acceptable for this phase; revisit if trace clarity needs it.
```
