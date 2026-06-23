# Quorum / Early-Termination Implementation Plan (Phase 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let a fusion panel proceed once enough members succeed, cancelling the
slowest stragglers — off by default.

**Architecture:** Add `min_panel` (fraction) + `straggler_grace_seconds` to
`FusionModelConfig`→`FusionPlan`. `run_panel` collects results incrementally
(`asyncio.wait(FIRST_COMPLETED)`), stops once a quorum of **successes** is reached,
optionally waits a grace window, cancels the rest, and returns results **in
original panel order**.

**Tech Stack:** Python 3.12 asyncio, pydantic v2, pytest (via `uv run`).

## Why this is subtle (context — read before implementing)

This replaces `asyncio.gather` (waits for the slowest). A naive sketch has five
bugs we must avoid (these ARE the tests):
1. **`math.ceil`, not `int`** — `int(0.66*3)=1` would proceed after one model.
2. **Count successes, not completions** — two *failures* must not satisfy quorum.
3. **Preserve panel order** — `find_consensus`/"top proposer" depend on panel order
   = priority; returning completion order silently changes tool-turn selection.
4. **Floor ≥ `min(2, panel_size)`** — fusion needs ≥2 to compare; never proceed
   with fewer successes than the floor *if more are still pending*.
5. **Non-deterministic drop** — quorum drops whoever is slowest *this request*, not
   a fixed weak model; the floor + success-count are what protect quality.

`min_panel` is a **target, not a requirement**: if fewer ever succeed (the rest
fail), proceed with what completed; 0 successes still raises `AllPanelFailedError`
downstream (unchanged).

## Global Constraints

- Run through `uv run`. TDD. Commit per task.
- Default unchanged: `min_panel` defaults to `1.0` (wait for all),
  `straggler_grace_seconds` to `0.0`.
- `_run_panel_one` already never raises (it returns `PanelOutput(ok=False)` on
  error), so `task.result()` is safe for completed tasks.
- Full suite green: `uv run pytest -q`.

---

### Task 1: `min_panel` + `straggler_grace_seconds` plumbing

**Files:**
- Modify: `mofu/config.py` (`FusionModelConfig`)
- Modify: `mofu/routing.py` (`FusionPlan`, `_fusion_plan`)
- Test: `tests/test_routing.py`

**Interfaces:**
- Produces: `FusionModelConfig.min_panel: float = 1.0`,
  `FusionModelConfig.straggler_grace_seconds: float = 0.0`; same on `FusionPlan`.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_routing.py`:
```python
def test_fusion_plan_carries_quorum_fields():
    from mofu.config import MofuConfig
    from mofu.routing import Resolver
    from tests.conftest import FakeBackend, TEST_CONFIG_DICT

    cfg_dict = {**TEST_CONFIG_DICT}
    cfg_dict["models"] = {**cfg_dict["models"]}
    cfg_dict["models"]["mofu/quorum"] = {
        "type": "fusion", "preset": "quality",
        "panel": ["channel:alpha", "test/delta"], "judge": "judge:best",
        "synthesizer": "channel:alpha", "min_panel": 0.5,
        "straggler_grace_seconds": 3.0,
    }
    cfg = MofuConfig.model_validate(cfg_dict)
    plan = Resolver(cfg, FakeBackend()).resolve("mofu/quorum")
    assert plan.min_panel == 0.5
    assert plan.straggler_grace_seconds == 3.0
    default = Resolver(cfg, FakeBackend()).resolve("mofu/fusion")
    assert default.min_panel == 1.0 and default.straggler_grace_seconds == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_routing.py::test_fusion_plan_carries_quorum_fields -v`
Expected: FAIL — fields don't exist.

- [ ] **Step 3: Add the config fields**

In `mofu/config.py`, in `class FusionModelConfig`, after `output: ...`:
```python
    min_panel: float = 1.0               # fraction of panel to wait for (1.0 = all)
    straggler_grace_seconds: float = 0.0  # after quorum, wait this long for the rest
```

- [ ] **Step 4: Add the plan fields and thread them**

In `mofu/routing.py`, in `class FusionPlan`, after `output: str = "synthesize"`:
```python
    min_panel: float = 1.0
    straggler_grace_seconds: float = 0.0
```
In `_fusion_plan`'s `return FusionPlan(...)`, add:
```python
            min_panel=spec.min_panel,
            straggler_grace_seconds=spec.straggler_grace_seconds,
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/test_routing.py::test_fusion_plan_carries_quorum_fields -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add mofu/config.py mofu/routing.py tests/test_routing.py
git commit -m "feat(fusion): add min_panel + straggler_grace config/plan fields"
```

---

### Task 2: `run_panel` early-exit with quorum

**Files:**
- Modify: `mofu/fusion.py` (`run_panel`, add `_quorum_needed`)
- Test: `tests/test_fusion_tools.py`

**Interfaces:**
- Consumes: `_run_panel_one` (never raises), `PanelOutput.ok`.
- Produces: `run_panel(..., min_panel: float = 1.0, straggler_grace: float = 0.0)`
  returning completed `PanelOutput`s in original panel order; `_quorum_needed(n,
  min_panel) -> int`.

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_fusion_tools.py` (reuses `asyncio` already imported there):
```python
class _PerModelSlow(FakeBackend):
    def __init__(self, delays, **kw):
        super().__init__(**kw)
        self.delays = delays

    async def complete(self, model, messages, **kwargs):
        await asyncio.sleep(self.delays.get(model, 0.0))
        return await super().complete(model, messages, **kwargs)


def test_quorum_needed_math():
    from mofu.fusion import _quorum_needed
    assert _quorum_needed(3, 1.0) == 3      # default = all
    assert _quorum_needed(3, 0.66) == 2     # ceil, not int(1.98)=1
    assert _quorum_needed(2, 0.5) == 2      # floor min(2,n) protects
    assert _quorum_needed(1, 0.5) == 1      # 1-model panel
    assert _quorum_needed(5, 0.6) == 3


async def test_run_panel_drops_slowest_straggler():
    models = ["test/a", "test/b", "test/c"]
    backend = _PerModelSlow({"test/c": 0.3})  # c is the straggler
    outs = await run_panel(
        backend, models, MESSAGES,
        max_tokens=64, temperature=0.2, timeout=30, min_panel=0.66,
    )
    got = [o.model for o in outs]
    assert "test/c" not in got            # straggler cancelled
    assert got == ["test/a", "test/b"]    # original panel order preserved


async def test_run_panel_full_when_min_panel_one():
    backend = _PerModelSlow({"test/c": 0.05})
    outs = await run_panel(
        backend, ["test/a", "test/b", "test/c"], MESSAGES,
        max_tokens=64, temperature=0.2, timeout=30,  # min_panel defaults 1.0
    )
    assert [o.model for o in outs] == ["test/a", "test/b", "test/c"]


async def test_quorum_counts_successes_not_completions():
    # b fails instantly; quorum of 2 must still wait for c (a real success).
    backend = _PerModelSlow({"test/c": 0.2}, fail_models={"test/b"})
    outs = await run_panel(
        backend, ["test/a", "test/b", "test/c"], MESSAGES,
        max_tokens=64, temperature=0.2, timeout=30, min_panel=0.66,
    )
    ok = [o.model for o in outs if o.ok]
    assert set(ok) == {"test/a", "test/c"}   # 2 successes, not [a, failed-b]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_fusion_tools.py -k "quorum or run_panel_drops or run_panel_full" -v`
Expected: FAIL — `_quorum_needed` missing; `run_panel` has no `min_panel` arg.

- [ ] **Step 3: Add `_quorum_needed` and rewrite `run_panel`**

In `mofu/fusion.py`, add `import math` near the top imports if absent, then add
above `run_panel`:
```python
def _quorum_needed(n: int, min_panel: float) -> int:
    """How many panel SUCCESSES to wait for before proceeding. Floor of min(2, n)
    keeps fusion meaningful; capped at n."""
    floor = min(2, n)
    needed = max(floor, math.ceil(min_panel * n))
    return min(needed, n)
```
Replace the body of `run_panel` (keep the signature's existing params, add the two
new ones):
```python
async def run_panel(
    backend: LLMBackend, models: list[str], messages: list[dict],
    *, max_tokens: int, temperature: float, timeout: float,
    tools: list[dict] | None = None, tool_choice: Any | None = None,
    min_panel: float = 1.0, straggler_grace: float = 0.0,
) -> list[PanelOutput]:
    """Run panel members in parallel. With min_panel < 1.0, proceed once a quorum of
    SUCCESSES is reached and cancel the rest; results are returned in panel order."""
    panel_messages = build_panel_messages(messages)
    extra: dict[str, Any] = {}
    if tools is not None:
        extra["tools"] = tools
    if tool_choice is not None:
        extra["tool_choice"] = tool_choice

    tasks: dict[asyncio.Task, int] = {
        asyncio.ensure_future(
            _run_panel_one(backend, i, model, panel_messages,
                           max_tokens=max_tokens, temperature=temperature,
                           timeout=timeout, extra=extra)
        ): i
        for i, model in enumerate(models)
    }
    needed = _quorum_needed(len(models), min_panel)
    by_index: dict[int, PanelOutput] = {}
    successes = 0
    pending = set(tasks)

    while pending and successes < needed:
        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            out = t.result()
            by_index[tasks[t]] = out
            if out.ok:
                successes += 1

    if pending and straggler_grace > 0:
        done, pending = await asyncio.wait(pending, timeout=straggler_grace)
        for t in done:
            out = t.result()
            by_index[tasks[t]] = out

    for t in pending:
        t.cancel()

    return [by_index[i] for i in sorted(by_index)]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_fusion_tools.py -k "quorum or run_panel_drops or run_panel_full" -v`
Expected: PASS

- [ ] **Step 5: Full suite (existing run_panel callers use defaults → unaffected)**

Run: `uv run pytest -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add mofu/fusion.py tests/test_fusion_tools.py
git commit -m "feat(fusion): quorum early-termination in run_panel"
```

---

### Task 3: thread quorum through `prepare_fusion`

**Files:**
- Modify: `mofu/fusion.py` (`prepare_fusion` → `run_panel` call)
- Test: `tests/test_fusion_tools.py`

**Interfaces:**
- Consumes: `FusionPlan.min_panel`, `FusionPlan.straggler_grace_seconds`.
- Produces: end-to-end quorum via `run_fusion` honoring the plan.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_fusion_tools.py`:
```python
async def test_run_fusion_honors_plan_quorum(test_config):
    backend = _PerModelSlow({"test/delta": 0.3})  # delta is a panel member of mofu/fusion
    plan = _fusion_plan(test_config, backend)
    plan.min_panel = 0.66
    result = await run_fusion(backend, plan, MESSAGES)
    panel_models = [p.model for p in result.context.panel_outputs]
    assert "test/delta" not in panel_models   # slow straggler dropped
    assert result.final_status == "ok"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_fusion_tools.py::test_run_fusion_honors_plan_quorum -v`
Expected: FAIL — `prepare_fusion` still waits for all (delta present).

- [ ] **Step 3: Pass the plan's quorum into `run_panel`**

In `mofu/fusion.py`, in `prepare_fusion`, update the `run_panel(...)` call to add:
```python
        min_panel=plan.min_panel, straggler_grace=plan.straggler_grace_seconds,
```

- [ ] **Step 4: Run test + full suite**

Run: `uv run pytest tests/test_fusion_tools.py::test_run_fusion_honors_plan_quorum -v && uv run pytest -q`
Expected: PASS; all green.

- [ ] **Step 5: Commit**

```bash
git add mofu/fusion.py tests/test_fusion_tools.py
git commit -m "feat(fusion): wire plan quorum into prepare_fusion"
```

---

### Task 4: docs + example

**Files:**
- Create: `docs/config/quorum.md`
- Modify: `examples/config.yaml` (comment)

- [ ] **Step 1: Write the doc**

Create `docs/config/quorum.md`:
```markdown
# Quorum (early panel termination)

By default a fusion panel waits for every member. `min_panel` lets it proceed once
a fraction succeed, cancelling the slowest stragglers — a latency lever, off by
default.

| field | default | meaning |
|---|---|---|
| `min_panel` | `1.0` | fraction of the panel to wait for (successes). `0.66` of 3 = 2. |
| `straggler_grace_seconds` | `0.0` | after the quorum is met, wait this long for the rest before cancelling. |

Rules: counts **successes** (a failed member doesn't count); floor of `min(2,
panel_size)` so fusion always has ≥2 to compare when available; results keep panel
order (priority). The dropped member is whoever is slowest *this request* — not a
fixed model — so keep `min_panel` modest (e.g. `0.66`–`0.8`) on quality recipes.

```yaml
mofu/fast-fusion:
  type: fusion
  panel: [opencode/deepseek-v4-flash, opencode/kimi-k2.7-code, opencode/mimo-v2.5]
  min_panel: 0.66            # proceed at 2 of 3
  straggler_grace_seconds: 4 # but give a near-done 3rd up to 4s
```
```

- [ ] **Step 2: Note it in the example config**

In `examples/config.yaml`, add above the first fusion model:
```yaml
  # Optional latency lever: min_panel (1.0=all) + straggler_grace_seconds — see docs/config/quorum.md
```

- [ ] **Step 3: Verify + commit**

```bash
uv run pytest -q
git add docs/config/quorum.md examples/config.yaml
git commit -m "docs(fusion): document quorum / min_panel"
```

---

## Self-Review

- **Spec coverage:** Implements the spec's "Quorum / early-termination" section
  fully — fraction knob, grace window, count-successes, ceil, floor, preserve-order,
  cancel stragglers, integrate existing timeout. Off by default.
- **Placeholder scan:** none; full code in every step.
- **Type consistency:** `min_panel: float` / `straggler_grace_seconds: float`
  consistent across config, plan, `run_panel(min_panel=, straggler_grace=)`,
  `prepare_fusion`. `_quorum_needed(n, min_panel) -> int` used as defined.
- **Edge cases covered by tests:** ceil math, success-vs-completion counting,
  order preservation, full-panel default, straggler drop.
```
