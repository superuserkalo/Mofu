# Provider Prompt-Caching Probe + Opt-In Plan (Phase 4)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Determine whether the OpenCode proxy honors provider prompt caching, then
(if so) add an opt-in `prompt_caching` that injects `cache_control` markers — to cut
cost/latency on multi-turn agent loops.

**Outcome (2026-06-24):** OpenAI-routed OpenCode prompt-cache reads were confirmed
on `opencode/deepseek-v4-flash`. Anthropic-routed OpenCode accepted
`cache_control` and reported cache creation on `opencode/qwen3.7-plus`, but
cache-read behavior was inconclusive because repeated Qwen calls timed out. Mofu
therefore keeps config-level prompt caching disabled; backend opt-in injection is
implemented for explicit experiments.

**Architecture:** Research-first. Task 1 probes real endpoints and records the
finding. Task 2 adds an opt-in flag + a pure message-transformation that injects
`cache_control` on the system block for Anthropic-routed (`/messages`) OpenCode
models; OpenAI-routed models cache automatically if the backend supports it.

**Tech Stack:** Python 3.12, LiteLLM, pytest (via `uv run`).

## Context (read first)

- LiteLLM supports prompt caching: **OpenAI/DeepSeek/xAI auto-cache** (no marker);
  **Anthropic/Gemini/Bedrock need `cache_control` markers**, or LiteLLM's
  `cache_control_injection_points`.
- Mofu's OpenCode models go through a proxy (`opencode.ai/zen/go`) on a custom
  `api_base`. **Whether that proxy passes caching through is unknown** — hence the
  probe. Do NOT inject markers blindly.
- The win is multi-turn agent loops: the stable conversation prefix is cached per
  model across turns.

## Global Constraints

- Run through `uv run`. Off by default (`prompt_caching: false`).
- Task 1 makes real API calls (small cost, uses `OPENCODE_API_KEY`) — run
  deliberately.
- Only ship Task 2's enablement if Task 1 shows caching is honored; the injection
  code itself is TDD-tested regardless.

---

### Task 1: Probe whether OpenCode honors prompt caching

**Files:**
- Create: `scripts/probe_caching.py`
- Create: `docs/config/caching.md` (records the finding)

**Interfaces:** none (observational).

- [ ] **Step 1: Write the probe script**

Create `scripts/probe_caching.py`:
```python
"""Probe whether a model caches a repeated prompt prefix.

Usage: uv run python scripts/probe_caching.py opencode/deepseek-v4-flash
Sends two calls sharing a large system prefix and prints each usage object;
look for cached_tokens / cache_creation_input_tokens / prompt_tokens_details.
"""
import asyncio
import sys

from mofu.backend import get_default_backend

BIG_PREFIX = "You are a coding assistant.\n" + ("# context line\n" * 800)


async def main(model: str) -> None:
    backend = get_default_backend()
    msgs = [{"role": "system", "content": BIG_PREFIX},
            {"role": "user", "content": "Say OK."}]
    for i in (1, 2):
        r = await backend.complete(model, msgs, max_tokens=8, timeout=60)
        usage = getattr(r.raw, "usage", None)
        print(f"call {i} usage:", usage)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "opencode/deepseek-v4-flash"))
```

- [ ] **Step 2: Run the probe against an OpenAI-routed and an Anthropic-routed model**

Run:
```bash
uv run python scripts/probe_caching.py opencode/deepseek-v4-flash
uv run python scripts/probe_caching.py --prompt-caching --timeout 120 opencode/qwen3.7-plus
```
Observe whether call 2's usage shows cached prompt tokens
(`cached_tokens` / `prompt_tokens_details.cached_tokens` /
`cache_read_input_tokens`).

- [ ] **Step 3: Record the finding**

Create `docs/config/caching.md` and write the observed result, e.g.:
```markdown
# Prompt caching

Provider prompt caching reuses a repeated prompt prefix server-side, cutting cost +
latency on multi-turn loops. LiteLLM: OpenAI/DeepSeek auto-cache; Anthropic needs
`cache_control` markers.

## OpenCode proxy finding (2026-06-23)
- `opencode/deepseek-v4-flash` (OpenAI-routed): <cached / not cached — fill from probe>
- `opencode/qwen3.7-plus` (Anthropic-routed): <cached / not cached — fill from probe>

## Enabling (if honored)
Set `prompt_caching: true` on a fusion/direct model (default off). Mofu injects
`cache_control` on the system block for Anthropic-routed OpenCode models; OpenAI-
routed models cache automatically.
```

- [ ] **Step 4: Commit**

```bash
git add scripts/probe_caching.py docs/config/caching.md
git commit -m "chore(caching): probe script + finding for OpenCode prompt caching"
```

---

### Task 2: Opt-in `cache_control` injection (Anthropic-routed)

> Ship the *enablement* only if Task 1 showed caching is honored. The injection
> transformation below is TDD-tested regardless.

**Files:**
- Modify: `mofu/backend.py` (inject `cache_control` for `/messages` models when enabled)
- Test: `tests/test_backend.py`

**Interfaces:**
- Produces: `LiteLLMBackend(prompt_caching: bool = False)`; when true and the call
  routes to an Anthropic `/messages` OpenCode model, the last system message block
  carries `{"cache_control": {"type": "ephemeral"}}`.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_backend.py`:
```python
async def test_prompt_caching_injects_cache_control_for_messages_model(monkeypatch, tmp_path):
    _disable_dotenv(monkeypatch)
    _clear_opencode_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")

    backend = LiteLLMBackend(prompt_caching=True)
    captured = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        from types import SimpleNamespace
        msg = SimpleNamespace(content="ok")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None)

    monkeypatch.setattr(backend._litellm, "acompletion", fake_acompletion)

    await backend.complete(
        "opencode/minimax-m3",  # Anthropic-routed (/messages)
        [{"role": "system", "content": "big prefix"}, {"role": "user", "content": "hi"}],
    )
    sys_msg = captured["messages"][0]
    # content is normalized to a block list carrying cache_control
    assert isinstance(sys_msg["content"], list)
    assert sys_msg["content"][-1]["cache_control"] == {"type": "ephemeral"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_backend.py::test_prompt_caching_injects_cache_control_for_messages_model -v`
Expected: FAIL — `LiteLLMBackend` has no `prompt_caching`, no injection.

- [ ] **Step 3: Implement the opt-in injection**

In `mofu/backend.py`, change `__init__` to accept the flag:
```python
    def __init__(self, prompt_caching: bool = False) -> None:
        self.prompt_caching = prompt_caching
```
(keep the existing body after this line). Add a helper:
```python
    def _with_cache_control(self, messages: list[dict]) -> list[dict]:
        """Mark the last system message as a cache breakpoint (Anthropic format)."""
        out = [dict(m) for m in messages]
        for m in reversed(out):
            if m.get("role") == "system":
                content = m.get("content")
                if isinstance(content, str):
                    m["content"] = [{"type": "text", "text": content,
                                     "cache_control": {"type": "ephemeral"}}]
                elif isinstance(content, list) and content:
                    last = dict(content[-1])
                    last["cache_control"] = {"type": "ephemeral"}
                    m["content"] = [*content[:-1], last]
                break
        return out
```
In `complete`, after `call_model, provider_kwargs = self._resolve_model_call(model)`,
inject when enabled and the call is Anthropic-routed:
```python
        if self.prompt_caching and call_model.startswith("anthropic/"):
            messages = self._with_cache_control(messages)
```

- [ ] **Step 4: Run test + full suite**

Run: `uv run pytest tests/test_backend.py::test_prompt_caching_injects_cache_control_for_messages_model -v && uv run pytest -q`
Expected: PASS; all green.

- [ ] **Step 5: Wire the flag (only if Task 1 positive)**

If the probe was positive, add `prompt_caching: bool = False` to the relevant
config and pass it into `get_default_backend()`/`LiteLLMBackend(...)`. If the probe
was negative, stop here and record that in `docs/config/caching.md` — the
transformation stays available but unused.

- [ ] **Step 6: Commit**

```bash
git add mofu/backend.py tests/test_backend.py
git commit -m "feat(backend): opt-in cache_control injection for Anthropic-routed models"
```

---

## Self-Review

- **Spec coverage:** Implements the spec's "Provider prompt caching — gated on a
  probe" section: probe first, opt-in injection, off by default, no blind markers.
- **Placeholder scan:** the only intentional blanks are the probe *results* in
  `caching.md` (filled at runtime from Step 2/3) — observational, not code.
- **Type consistency:** `LiteLLMBackend(prompt_caching: bool=False)` and
  `_with_cache_control(messages) -> list[dict]` used consistently; injection gated on
  `call_model.startswith("anthropic/")` (the `/messages` route from `_resolve_model_call`).
- **Honest dependency:** Task 2 Step 5 (enablement) is conditional on Task 1's
  empirical result; the injection code is TDD-tested independently.
```
