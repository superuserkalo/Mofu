# Handoff

## Next session focus

Continue the `mofu` MVP simplification/refactor after the previous AI session hit a limit.

The important context: the user explicitly challenged not only the small helper packages, but the whole 6-subpackage architecture as likely over-engineered for the MVP. The next agent should treat the preferred direction as: **ruthlessly simplify to a flat, human-maintainable module layout unless the actual working tree proves that doing so breaks behavior.**

## Current state

- Project/repo: `mofu`, branch shown by user as `master`.
- User is on Windows; path shown: `C:\Users\k.gantchev.adm\mofu\mofu`.
- Current tree shown by user appears already mostly flat:
  - `backend.py`
  - `cli.py`
  - `config.py`
  - `exporters.py`
  - `fusion.py`
  - `registry.py`
  - `routing.py`
  - `server.py`
  - `traces.py`
  - `__init__.py`
  - `__main__.py`
  - `__pycache__/`
- Previous session first did a partial de-bloat:
  - Flattened `traces/` -> `traces.py`.
  - Flattened `exporters/` -> `exporters.py`.
  - Removed redundant `main.py`; `__main__.py` imports `mofu.cli.main`.
  - Collapsed registry pricing/capability scaffolding toward alias map + pricing.
  - Reported `35 passed` and CLI smoke tests green at that intermediate point.
- Then the user pushed harder: the remaining `config/`, `registry/`, `routing/`, `fusion/`, `api/`, `providers/`-style subpackage architecture still felt like over-engineering.
- The AI agreed and decided: **go fully flat, zero subpackages, one module per concern**.
- It began writing merged modules:
  - `mofu/config.py`: schema + defaults + loader.
  - `mofu/registry.py`: aliases + pricing + channel selection.
  - `mofu/backend.py`: `LLMBackend`, `CompletionResult`, LiteLLM implementation, default backend factory.
  - `mofu/routing.py`: resolver + health/fallbacks + presets.
  - `mofu/fusion.py`: judge schema/prompts + panel/judge/synthesis/planner.
  - `mofu/server.py`: FastAPI app + OpenAI-compatible shapes + SSE streaming + errors.
- It deleted the six subpackage directories and started updating imports in `cli.py`, `exporters.py`, and tests.
- Session ended before compile/tests/smoke tests were run after the final flattening pass.

## Key decisions and constraints

- Primary decision: **flat module architecture is the target for this MVP**:

  ```text
  mofu/
    __init__.py
    __main__.py
    cli.py
    config.py
    registry.py
    backend.py
    routing.py
    fusion.py
    server.py
    traces.py
    exporters.py
  ```

- Design principle: maintain the same functionality while making the code understandable by a human maintainer.
- Avoid speculative abstractions and future-proofing that is not used now.
- Preserve these likely load-bearing pieces:
  - `LLMBackend` abstraction, because tests use fake backends and it keeps LiteLLM swappable.
  - Basic registry alias resolution and cost estimation.
  - Routing/fallback/health logic if it is actually exercised.
  - Fusion degradation behavior: one panel failure continues; all panel failure errors; judge failure falls back to raw panel outputs; synthesizer failure returns best panel answer with warning.
  - Trace privacy invariant: traces store metadata only, never prompts, outputs, API keys, or secrets.
  - Tooling invariant: client tools are passed through only for direct models; fusion/virtual routes should not blindly pass tool calls to multiple providers unless explicitly designed/tested.
- Do not commit unless the user explicitly asks.
- Keep tests green; behavior preservation matters more than aesthetic flattening.

## Existing artifacts and references

- Source transcript uploaded in this conversation: `Pasted text.txt`.
- User-provided current tree is the best visible clue that the final flat files exist, but it does not prove they compile.
- Previous session said the intermediate de-bloat passed `35` tests and CLI smoke tests, but the final full flattening was interrupted before verification.
- Critical caution from transcript: some generated snippets for `registry.py` and `backend.py` appeared malformed in the displayed write output, e.g. docstrings/import lines looked like:
  - `""The model registry...` rather than `"""The model registry...`.
  - `rom __future__ import annotations` rather than `from __future__ import annotations`.
  This may be only a transcript/rendering issue, but the next agent must inspect the real files before assuming they are valid.

## Open questions or risks

- The working tree may contain syntax errors from the interrupted flat rewrite.
- There may be stale imports in tests, docs, package metadata, or CLI entry points that still reference removed packages:
  - `mofu.config.loader`
  - `mofu.config.schema`
  - `mofu.registry.models`
  - `mofu.registry.channels`
  - `mofu.routing.resolver`
  - `mofu.fusion.planner`
  - `mofu.api.server`
  - `mofu.providers` / `mofu.providers.base`
  - `mofu.traces.store` / `mofu.traces.schema`
  - `mofu.exporters.*`
- Packaging metadata may still assume package subdirectories. Check `pyproject.toml`, package discovery, console scripts, and any README/CLAUDE docs.
- `fusion.py` and `server.py` are now large modules; the goal is not “fewest files at all costs.” If a flat file becomes genuinely unreadable, prefer one cohesive module plus clear sections before reintroducing packages. For MVP, avoid tiny subpackages.
- Current model aliases/pricing shown in the previous session used future-looking model names; if these are seeds only, missing pricing should safely cost `0`. Do not spend time verifying public model availability unless the task is explicitly about current model correctness.

## Suggested skills

No specific skill required; proceed with standard conversation context.

## Recommended next steps

1. Inspect the actual Git state before editing:

   ```bash
   git status --short
   git diff --stat
   git diff -- mofu tests README.md CLAUDE.md pyproject.toml
   git log --oneline --decorate -n 20
   ```

2. Validate whether the flat files compile:

   ```bash
   python -m compileall mofu tests
   ```

3. If compilation fails, fix syntax first, especially in:
   - `mofu/registry.py`
   - `mofu/backend.py`
   - any module whose first docstring/import line was corrupted.

4. Search for stale package imports:

   ```bash
   rg "mofu\.(config|registry|routing|fusion|api|providers|traces|exporters)\." .
   rg "from mofu\.(config|registry|routing|fusion|api|providers|traces|exporters)" .
   ```

5. Update imports to flat modules:
   - `from mofu.config import ...`
   - `from mofu.registry import ...`
   - `from mofu.routing import ...`
   - `from mofu.fusion import ...`
   - `from mofu.server import create_app`
   - `from mofu.backend import CompletionResult, LLMBackend, get_default_backend`
   - `from mofu.traces import Trace, TraceStore`

6. Run full tests:

   ```bash
   pytest
   ```

7. Smoke-test CLI surfaces touched by flattening:

   ```bash
   python -m mofu --help
   python -m mofu doctor
   python -m mofu models
   python -m mofu export generic-openai
   python -m mofu export openclaw
   python -m mofu export pi
   ```

8. Check docs and metadata:

   ```bash
   rg "mofu/config|mofu/registry|mofu/routing|mofu/fusion|mofu/api|mofu/providers|traces/|exporters/|registry/models.py|api/server.py" README.md CLAUDE.md pyproject.toml .
   ```

9. Only after tests and smoke checks pass, summarize the final simplification in a short, honest note:
   - flat 11-file MVP layout
   - no package-per-trivial-thing
   - behavior preserved
   - tests and CLI smoke checks passing
   - any remaining intentional abstractions and why they are load-bearing

10. Do not re-expand into subpackages unless there is a concrete, current maintainability need. The user’s explicit preference is to avoid over-engineered architecture and keep the MVP approachable.
