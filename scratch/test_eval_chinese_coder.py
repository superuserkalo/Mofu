"""Head-to-head eval: opencode/glm-5.2 (direct) vs mofu/chinese-coder-pro (fusion).

Requires OPENCODE_API_KEY and explicit opt-in. This is a manual experiment, not
a CI unit test (it lives in scratch/, outside the pytest testpaths). Run with:
    MOFU_RUN_LIVE_EVAL=1 uv run pytest scratch/test_eval_chinese_coder.py -v -s

Skips automatically unless live evals are explicitly enabled.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable

import pytest

from mofu.backend import LiteLLMBackend
from mofu.env import load_env

# Load .env early so the key is available at import time
load_env()
_OPENCODE_KEY = os.environ.get("OPENCODE_API_KEY") or os.environ.get("OPENCODE_GO_API_KEY")
_RUN_LIVE_EVAL = os.environ.get("MOFU_RUN_LIVE_EVAL") == "1"
pytestmark = pytest.mark.skipif(
    not (_OPENCODE_KEY and _RUN_LIVE_EVAL),
    reason="set OPENCODE_API_KEY and MOFU_RUN_LIVE_EVAL=1 to run live eval",
)
from mofu.config import load_config
from mofu.fusion import run_fusion
from mofu.registry import Registry
from mofu.routing import HealthTracker, Resolver


@pytest.fixture(scope="module")
def backend() -> LiteLLMBackend:
    return LiteLLMBackend()


@pytest.fixture(scope="module")
def resolver(backend) -> Resolver:
    config = load_config()
    registry = Registry(config.registry.aliases)
    health = HealthTracker()
    return Resolver(config, backend, registry=registry, health=health)


def _has_any(text: str, keywords: list[str]) -> bool:
    low = text.lower()
    return any(kw in low for kw in keywords)


def _grade(func: Callable[[str], float], response: str) -> float:
    try:
        return max(0.0, min(1.0, func(response)))
    except Exception:
        return 0.0


@dataclass
class EvalCase:
    name: str
    category: str
    messages: list[dict]
    grade: Callable[[str], float]


def _g_two_sum(r: str) -> float:
    if _has_any(r, ["hash", "dict", "map", "enumerate"]):
        return 1.0
    if "for" in r:
        return 0.5
    return 0.2


def _g_fibonacci(r: str) -> float:
    if _has_any(r, ["memo", "cache", "@lru", "dp", "lru_cache"]):
        return 1.0
    if "def fib" in r:
        return 0.6
    return 0.2


def _g_merge_sorted(r: str) -> float:
    if _has_any(r, ["while", "left", "right"]) and _has_any(r, ["append", "<"]):
        return 1.0
    if "merge" in r or "sorted" in r:
        return 0.5
    return 0.2


def _g_lru_cache(r: str) -> float:
    if _has_any(r, ["ordereddict", "doubly", "linked", "hashmap", "deque"]):
        return 1.0
    if "class" in r and _has_any(r, ["get", "put", "__init__"]):
        return 0.7
    return 0.3


def _g_quadratic(r: str) -> float:
    if _has_any(r, ["discriminant", "b**2", "sqrt", "math.sqrt"]):
        return 1.0
    if "quadratic" in r:
        return 0.5
    return 0.2


def _g_gcd(r: str) -> float:
    if _has_any(r, ["euclid", "%", "modulo", "while b"]):
        return 1.0
    if "def gcd" in r:
        return 0.5
    return 0.2


def _g_sieve(r: str) -> float:
    if _has_any(r, ["sieve", "eratosthenes", "mark"]):
        return 1.0
    if "prime" in r:
        return 0.4
    return 0.2


def _g_file_edit(r: str) -> float:
    if _has_any(r, ["tool_call", "write_file", "function", "edit_file"]):
        return 1.0
    if _has_any(r, ["file", "open(", "with open"]):
        return 0.6
    return 0.2


def _g_bash_command(r: str) -> float:
    if _has_any(r, ["subprocess", "os.system", "shell=True", "run("]):
        return 1.0
    if _has_any(r, ["bash", "command", "exec"]):
        return 0.5
    return 0.2


PROMPTS: list[EvalCase] = [
    EvalCase(
        name="two_sum",
        category="coding",
        messages=[{"role": "user", "content": (
            "Write a Python function `two_sum(nums: list[int], target: int) -> tuple[int, int]` "
            "that returns the indices of two numbers in `nums` that add up to `target`. "
            "Use optimal time complexity. Include type hints and a brief docstring."
        )}],
        grade=_g_two_sum,
    ),
    EvalCase(
        name="fibonacci_memo",
        category="coding",
        messages=[{"role": "user", "content": (
            "Write a Python function `fib(n: int) -> int` that returns the nth Fibonacci number. "
            "Must handle n=0 and n=1. Use memoization or dynamic programming for efficiency. "
            "Include type hints."
        )}],
        grade=_g_fibonacci,
    ),
    EvalCase(
        name="merge_sorted_lists",
        category="coding",
        messages=[{"role": "user", "content": (
            "Write a Python function `merge_sorted(a: list[int], b: list[int]) -> list[int]` "
            "that merges two sorted lists into one sorted list in O(n+m) time. "
            "Do not use Python's built-in sorted(). Include type hints."
        )}],
        grade=_g_merge_sorted,
    ),
    EvalCase(
        name="lru_cache",
        category="coding",
        messages=[{"role": "user", "content": (
            "Implement an LRU Cache class in Python with `get(key) -> int` and `put(key, value) -> None` "
            "methods, both O(1). Capacity is set at construction time. Include type hints."
        )}],
        grade=_g_lru_cache,
    ),
    EvalCase(
        name="quadratic_solver",
        category="math",
        messages=[{"role": "user", "content": (
            "Write a Python function `solve_quadratic(a: float, b: float, c: float) -> list[float]` "
            "that returns all real roots of ax^2 + bx + c = 0. "
            "Handle edge cases: a=0 (linear), negative discriminant (empty list), "
            "zero discriminant (one root). Include type hints."
        )}],
        grade=_g_quadratic,
    ),
    EvalCase(
        name="gcd",
        category="math",
        messages=[{"role": "user", "content": (
            "Write a Python function `gcd(a: int, b: int) -> int` using the Euclidean algorithm. "
            "Handle negative inputs. Include type hints."
        )}],
        grade=_g_gcd,
    ),
    EvalCase(
        name="sieve_of_eratosthenes",
        category="math",
        messages=[{"role": "user", "content": (
            "Write a Python function `primes_up_to(n: int) -> list[int]` that returns all primes "
            "up to n using the Sieve of Eratosthenes. Include type hints."
        )}],
        grade=_g_sieve,
    ),
    EvalCase(
        name="agentic_file_edit",
        category="agentic",
        messages=[
            {"role": "system", "content": (
                "You are an AI coding agent. You have tools available: "
                "read_file(path), write_file(path, content), edit_file(path, old, new), "
                "run_bash(command). When you need to modify a file, emit a tool call."
            )},
            {"role": "user", "content": (
                "I have a file `config.json` with `{\"debug\": false}`. "
                "Change debug to true and add a new key `version` with value `2`."
            )},
        ],
        grade=_g_file_edit,
    ),
    EvalCase(
        name="agentic_bash",
        category="agentic",
        messages=[
            {"role": "system", "content": (
                "You are an AI coding agent. You have tools available: "
                "read_file(path), write_file(path, content), run_bash(command). "
                "Use bash when you need to run system commands."
            )},
            {"role": "user", "content": (
                "List all Python files in the current directory and count them. "
                "Show me the command you would run and the expected output format."
            )},
        ],
        grade=_g_bash_command,
    ),
]


@dataclass
class EvalResult:
    model: str
    case: str
    category: str
    score: float
    latency_ms: int
    tokens: int
    content_preview: str = ""


async def _run_direct(backend: LiteLLMBackend, case: EvalCase) -> EvalResult:
    start = time.perf_counter()
    result = await backend.complete(
        "opencode/glm-5.2", case.messages, max_tokens=2048, temperature=0.2, timeout=120,
    )
    ms = int((time.perf_counter() - start) * 1000)
    content = result.content or ""
    tokens = result.usage.get("total_tokens", 0)
    score = _grade(case.grade, content)
    return EvalResult(
        model="glm-5.2 (direct)", case=case.name, category=case.category,
        score=score, latency_ms=ms, tokens=tokens,
        content_preview=content[:120].replace("\n", " "),
    )


async def _run_fusion(
    backend: LiteLLMBackend, resolver: Resolver, case: EvalCase,
) -> EvalResult:
    plan = resolver.resolve("mofu/chinese-coder-pro")
    start = time.perf_counter()
    result = await run_fusion(backend, plan, case.messages, temperature=0.2)
    ms = int((time.perf_counter() - start) * 1000)
    content = result.content or ""
    tokens = result.usage.get("total_tokens", 0)
    score = _grade(case.grade, content)
    return EvalResult(
        model="chinese-coder-pro (fusion)", case=case.name, category=case.category,
        score=score, latency_ms=ms, tokens=tokens,
        content_preview=content[:120].replace("\n", " "),
    )


@pytest.mark.asyncio
async def test_eval_head_to_head(backend, resolver):
    """Run every eval prompt through both models and print a comparison table."""
    direct_results: list[EvalResult] = []
    fusion_results: list[EvalResult] = []

    for case in PROMPTS:
        dr = await _run_direct(backend, case)
        direct_results.append(dr)
        print(f"\n  [{dr.model}] {dr.case}: {dr.score:.1f} ({dr.latency_ms}ms)")

        fr = await _run_fusion(backend, resolver, case)
        fusion_results.append(fr)
        print(f"  [{fr.model}] {fr.case}: {fr.score:.1f} ({fr.latency_ms}ms)")

    print("\n" + "=" * 90)
    print(f"{'Case':<25} {'Direct':>10} {'Fusion':>10} {'Delta':>10} {'Direct ms':>10} {'Fusion ms':>10}")
    print("-" * 90)

    totals: dict[str, dict] = {}
    for d, f in zip(direct_results, fusion_results):
        cat = d.category
        totals.setdefault(cat, {"d_score": 0, "f_score": 0, "d_ms": 0, "f_ms": 0, "n": 0})
        totals[cat]["d_score"] += d.score
        totals[cat]["f_score"] += f.score
        totals[cat]["d_ms"] += d.latency_ms
        totals[cat]["f_ms"] += f.latency_ms
        totals[cat]["n"] += 1

        delta = f.score - d.score
        sign = "+" if delta >= 0 else ""
        print(
            f"{d.case:<25} {d.score:>10.2f} {f.score:>10.2f} "
            f"{sign}{delta:>9.2f} {d.latency_ms:>9}ms {f.latency_ms:>9}ms"
        )

    print("-" * 90)
    for cat in ("coding", "math", "agentic"):
        if cat not in totals:
            continue
        t = totals[cat]
        avg_d = t["d_score"] / t["n"]
        avg_f = t["f_score"] / t["n"]
        avg_d_ms = t["d_ms"] // t["n"]
        avg_f_ms = t["f_ms"] // t["n"]
        delta = avg_f - avg_d
        sign = "+" if delta >= 0 else ""
        print(
            f"[{cat:>8}]  avg score: {avg_d:.2f} vs {avg_f:.2f}  "
            f"(Delta {sign}{delta:.2f})  latency: {avg_d_ms}ms vs {avg_f_ms}ms"
        )

    all_d = sum(r.score for r in direct_results)
    all_f = sum(r.score for r in fusion_results)
    n = len(direct_results)
    print("-" * 90)
    print(
        f"[  total]  avg score: {all_d / n:.2f} vs {all_f / n:.2f}  "
        f"(Delta {(all_f - all_d) / n:+.2f})  "
        f"latency: {sum(r.latency_ms for r in direct_results) // n}ms vs "
        f"{sum(r.latency_ms for r in fusion_results) // n}ms"
    )
    print("=" * 90)

    avg_direct = all_d / n
    avg_fusion = all_f / n
    assert avg_fusion >= avg_direct - 0.15, (
        f"Fusion avg score ({avg_fusion:.2f}) is more than 0.15 below direct ({avg_direct:.2f})"
    )
