"""Prompt construction for panel, judge, and synthesis stages."""

from __future__ import annotations

from mofu.fusion.schemas import JUDGE_JSON_SCHEMA

PANEL_SYSTEM = (
    "You are one of several expert models independently solving the same task. "
    "Solve the user's request directly and completely on your own. Be explicit "
    "about your assumptions, edge cases, risks, and anything you are uncertain "
    "about. For coding tasks, give practical, working implementation details and "
    "real code. Do not mention that you are part of a panel."
)

JUDGE_SYSTEM = (
    "You are a meticulous technical judge. You are given a task and several "
    "candidate answers from different AI models. Compare them carefully. "
    "Identify points of consensus, genuine contradictions, unique insights, "
    "blind spots, and risks. Pay special attention to subtle correctness bugs "
    "and security issues. Do NOT write the final user-facing answer.\n\n"
    "Respond with ONLY a single JSON object, no prose, matching this schema:\n"
    f"{JUDGE_JSON_SCHEMA}"
)

SYNTH_SYSTEM = (
    "You are the final author. Using the user's original request, the candidate "
    "answers, and the judge's analysis, write the single best final answer. "
    "Prioritize correctness and practicality. Resolve contradictions sensibly, "
    "incorporate the strongest unique insights, and avoid the noted blind spots "
    "and risks. Do not mention the panel, the judge, or that multiple models "
    "were involved unless the user explicitly asked."
)


def render_conversation(messages: list[dict]) -> str:
    """Render the OpenAI messages list into plain text for judge/synth context."""
    lines: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).upper()
        content = msg.get("content") or ""  # None (e.g. tool-call turns) -> ""
        if isinstance(content, list):  # multimodal content parts -> text only
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        lines.append(f"[{role}]\n{content}")
    return "\n\n".join(lines)


def build_panel_messages(messages: list[dict]) -> list[dict]:
    return [{"role": "system", "content": PANEL_SYSTEM}, *messages]


def _format_candidates(candidates: list[tuple[str, str]]) -> str:
    blocks = []
    for label, content in candidates:
        blocks.append(f"=== {label} ===\n{content}")
    return "\n\n".join(blocks)


def build_judge_messages(
    task_text: str, candidates: list[tuple[str, str]]
) -> list[dict]:
    user = (
        "TASK:\n"
        f"{task_text}\n\n"
        "CANDIDATE ANSWERS:\n"
        f"{_format_candidates(candidates)}\n\n"
        "Compare the candidate answers and respond with ONLY the JSON object."
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user},
    ]


def build_synthesis_messages(
    task_text: str,
    candidates: list[tuple[str, str]],
    judge_text: str | None,
) -> list[dict]:
    parts = [
        "ORIGINAL REQUEST:",
        task_text,
        "",
        "CANDIDATE ANSWERS:",
        _format_candidates(candidates),
    ]
    if judge_text:
        parts += ["", "JUDGE ANALYSIS:", judge_text]
    parts += [
        "",
        "Write the best possible final answer to the original request now.",
    ]
    user = "\n".join(parts)
    return [
        {"role": "system", "content": SYNTH_SYSTEM},
        {"role": "user", "content": user},
    ]
