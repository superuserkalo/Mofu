"""Local environment loading for provider keys and config overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from dotenv import find_dotenv, load_dotenv


_LOADED_PATHS: set[Path] = set()


def _resolve(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


def _default_env_paths() -> list[Path]:
    paths: list[Path] = []
    cwd_env = find_dotenv(usecwd=True)
    if cwd_env:
        paths.append(Path(cwd_env))
    paths.append(Path.home() / ".mofu" / ".env")

    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = _resolve(path.expanduser())
        if resolved not in seen:
            seen.add(resolved)
            deduped.append(path)
    return deduped


def load_env(paths: Iterable[str | Path] | None = None) -> list[Path]:
    """Load local .env files once, without overriding real shell environment."""
    loaded: list[Path] = []
    for raw in paths or _default_env_paths():
        path = Path(raw).expanduser()
        resolved = _resolve(path)
        if resolved in _LOADED_PATHS or not path.exists():
            continue
        load_dotenv(path, override=False)
        _LOADED_PATHS.add(resolved)
        loaded.append(path)
    return loaded
