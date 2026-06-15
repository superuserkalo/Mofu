"""Load, locate, and write the Mofu config file."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from mofu.config.defaults import DEFAULT_CONFIG_YAML
from mofu.config.schema import MofuConfig


class ConfigError(Exception):
    """Raised for user-facing config problems (missing file, bad YAML)."""


def default_config_path() -> Path:
    """Return the config path, honoring ``MOFU_CONFIG`` if set."""
    override = os.environ.get("MOFU_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".mofu" / "config.yaml"


def config_exists(path: Path | None = None) -> bool:
    return (path or default_config_path()).exists()


def write_default_config(path: Path | None = None, *, overwrite: bool = False) -> Path:
    """Write the default config to ``path``. Returns the path written."""
    target = path or default_config_path()
    if target.exists() and not overwrite:
        raise ConfigError(f"Config already exists at {target} (use --force to overwrite)")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(DEFAULT_CONFIG_YAML, encoding="utf-8")
    return target


def default_config() -> MofuConfig:
    """The in-memory default config (no file required)."""
    data = yaml.safe_load(DEFAULT_CONFIG_YAML) or {}
    return MofuConfig.model_validate(data)


def load_config(path: Path | None = None) -> MofuConfig:
    """Load and validate the config file.

    Raises :class:`ConfigError` with an actionable message if the file is
    missing or invalid.
    """
    target = path or default_config_path()
    if not target.exists():
        raise ConfigError(
            f"No config found at {target}. Run `mofu init` to create one."
        )
    try:
        raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"Could not parse {target}: {exc}") from exc
    try:
        return MofuConfig.model_validate(raw)
    except Exception as exc:  # pydantic ValidationError -> friendly
        raise ConfigError(f"Invalid config at {target}:\n{exc}") from exc
