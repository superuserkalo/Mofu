from __future__ import annotations

import os

import mofu.env as env_module
from mofu.env import load_env


def test_load_env_reads_explicit_file(monkeypatch, tmp_path):
    env_module._LOADED_PATHS.clear()
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    path = tmp_path / ".env"
    path.write_text("OPENCODE_API_KEY=file-key\n", encoding="utf-8")

    loaded = load_env([path])

    assert loaded == [path]
    assert path.resolve() in env_module._LOADED_PATHS
    assert os.environ["OPENCODE_API_KEY"] == "file-key"
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)


def test_load_env_does_not_override_shell_env(monkeypatch, tmp_path):
    env_module._LOADED_PATHS.clear()
    monkeypatch.setenv("OPENCODE_API_KEY", "shell-key")
    path = tmp_path / ".env"
    path.write_text("OPENCODE_API_KEY=file-key\n", encoding="utf-8")

    load_env([path])

    assert os.environ["OPENCODE_API_KEY"] == "shell-key"
