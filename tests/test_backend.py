from __future__ import annotations

from types import SimpleNamespace

import pytest

import mofu.backend as backend_module
import mofu.env as env_module
from mofu.backend import (
    OPENCODE_DEFAULT_API_BASE,
    OPENCODE_DEFAULT_MESSAGES_API_BASE,
    LiteLLMBackend,
)


def _clear_opencode_env(monkeypatch):
    for name in (
        "OPENCODE_API_KEY",
        "OPENCODE_GO_API_KEY",
        "OPENCODE_API_BASE",
        "OPENCODE_BASE_URL",
        "OPENCODE_GO_API_BASE",
    ):
        monkeypatch.delenv(name, raising=False)


def _disable_dotenv(monkeypatch):
    monkeypatch.setattr(backend_module, "load_env", lambda: [])


def test_opencode_keys_present_requires_key(monkeypatch, tmp_path):
    _disable_dotenv(monkeypatch)
    _clear_opencode_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        LiteLLMBackend,
        "_opencode_env",
        lambda _self: (None, OPENCODE_DEFAULT_API_BASE),
    )
    backend = LiteLLMBackend()

    assert backend.keys_present("opencode/deepseek-v4-pro") is False

    monkeypatch.setattr(
        LiteLLMBackend,
        "_opencode_env",
        lambda _self: ("test-key", OPENCODE_DEFAULT_API_BASE),
    )
    backend._env_cache.clear()
    assert backend.keys_present("opencode/deepseek-v4-pro") is True


def test_opencode_keys_present_reads_dotenv(monkeypatch, tmp_path):
    _clear_opencode_env(monkeypatch)
    env_module._LOADED_PATHS.clear()
    (tmp_path / ".env").write_text(
        "OPENCODE_API_KEY=file-key\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    backend = LiteLLMBackend()

    assert backend.keys_present("opencode/deepseek-v4-pro") is True
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)


async def test_opencode_complete_uses_openai_compatible_call(monkeypatch, tmp_path):
    _disable_dotenv(monkeypatch)
    _clear_opencode_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")

    backend = LiteLLMBackend()
    captured = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        message = SimpleNamespace(content="hello from opencode")
        choice = SimpleNamespace(message=message, finish_reason="stop")
        usage = SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3)
        return SimpleNamespace(choices=[choice], usage=usage)

    monkeypatch.setattr(backend._litellm, "acompletion", fake_acompletion)

    result = await backend.complete(
        "opencode/kimi-k2.7-code",
        [{"role": "user", "content": "hi"}],
        max_tokens=10,
    )

    assert result.content == "hello from opencode"
    assert captured["model"] == "openai/kimi-k2.7-code"
    assert captured["api_key"] == "test-key"
    assert captured["api_base"] == OPENCODE_DEFAULT_API_BASE
    assert captured["max_tokens"] == 10


async def test_complete_extracts_tool_calls(monkeypatch, tmp_path):
    _disable_dotenv(monkeypatch)
    monkeypatch.chdir(tmp_path)

    backend = LiteLLMBackend()

    async def fake_acompletion(**kwargs):
        function = SimpleNamespace(name="read_file", arguments='{"path": "main.py"}')
        tc = SimpleNamespace(id="call_1", type="function", function=function)
        message = SimpleNamespace(content=None, tool_calls=[tc])
        choice = SimpleNamespace(message=message, finish_reason="tool_calls")
        usage = SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3)
        return SimpleNamespace(choices=[choice], usage=usage)

    monkeypatch.setattr(backend._litellm, "acompletion", fake_acompletion)

    result = await backend.complete(
        "openai/gpt-5.5", [{"role": "user", "content": "read main.py"}]
    )

    assert result.content == ""
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "main.py"}'},
        }
    ]


async def test_complete_no_tool_calls_is_none(monkeypatch, tmp_path):
    _disable_dotenv(monkeypatch)
    monkeypatch.chdir(tmp_path)

    backend = LiteLLMBackend()

    async def fake_acompletion(**kwargs):
        message = SimpleNamespace(content="just text")
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=None)

    monkeypatch.setattr(backend._litellm, "acompletion", fake_acompletion)

    result = await backend.complete("openai/gpt-5.5", [{"role": "user", "content": "hi"}])

    assert result.content == "just text"
    assert result.tool_calls is None


async def test_opencode_messages_model_uses_anthropic_compatible_call(monkeypatch, tmp_path):
    _disable_dotenv(monkeypatch)
    _clear_opencode_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")

    backend = LiteLLMBackend()
    captured = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        message = SimpleNamespace(content="hello from minimax")
        choice = SimpleNamespace(message=message, finish_reason="stop")
        usage = SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3)
        return SimpleNamespace(choices=[choice], usage=usage)

    monkeypatch.setattr(backend._litellm, "acompletion", fake_acompletion)

    result = await backend.complete(
        "opencode/minimax-m3",
        [{"role": "user", "content": "hi"}],
        max_tokens=10,
    )

    assert result.content == "hello from minimax"
    assert captured["model"] == "anthropic/minimax-m3"
    assert captured["api_key"] == "test-key"
    assert captured["api_base"] == OPENCODE_DEFAULT_MESSAGES_API_BASE


async def test_prompt_caching_injects_cache_control_for_messages_model(monkeypatch, tmp_path):
    _disable_dotenv(monkeypatch)
    _clear_opencode_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENCODE_API_KEY", "test-key")

    backend = LiteLLMBackend(prompt_caching=True)
    captured = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        message = SimpleNamespace(content="ok")
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=None)

    monkeypatch.setattr(backend._litellm, "acompletion", fake_acompletion)

    await backend.complete(
        "opencode/minimax-m3",
        [{"role": "system", "content": "big prefix"}, {"role": "user", "content": "hi"}],
    )

    system_message = captured["messages"][0]
    assert isinstance(system_message["content"], list)
    assert system_message["content"][-1]["cache_control"] == {"type": "ephemeral"}


async def test_backend_forwards_provider_specific_options(monkeypatch, tmp_path):
    _disable_dotenv(monkeypatch)
    monkeypatch.chdir(tmp_path)

    backend = LiteLLMBackend()
    captured = {}

    async def fake_acompletion(**kwargs):
        captured.update(kwargs)
        message = SimpleNamespace(content="ok")
        choice = SimpleNamespace(message=message, finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=None)

    monkeypatch.setattr(backend._litellm, "acompletion", fake_acompletion)

    await backend.complete(
        "openai/gpt-5.5",
        [{"role": "user", "content": "hi"}],
        reasoning_effort="high",
        thinking="max",
        extra_provider_flag=True,
    )

    assert captured["reasoning_effort"] == "high"
    assert captured["thinking"] == "max"
    assert captured["extra_provider_flag"] is True


async def test_opencode_complete_errors_without_env(monkeypatch, tmp_path):
    _disable_dotenv(monkeypatch)
    _clear_opencode_env(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        LiteLLMBackend,
        "_opencode_env",
        lambda _self: (None, OPENCODE_DEFAULT_API_BASE),
    )
    backend = LiteLLMBackend()

    with pytest.raises(RuntimeError, match="OPENCODE_API_KEY"):
        await backend.complete("opencode/deepseek-v4-pro", [{"role": "user", "content": "hi"}])
