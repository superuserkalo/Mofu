from __future__ import annotations

from fastapi.testclient import TestClient

from mofu.config import MofuConfig
from mofu.server import create_app
from mofu.traces import TraceStore
from tests.conftest import TEST_CONFIG_DICT
from tests.conftest import FakeBackend

AUTH = {"Authorization": "Bearer mofu-local"}


def make_client(test_config, backend=None, trace_store=False) -> TestClient:
    app = create_app(test_config, backend=backend or FakeBackend(), trace_store=trace_store)
    return TestClient(app)


def test_health(test_config):
    client = make_client(test_config)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "mofu/fusion" in body["models"]


def test_models_requires_auth(test_config):
    client = make_client(test_config)
    assert client.get("/v1/models").status_code == 401
    resp = client.get("/v1/models", headers=AUTH)
    assert resp.status_code == 200
    ids = [m["id"] for m in resp.json()["data"]]
    assert "mofu/fast" in ids and "mofu/fusion" in ids


def test_bad_api_key_rejected(test_config):
    client = make_client(test_config)
    resp = client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
    assert resp.status_code == 401


def test_direct_chat_completion(test_config):
    client = make_client(test_config)
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fast", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "mofu/fast"
    assert body["choices"][0]["message"]["content"].startswith("DIRECT")


def test_direct_chat_completion_uses_configured_options(test_config):
    cfg_dict = {**TEST_CONFIG_DICT}
    cfg_dict["models"] = {**cfg_dict["models"]}
    cfg_dict["models"]["mofu/direct-options"] = {
        "type": "direct",
        "model": "test/beta",
        "options": {
            "temperature": 0.0,
            "reasoning_effort": "high",
            "timeout": 12,
        },
    }
    backend = FakeBackend()
    client = make_client(MofuConfig.model_validate(cfg_dict), backend=backend)
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/direct-options", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert resp.status_code == 200
    kwargs = backend.seen_kwargs[0]
    assert kwargs["temperature"] == 0.0
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["timeout"] == 12


READ_CALL = [{
    "id": "call_1", "type": "function",
    "function": {"name": "read_file", "arguments": '{"path": "main.py"}'},
}]


def test_direct_chat_completion_passes_tool_calls(test_config):
    backend = FakeBackend()

    async def complete(model, messages, **kwargs):
        from mofu.backend import CompletionResult
        return CompletionResult(content="", model=model, finish_reason="tool_calls",
                                tool_calls=READ_CALL)

    backend.complete = complete  # type: ignore[method-assign]
    client = make_client(test_config, backend=backend)
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fast", "messages": [{"role": "user", "content": "read main.py"}],
              "tools": [{"type": "function", "function": {"name": "read_file"}}]},
    )
    assert resp.status_code == 200
    msg = resp.json()["choices"][0]["message"]
    assert msg["content"] is None
    assert msg["tool_calls"] == READ_CALL
    assert resp.json()["choices"][0]["finish_reason"] == "tool_calls"


def test_fusion_chat_completion(test_config):
    client = make_client(test_config)
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": [{"role": "user", "content": "dedupe a list"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["message"]["content"].startswith("FINAL")
    assert body["mofu"]["mode"] == "fusion"
    assert len(body["mofu"]["panel_models"]) == 3


def test_fusion_endpoint(test_config):
    client = make_client(test_config)
    resp = client.post(
        "/v1/fusion",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": [{"role": "user", "content": "x"}]},
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"].startswith("FINAL")


def test_fusion_endpoint_rejects_direct_model(test_config):
    client = make_client(test_config)
    resp = client.post(
        "/v1/fusion",
        headers=AUTH,
        json={"model": "mofu/fast", "messages": [{"role": "user", "content": "x"}]},
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "not_a_fusion_model"


def test_streaming_direct(test_config):
    client = make_client(test_config)
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fast", "messages": [{"role": "user", "content": "hi"}], "stream": True},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert "chat.completion.chunk" in resp.text
    assert "[DONE]" in resp.text


def test_streaming_fusion(test_config):
    client = make_client(test_config)
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": [{"role": "user", "content": "x"}], "stream": True},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert "FINAL" in resp.text
    assert "[DONE]" in resp.text


def test_streaming_fusion_all_panel_fail_is_clean_error(test_config):
    # All panel models fail -> the error must land as a 502 JSON, NOT a broken
    # 200 SSE stream (prepare_fusion runs before the streaming response starts).
    client = make_client(test_config, backend=FakeBackend(fail_stage="panel"))
    resp = client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": [{"role": "user", "content": "x"}], "stream": True},
    )
    assert resp.status_code == 502
    assert resp.json()["error"]["code"] == "all_panel_failed"


def test_trace_written(test_config, tmp_path):
    store = TraceStore(tmp_path / "traces.sqlite")
    client = make_client(test_config, trace_store=store)
    client.post(
        "/v1/chat/completions",
        headers=AUTH,
        json={"model": "mofu/fusion", "messages": [{"role": "user", "content": "x"}]},
    )
    traces = store.recent()
    assert len(traces) == 1
    assert traces[0]["mode"] == "fusion"
    assert traces[0]["virtual_model"] == "mofu/fusion"
