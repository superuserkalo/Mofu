from __future__ import annotations

from mofu.config import (
    FusionModelConfig,
    ModelCallConfig,
    MofuConfig,
    default_config,
    load_config,
    write_default_config,
)


def test_default_config_has_expected_models():
    cfg = default_config()
    names = cfg.model_names()
    for expected in (
        "mofu/fast",
        "mofu/fusion-coder",
        "mofu/fusion-architect",
        "mofu/fusion-budget",
    ):
        assert expected in names


def test_fusion_coder_shape():
    cfg = default_config()
    fc = cfg.models["mofu/fusion-coder"]
    assert isinstance(fc, FusionModelConfig)
    assert len(fc.panel) >= 2
    assert fc.judge == "judge:best"
    assert fc.synthesizer


def test_model_call_options_accept_nested_and_inline_forms():
    nested = ModelCallConfig.model_validate({
        "model": "opencode/kimi-k2.7-code",
        "options": {"temperature": 1.0, "thinking": "high"},
    })
    inline = ModelCallConfig.model_validate({
        "model": "opencode/deepseek-v4-pro",
        "temperature": 0.0,
        "reasoning_effort": "high",
    })

    assert nested.model == "opencode/kimi-k2.7-code"
    assert nested.options.to_kwargs() == {"temperature": 1.0, "thinking": "high"}
    assert inline.options.to_kwargs() == {
        "temperature": 0.0,
        "reasoning_effort": "high",
    }


def test_write_and_load_roundtrip(tmp_path):
    path = tmp_path / "config.yaml"
    written = write_default_config(path)
    assert written == path
    cfg = load_config(path)
    assert isinstance(cfg, MofuConfig)
    assert cfg.server.api_key == "mofu-local"
    assert "frontier_coder" in cfg.channels


def test_missing_config_raises(tmp_path):
    import pytest

    from mofu.config import ConfigError

    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")
