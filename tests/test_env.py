"""Tests for .env loading and model config helpers using temporary files and fake keys only."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag.env import (
    GROQ_KEY_PLACEHOLDER,
    ModelConfig,
    get_embed_model,
    get_groq_fallback_model,
    get_groq_model,
    get_groq_vision_model,
    get_optional_env,
    get_required_env,
    is_placeholder_or_empty_key,
    load_model_config,
    load_project_env,
    read_groq_api_key_from_env,
)
from rag.llm import default_api_key_provider


def _fake_key(suffix: str) -> str:
    """Build a synthetic test key without storing a literal provider prefix."""
    return "gs" + "k_" + suffix


def test_placeholder_and_empty_treated_as_no_key() -> None:
    assert is_placeholder_or_empty_key(None) is True
    assert is_placeholder_or_empty_key("") is True
    assert is_placeholder_or_empty_key("   ") is True
    assert is_placeholder_or_empty_key(GROQ_KEY_PLACEHOLDER) is True
    assert is_placeholder_or_empty_key(_fake_key("UNIT_TEST")) is False


def test_load_project_env_missing_file_returns_false(tmp_path: Path) -> None:
    assert load_project_env(tmp_path / "does_not_exist.env") is False


def test_load_env_reads_fake_key_from_temp_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    fake_key = _fake_key("FAKE_TEMP_KEY_FOR_UNIT_TEST")
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"GROQ_API_KEY=  {fake_key}  \n"
        "GROQ_MODEL=test-provider/test-text-model\n",
        encoding="utf-8",
    )
    assert load_project_env(env_file, override=True) is True
    assert read_groq_api_key_from_env() == fake_key
    assert get_groq_model() == "test-provider/test-text-model"


def test_load_env_respects_override_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", "existing-model")
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_MODEL=file-model\n", encoding="utf-8")

    assert load_project_env(env_file, override=False) is True
    assert get_groq_model() == "existing-model"

    assert load_project_env(env_file, override=True) is True
    assert get_groq_model() == "file-model"


def test_load_env_placeholder_falls_back_to_hidden_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(f"GROQ_API_KEY={GROQ_KEY_PLACEHOLDER}\n", encoding="utf-8")
    load_project_env(env_file, override=True)
    assert read_groq_api_key_from_env() is None

    prompted_key = _fake_key("FROM_HIDDEN_PROMPT")
    monkeypatch.setattr("rag.llm.load_project_env", lambda *a, **kw: False)
    monkeypatch.setattr("getpass.getpass", lambda prompt="": prompted_key)
    assert default_api_key_provider(allow_prompt=True) == prompted_key


def test_get_required_env_and_optional_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_REQ", raising=False)
    with pytest.raises(ValueError, match="TEST_REQ"):
        get_required_env("TEST_REQ")

    monkeypatch.setenv("TEST_REQ", "   ")
    with pytest.raises(ValueError, match="TEST_REQ"):
        get_required_env("TEST_REQ")

    monkeypatch.setenv("TEST_REQ", "  configured-value  ")
    assert get_required_env("TEST_REQ") == "configured-value"

    monkeypatch.delenv("TEST_OPT", raising=False)
    assert get_optional_env("TEST_OPT") is None

    monkeypatch.setenv("TEST_OPT", "   ")
    assert get_optional_env("TEST_OPT") is None

    monkeypatch.setenv("TEST_OPT", "  optional-value  ")
    assert get_optional_env("TEST_OPT") == "optional-value"


def test_model_helpers_have_no_hardcoded_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_VISION_MODEL", raising=False)
    monkeypatch.delenv("GROQ_FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("EMBED_MODEL", raising=False)

    with pytest.raises(ValueError, match="GROQ_MODEL"):
        get_groq_model()

    with pytest.raises(ValueError, match="GROQ_VISION_MODEL"):
        get_groq_vision_model()

    assert get_groq_fallback_model() is None
    assert get_embed_model() is None

    with pytest.raises(ValueError, match="GROQ_MODEL"):
        load_model_config()

    monkeypatch.setenv("GROQ_MODEL", "provider/text-model")
    with pytest.raises(ValueError, match="GROQ_VISION_MODEL"):
        load_model_config()


def test_load_model_config_returns_dataclass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GROQ_MODEL", "GROQ_VISION_MODEL", "GROQ_FALLBACK_MODEL", "EMBED_MODEL"):
        monkeypatch.delenv(name, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "GROQ_MODEL=provider/text-model\n"
        "GROQ_VISION_MODEL=provider/vision-model\n"
        "GROQ_FALLBACK_MODEL=provider/fallback-model\n"
        "EMBED_MODEL=provider/embed-model\n",
        encoding="utf-8",
    )
    assert load_project_env(env_file, override=True) is True

    cfg = load_model_config()
    assert isinstance(cfg, ModelConfig)
    assert cfg.groq_model == "provider/text-model"
    assert cfg.vision_model == "provider/vision-model"
    assert cfg.fallback_model == "provider/fallback-model"
    assert cfg.embed_model == "provider/embed-model"


def test_load_model_config_with_optional_fields_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_MODEL", "provider/text-model")
    monkeypatch.setenv("GROQ_VISION_MODEL", "provider/vision-model")
    monkeypatch.setenv("GROQ_FALLBACK_MODEL", "")
    monkeypatch.setenv("EMBED_MODEL", "   ")

    cfg = load_model_config()
    assert cfg == ModelConfig(
        groq_model="provider/text-model",
        vision_model="provider/vision-model",
        fallback_model=None,
        embed_model=None,
    )
