"""Environment loading and model configuration helpers without exposing secret values."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_ENV_PATH = Path(".env")
GROQ_KEY_PLACEHOLDER = "PASTE_YOUR_GROQ_KEY_HERE"


@dataclass(frozen=True)
class ModelConfig:
    """Model identifiers loaded strictly from environment configuration."""

    groq_model: str
    vision_model: str
    fallback_model: str | None = None
    embed_model: str | None = None


def load_project_env(env_path: Path = DEFAULT_ENV_PATH, override: bool = False) -> bool:
    """Load variables from `.env` if it exists. Never prints or logs values."""
    if not env_path.exists():
        return False
    return bool(load_dotenv(dotenv_path=env_path, override=override))


def is_placeholder_or_empty_key(value: str | None) -> bool:
    """Return True if an API key value is missing, blank, or still the template placeholder."""
    if value is None:
        return True
    cleaned = value.strip()
    return not cleaned or cleaned == GROQ_KEY_PLACEHOLDER


def read_groq_api_key_from_env() -> str | None:
    """Return GROQ_API_KEY from the process environment, or None if unset/placeholder."""
    raw = os.environ.get("GROQ_API_KEY")
    if is_placeholder_or_empty_key(raw):
        return None
    return raw.strip()


def get_required_env(name: str) -> str:
    """Return a required non-empty environment variable, or raise ValueError."""
    raw = os.environ.get(name)
    cleaned = raw.strip() if raw is not None else ""
    if not cleaned:
        raise ValueError(
            f"Missing required environment variable '{name}'. "
            f"Set '{name}' in your .env file or process environment."
        )
    return cleaned


def get_optional_env(name: str) -> str | None:
    """Return an optional environment variable, or None if missing or blank."""
    raw = os.environ.get(name)
    if raw is None:
        return None
    cleaned = raw.strip()
    return cleaned or None


def get_groq_model() -> str:
    """Return the required primary Groq text model ID from GROQ_MODEL."""
    return get_required_env("GROQ_MODEL")


def get_groq_vision_model() -> str:
    """Return the required Groq vision model ID from GROQ_VISION_MODEL."""
    return get_required_env("GROQ_VISION_MODEL")


def get_groq_fallback_model() -> str | None:
    """Return the optional fallback Groq model ID from GROQ_FALLBACK_MODEL."""
    return get_optional_env("GROQ_FALLBACK_MODEL")


def get_embed_model() -> str | None:
    """Return the optional local embedding model ID from EMBED_MODEL."""
    return get_optional_env("EMBED_MODEL")


def load_model_config() -> ModelConfig:
    """Load and validate model configuration from the process environment."""
    return ModelConfig(
        groq_model=get_groq_model(),
        vision_model=get_groq_vision_model(),
        fallback_model=get_groq_fallback_model(),
        embed_model=get_embed_model(),
    )
