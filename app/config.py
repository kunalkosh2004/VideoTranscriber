"""Application configuration and environment handling.

Loads environment variables from ``.env``, validates required credentials and
exposes them through an immutable :class:`Settings` object.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ENV_FILE = PROJECT_ROOT / ".env"


class ConfigurationError(RuntimeError):
    """Raised when the application cannot be configured from the environment."""


def _env_int(name: str, default: int) -> int:
    """Parse an integer environment variable, falling back to ``default``."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"Environment variable {name!r} must be an integer, got {raw!r}."
        ) from exc


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime configuration for the transcriber.

    Attributes:
        gemini_api_key: API key used to authenticate with the Gemini API.
        gemini_model: Name of the Gemini model that performs transcription.
        max_retries: Number of attempts made before a request is given up.
        file_wait_timeout_seconds: Max seconds to wait for an uploaded file to
            become ready for inference.
        file_poll_interval_seconds: Seconds between file readiness polls.
        temperature: Sampling temperature used for generation.
        sample_rate: Audio sample rate (Hz) used when extracting WAV audio.
        log_level: Root logging level (e.g. ``INFO``, ``DEBUG``).
    """

    gemini_api_key: str
    gemini_model: str = "gemini-2.5-flash"
    max_retries: int = 3
    file_wait_timeout_seconds: int = 180
    file_poll_interval_seconds: int = 3
    temperature: float = 0.2
    sample_rate: int = 16000
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env_file: Path | str | None = None) -> "Settings":
        """Build a :class:`Settings` from the process environment.

        The ``.env`` file at the project root (or the path given in
        ``env_file``) is loaded first, if it exists. The ``GEMINI_API_KEY``
        variable is mandatory; a missing or empty value raises
        :class:`ConfigurationError`.

        Raises:
            ConfigurationError: If ``GEMINI_API_KEY`` is unset or empty, or if
                any integer-typed variable cannot be parsed.
        """
        dotenv_path = Path(env_file) if env_file is not None else ENV_FILE
        load_dotenv(dotenv_path)

        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY is not set. Create a .env file at "
                f"{ENV_FILE} or export GEMINI_API_KEY in your shell. "
                "Get a key from https://aistudio.google.com/app/apikey."
            )

        return cls(
            gemini_api_key=api_key,
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
            max_retries=_env_int("GEMINI_MAX_RETRIES", 3),
            file_wait_timeout_seconds=_env_int("GEMINI_FILE_WAIT_TIMEOUT", 180),
            file_poll_interval_seconds=_env_int("GEMINI_FILE_POLL_INTERVAL", 3),
            temperature=float(os.getenv("GEMINI_TEMPERATURE", "0.2")),
            sample_rate=_env_int("AUDIO_SAMPLE_RATE", 16000),
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        )
