"""Shared utilities: logging, filesystem helpers and JSON parsing.

These helpers are intentionally small and framework-agnostic so they can be
reused by every module in the package.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from rich.logging import RichHandler

_LOG_LEVELS = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
}

_INITIALIZED_LOGGERS: set[str] = set()

_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|```\s*$", re.MULTILINE)


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Return a logger configured with a single Rich handler.

    Every logger is attached to exactly one handler, so importing a module
    multiple times never produces duplicated log output.

    Args:
        name: Logger name, conventionally the fully qualified module name.
        level: Logging level name (``DEBUG``, ``INFO``, ``WARNING``, ...).

    Returns:
        A ready-to-use :class:`logging.Logger`.
    """
    logger = logging.getLogger(name)
    if name not in _INITIALIZED_LOGGERS:
        handler = RichHandler(
            level=logging.DEBUG,
            rich_tracebacks=True,
            show_time=False,
            show_path=False,
            markup=True,
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(_LOG_LEVELS.get(level.upper(), logging.INFO))
        logger.propagate = False
        _INITIALIZED_LOGGERS.add(name)
    else:
        logger.setLevel(_LOG_LEVELS.get(level.upper(), logging.INFO))
    return logger


def configure_logging(level: str = "INFO") -> None:
    """Set the logging level on all loggers created by this package."""
    numeric = _LOG_LEVELS.get(level.upper(), logging.INFO)
    for name in list(_INITIALIZED_LOGGERS):
        logging.getLogger(name).setLevel(numeric)


def ensure_directory(path: Path) -> Path:
    """Create ``path`` (and any parents) if it does not already exist.

    Args:
        path: Directory to create.

    Returns:
        The same ``path`` so calls can be chained.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data: Any, *, indent: int = 2) -> Path:
    """Atomically write ``data`` as pretty, UTF-8 JSON to ``path``.

    The payload is first written to a temporary sibling file and then moved
    into place, so a crash never leaves a truncated JSON file behind.

    Args:
        path: Destination file path. Parent directories are created as needed.
        data: JSON-serialisable object.
        indent: Number of spaces used for JSON indentation.

    Returns:
        The destination ``path``.
    """
    ensure_directory(path.parent)
    text = json.dumps(data, ensure_ascii=False, indent=indent) + "\n"
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)
    return path


def read_json(path: Path) -> Any:
    """Read and deserialise a UTF-8 JSON file.

    Args:
        path: Path of the JSON file to read.

    Returns:
        The deserialised Python object.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        json.JSONDecodeError: If the file content is not valid JSON.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def extract_json(text: str) -> Any:
    """Extract and parse the first JSON object contained in ``text``.

    Tolerates common model quirks such as markdown code fences and prose
    wrapped around the JSON payload. The text between the first ``{`` and the
    final ``}`` is parsed.

    Args:
        text: Raw text returned by a model.

    Returns:
        The parsed JSON object.

    Raises:
        ValueError: If no complete JSON object can be located or parsed.
    """
    if not text:
        raise ValueError("Cannot parse JSON from an empty response.")
    cleaned = _FENCE_PATTERN.sub("", text).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(
            "No JSON object found in model response. "
            f"Response started with: {cleaned[:120]!r}"
        )
    candidate = cleaned[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Model returned invalid JSON (at char {exc.pos}): "
            f"{candidate[:200]!r}"
        ) from exc
