"""Serialisation of :class:`Transcript` models to JSON files."""

from __future__ import annotations

from pathlib import Path

from app.models import Transcript
from app.utils import get_logger, write_json

logger = get_logger(__name__)


def export_transcript(
    transcript: Transcript,
    output_path: Path | str,
    *,
    indent: int = 2,
) -> Path:
    """Write a :class:`Transcript` to disk as pretty, UTF-8 JSON.

    The JSON document contains the top-level ``language``, ``duration`` and
    ``segments`` keys and is directly consumable by MotionCaption.

    Args:
        transcript: The validated transcript to export.
        output_path: Destination JSON file path. Parent directories are
            created automatically.
        indent: Number of spaces used for JSON indentation.

    Returns:
        The resolved path of the written file.
    """
    destination = Path(output_path).resolve()
    write_json(destination, transcript.to_json_dict(), indent=indent)
    logger.info(
        "Exported transcript -> %s (%d segments, %.1fs).",
        destination,
        len(transcript.segments),
        transcript.duration,
    )
    return destination
