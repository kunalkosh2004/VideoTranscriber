"""Command-line entry point for VideoTranscriber.

Usage:
    python main.py [video] [-o OUTPUT] [--language-hint CODE] [--keep-audio]

Python API:
    from app.transcriber import VideoTranscriber

    transcriber = VideoTranscriber()
    transcriber.transcribe(
        "input/boyfriend.mp4",
        output_path="output/boyfriend.json",
    )
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from rich.console import Console
from rich.table import Table

from app.config import ConfigurationError, Settings
from app.gemini_engine import GeminiError
from app.transcriber import VideoTranscriber
from app.utils import get_logger

logger = get_logger(__name__)
console = Console()

DEFAULT_VIDEO = Path("input") / "boyfriend.mp4"
DEFAULT_OUTPUT = Path("output")


def _build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="videotranscriber",
        description=(
            "Extract audio from a video and transcribe it to MotionCaption-ready "
            "JSON using Gemini."
        ),
    )
    parser.add_argument(
        "video",
        nargs="?",
        default=str(DEFAULT_VIDEO),
        help="Path to the input video file (default: %(default)s).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help=(
            "Output JSON path. Defaults to output/<video-stem>.json next to "
            "the input if none given."
        ),
    )
    parser.add_argument(
        "--language-hint",
        default=None,
        metavar="CODE",
        help="Optional ISO 639-1 language code (e.g. 'pa') to bias the model.",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep the extracted WAV file in the temp directory.",
    )
    return parser


def _default_output_path(video: Path) -> Path:
    """Derive the default output path from the input video path."""
    return Path("output") / f"{video.stem}.json"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the transcription pipeline from the command line.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (``0`` on success, ``1`` on failure).
    """
    args = _build_parser().parse_args(argv)

    try:
        settings = Settings.from_env()
    except ConfigurationError as exc:
        console.print(f"[bold red]Configuration error:[/] {exc}")
        return 1

    video = Path(args.video)
    output = Path(args.output) if args.output else _default_output_path(video)

    try:
        transcriber = VideoTranscriber(settings=settings)
        transcript = transcriber.transcribe(
            video,
            output_path=output,
            language_hint=args.language_hint,
            keep_audio=args.keep_audio,
        )
    except FileNotFoundError as exc:
        console.print(f"[bold red]File error:[/] {exc}")
        return 1
    except (GeminiError, ConfigurationError) as exc:
        console.print(f"[bold red]Transcription failed:[/] {exc}")
        return 1

    table = Table(title="Transcript summary")
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    table.add_row("Video", str(video))
    table.add_row("Language", transcript.language or "unknown")
    table.add_row("Duration", f"{transcript.duration:.2f}s")
    table.add_row("Segments", str(len(transcript.segments)))
    table.add_row("Output", str(output))
    console.print(table)
    return 0


if __name__ == "__main__":
    sys.exit(main())
