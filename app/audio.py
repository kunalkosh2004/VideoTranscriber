"""Audio extraction from video files using ffmpeg.

The extracted audio is always normalised to mono, 16 kHz, PCM 16-bit WAV,
which is the format accepted by the Gemini file API.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import ffmpeg

from app.utils import ensure_directory, get_logger

logger = get_logger(__name__)

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_CHANNELS = 1
DEFAULT_CODEC = "pcm_s16le"


class AudioExtractionError(RuntimeError):
    """Raised when audio cannot be extracted from a video file."""


def _ffmpeg_error_message(error: ffmpeg.Error) -> str:
    """Extract a readable message from an :class:`ffmpeg.Error`."""
    stderr = (error.stderr or "").strip()
    if stderr:
        lines = [line for line in stderr.splitlines() if line.strip()]
        return lines[-1] if lines else stderr
    return str(error)


def extract_audio(
    video_path: Path | str,
    output_path: Path | str | None = None,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = DEFAULT_CHANNELS,
    overwrite: bool = True,
) -> Path:
    """Extract mono 16 kHz WAV audio from a video file.

    Args:
        video_path: Path of the input video.
        output_path: Destination for the WAV file. Defaults to
            ``video.with_suffix(".wav")``.
        sample_rate: Output sample rate in Hz.
        channels: Number of output channels (1 = mono).
        overwrite: Whether to overwrite an existing output file.

    Returns:
        Path of the extracted WAV audio.

    Raises:
        FileNotFoundError: If the input video does not exist.
        AudioExtractionError: If ffmpeg fails to extract the audio.
    """
    video = Path(video_path)
    if not video.is_file():
        raise FileNotFoundError(f"Video file does not exist: {video}")

    if output_path is None:
        output = video.with_suffix(".wav")
    else:
        output = Path(output_path)
    ensure_directory(output.parent)

    logger.info("Extracting audio from %s -> %s", video, output)
    stream = ffmpeg.input(str(video))
    stream = ffmpeg.output(
        stream,
        str(output),
        format="wav",
        acodec=DEFAULT_CODEC,
        ar=sample_rate,
        ac=channels,
        **{"vn": None},
    )
    try:
        ffmpeg.run(
            stream,
            overwrite_output=overwrite,
            quiet=True,
            capture_stdout=True,
            capture_stderr=True,
        )
    except ffmpeg.Error as exc:
        message = _ffmpeg_error_message(exc)
        raise AudioExtractionError(
            f"Failed to extract audio from {video}: {message}"
        ) from exc

    if not output.is_file() or output.stat().st_size == 0:
        raise AudioExtractionError(
            f"Audio extraction produced an empty output file: {output}"
        )
    logger.info(
        "Audio extracted (%s bytes, %.1f seconds).",
        output.stat().st_size,
        get_audio_duration(output),
    )
    return output


def get_audio_duration(wav_path: Path | str) -> float:
    """Return the duration (seconds) of a PCM WAV file using the standard lib.

    Args:
        wav_path: Path of the WAV file.

    Returns:
        Duration in seconds, or ``0.0`` if it cannot be determined.
    """
    path = Path(wav_path)
    try:
        with wave.open(str(path), "rb") as wav:
            frames = wav.getnframes()
            rate = wav.getframerate()
            return frames / rate if rate else 0.0
    except (wave.Error, OSError, EOFError):
        logger.debug("Could not read WAV header for %s.", path)
        return 0.0


def probe_duration(media_path: Path | str) -> float | None:
    """Probe a media file's duration in seconds via ffprobe.

    Args:
        media_path: Path of the media file.

    Returns:
        Duration in seconds, or ``None`` if ffprobe is unavailable or fails.
    """
    path = Path(media_path)
    if not path.is_file():
        return None
    try:
        info: dict[str, Any] = ffmpeg.probe(str(path))
        return float(info["format"]["duration"])
    except (ffmpeg.Error, KeyError, ValueError, TypeError):
        logger.debug("Could not probe duration for %s.", path)
        return None
