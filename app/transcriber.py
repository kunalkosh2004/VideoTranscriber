"""Pipeline orchestrator for video transcription.

The :class:`VideoTranscriber` ties together audio extraction, a transcription
provider and JSON export. Providers are injected through the
:class:`TranscriptionProvider` protocol so the pipeline is not coupled to
Gemini.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Protocol

from app.audio import extract_audio, get_audio_duration
from app.config import Settings
from app.exporter import export_transcript
from app.gemini_engine import GeminiEngine
from app.models import Transcript
from app.utils import ensure_directory, get_logger

logger = get_logger(__name__)


class TranscriptionProvider(Protocol):
    """Interface every transcription backend must implement.

    Implementations: :class:`~app.gemini_engine.GeminiEngine` today, and
    future OpenAI/Deepgram providers.
    """

    def transcribe_audio(
        self,
        audio_path: Path | str,
        *,
        language_hint: str | None = None,
    ) -> Transcript:
        """Transcribe a single audio file.

        Args:
            audio_path: Path of the audio file to transcribe.
            language_hint: Optional ISO 639-1 code to bias the model towards.

        Returns:
            A validated :class:`Transcript`.
        """


class VideoTranscriber:
    """Extract, transcribe, validate and export video transcripts.

    Args:
        provider: A :class:`TranscriptionProvider`. Defaults to a
            :class:`GeminiEngine` built from the environment.
        settings: Validated :class:`Settings`. Defaults to loading from the
            environment.
    """

    def __init__(
        self,
        provider: TranscriptionProvider | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or Settings.from_env()
        self._provider = provider or GeminiEngine.from_settings(self._settings)

    def transcribe(
        self,
        video_path: Path | str,
        output_path: Path | str | None = None,
        *,
        language_hint: str | None = None,
        keep_audio: bool = False,
    ) -> Transcript:
        """Transcribe a video file and optionally export the result to JSON.

        Pipeline: extract audio -> provider transcription -> Pydantic
        validation -> optional JSON export.

        Args:
            video_path: Path of the input video file.
            output_path: Optional destination for the exported JSON.
            language_hint: Optional ISO 639-1 code to bias the model towards.
            keep_audio: Whether to keep the extracted WAV file (stored in the
                system temp directory) instead of deleting it.

        Returns:
            The validated :class:`Transcript`.

        Raises:
            FileNotFoundError: If the input video does not exist.
            AudioExtractionError: If ffmpeg fails to extract audio.
            GeminiError: If the transcription provider fails.
        """
        video = Path(video_path)
        if not video.is_file():
            raise FileNotFoundError(f"Video file does not exist: {video}")

        audio = extract_audio(video, output_path=self._audio_work_path(video))

        try:
            logger.info("Transcribing %s ...", video.name)
            transcript = self._validate_and_normalize(
                audio, self._provider, language_hint
            )
        finally:
            if not keep_audio:
                audio.unlink(missing_ok=True)
                logger.debug("Removed temporary audio file %s.", audio)

        if output_path:
            export_transcript(transcript, output_path)
        else:
            logger.info(
                "Transcription complete: %d segments, %.1fs.",
                len(transcript.segments),
                transcript.duration,
            )
        return transcript

    def _validate_and_normalize(
        self,
        audio: Path,
        provider: TranscriptionProvider,
        language_hint: str | None = None,
    ) -> Transcript:
        """Validate the provider's output and anchor it to the real audio.

        Args:
            audio: Path of the extracted WAV file.
            provider: The transcription provider to call.
            language_hint: Optional ISO 639-1 code forwarded to the provider.

        Returns:
            A validated :class:`Transcript` whose timestamps and ``duration``
            match the measured audio length.
        """
        raw = provider.transcribe_audio(audio, language_hint=language_hint)
        transcript = Transcript.model_validate(raw)

        actual_duration = get_audio_duration(audio)
        if actual_duration > 0:
            reported = transcript.duration
            if abs(reported - actual_duration) > max(2.0, 0.05 * actual_duration):
                logger.warning(
                    "Model reported duration %.1fs but audio is %.1fs; "
                    "normalising timestamps.",
                    reported,
                    actual_duration,
                )
            transcript = transcript.normalized_for_duration(actual_duration)
        return transcript

    @staticmethod
    def _audio_work_path(video: Path) -> Path:
        """Return a temp-dir WAV path unique to the input video."""
        temp_root = ensure_directory(
            Path(tempfile.gettempdir()) / "videotranscriber"
        )
        return temp_root / f"{video.stem}.wav"
