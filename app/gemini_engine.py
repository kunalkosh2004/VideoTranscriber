"""Gemini transcription provider backed by the ``google-genai`` SDK.

The :class:`GeminiEngine` implements the ``TranscriptionProvider`` protocol
used by :class:`~app.transcriber.VideoTranscriber`. It uploads the extracted
audio file, waits for it to become ready, asks the model for a JSON-only
transcript, then parses and validates it into a :class:`Transcript`.

All Gemini-specific behaviour (upload, polling, retries, error mapping) is
encapsulated here so other providers (OpenAI, Deepgram, ...) can be plugged in
without touching the rest of the pipeline.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.audio import get_audio_duration
from app.config import Settings
from app.models import Transcript
from app.prompts import build_transcription_prompt
from app.utils import extract_json, get_logger

logger = get_logger(__name__)

# HTTP status codes that indicate a transient, retryable failure.
_HTTP_RETRYABLE = {408, 429, 500, 502, 503, 504}


class GeminiError(Exception):
    """Base exception for all failures raised by the Gemini engine."""


class GeminiTransientError(GeminiError):
    """Transient failure that may succeed if retried."""


class GeminiAuthenticationError(GeminiError):
    """API key is missing, invalid or lacks permission."""


class GeminiPermissionError(GeminiError):
    """The API key does not have permission for this request."""


class GeminiQuotaError(GeminiTransientError):
    """Request was rate-limited or the account quota was exhausted."""


class GeminiServerError(GeminiTransientError):
    """Google's servers returned a 5xx error."""


class GeminiInvalidRequestError(GeminiError):
    """The request itself was rejected as malformed."""


class GeminiContentBlockedError(GeminiError):
    """The model refused to answer because of safety filters."""


class GeminiFileError(GeminiError):
    """Uploading, polling or deleting a file failed."""


class GeminiResponseError(GeminiError):
    """The model's response could not be parsed or validated."""


class GeminiTimeoutError(GeminiError):
    """An operation timed out (file processing or request deadline)."""


# Exceptions the engine considers transient; tenacity will retry these.
RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    GeminiQuotaError,
    GeminiServerError,
    GeminiTransientError,
    ConnectionError,
    TimeoutError,
)


class GeminiEngine:
    """Transcribes audio files through the Gemini API.

    Args:
        api_key: Gemini API key. Defaults to ``GEMINI_API_KEY`` from the
            environment.
        model: Model name. Defaults to ``GEMINI_MODEL`` from the environment.
        max_retries: Number of attempts before a request is abandoned.
        file_wait_timeout_seconds: Max time to wait for file processing.
        file_poll_interval_seconds: Delay between file readiness polls.
        temperature: Sampling temperature passed to the model.
        language_hint: Optional ISO 639-1 code to bias the model towards.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        max_retries: int = 3,
        file_wait_timeout_seconds: int = 180,
        file_poll_interval_seconds: int = 3,
        temperature: float = 0.2,
        language_hint: str | None = None,
    ) -> None:
        if api_key is None or model is None:
            settings = Settings.from_env()
            api_key = api_key or settings.gemini_api_key
            model = model or settings.gemini_model
        self._api_key = api_key
        self._model = model
        self._max_retries = max_retries
        self._file_wait_timeout_seconds = file_wait_timeout_seconds
        self._file_poll_interval_seconds = file_poll_interval_seconds
        self._temperature = temperature
        self._language_hint = language_hint
        self._client = genai.Client(api_key=self._api_key)

    @classmethod
    def from_settings(cls, settings: Settings, **overrides: Any) -> "GeminiEngine":
        """Build an engine from a validated :class:`Settings` object.

        Args:
            settings: Configuration to build from.
            **overrides: Keyword arguments forwarded to the constructor.

        Returns:
            A configured :class:`GeminiEngine`.
        """
        return cls(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            max_retries=settings.max_retries,
            file_wait_timeout_seconds=settings.file_wait_timeout_seconds,
            file_poll_interval_seconds=settings.file_poll_interval_seconds,
            temperature=settings.temperature,
            **overrides,
        )

    def transcribe_audio(
        self,
        audio_path: Path | str,
        *,
        language_hint: str | None = None,
    ) -> Transcript:
        """Transcribe an audio file and return a validated :class:`Transcript`.

        The uploaded file is always deleted after inference, even on failure.

        Args:
            audio_path: Path to the audio file (mono 16 kHz WAV preferred).
            language_hint: Optional ISO 639-1 code that overrides the one set
                on the engine for this call.

        Returns:
            A validated :class:`Transcript`.

        Raises:
            FileNotFoundError: If the audio file does not exist.
            GeminiError: Subclass indicating the specific failure mode.
            GeminiResponseError: If the response is not valid transcript JSON.
        """
        audio = Path(audio_path)
        if not audio.is_file():
            raise FileNotFoundError(f"Audio file does not exist: {audio}")

        effective_hint = language_hint or self._language_hint
        logger.info("Uploading audio file %s ...", audio.name)
        uploaded = self._upload_file(audio)
        try:
            self._wait_until_active(uploaded)
            logger.info("Requesting transcription with model %s ...", self._model)
            response = self._generate_response(
                uploaded,
                duration_seconds=get_audio_duration(audio),
                language_hint=effective_hint,
            )
            self._raise_if_blocked(response)
            transcript = self._parse_transcript(response)
            logger.info(
                "Received transcript (%d segments, %.1fs).",
                len(transcript.segments),
                transcript.duration,
            )
            return transcript
        finally:
            self._delete_file(uploaded)

    # ------------------------------------------------------------------ #
    # File lifecycle                                                      #
    # ------------------------------------------------------------------ #

    def _upload_file(self, audio: Path) -> genai_types.File:
        """Upload an audio file and return its metadata."""
        try:
            uploaded = self._client.files.upload(file=str(audio))
        except genai_errors.ClientError as exc:
            raise self._map_http_error(
                exc, f"Failed to upload {audio.name}"
            ) from exc
        except (genai_errors.APIError, OSError, ValueError) as exc:
            raise GeminiFileError(
                f"Failed to upload audio file {audio.name}: {exc}"
            ) from exc
        logger.debug(
            "Uploaded file %s (state=%s, %s bytes).",
            uploaded.name,
            uploaded.state,
            uploaded.size_bytes,
        )
        return uploaded

    def _wait_until_active(self, file: genai_types.File) -> genai_types.File:
        """Poll until the uploaded file is ready for inference.

        Raises:
            GeminiFileError: If file processing fails on the server.
            GeminiTimeoutError: If the file is not ready in time.
        """
        deadline = time.monotonic() + self._file_wait_timeout_seconds
        while time.monotonic() < deadline:
            current = self._get_file(file.name)
            if current.state == genai_types.FileState.ACTIVE:
                return current
            if current.state == genai_types.FileState.FAILED:
                error = current.error
                detail = error.message if error else "unknown reason"
                raise GeminiFileError(
                    f"Uploaded file {file.name} failed processing: {detail}"
                )
            logger.debug("File %s still processing ...", file.name)
            time.sleep(self._file_poll_interval_seconds)
        raise GeminiTimeoutError(
            f"File {file.name} did not become ready within "
            f"{self._file_wait_timeout_seconds}s."
        )

    def _get_file(self, name: str) -> genai_types.File:
        """Fetch the current state of an uploaded file."""
        try:
            return self._client.files.get(name=name)
        except genai_errors.ClientError as exc:
            raise self._map_http_error(exc, f"Failed to poll file {name}") from exc
        except genai_errors.APIError as exc:
            raise GeminiFileError(f"Failed to poll file {name}: {exc}") from exc

    def _delete_file(self, file: genai_types.File) -> None:
        """Best-effort deletion of an uploaded file; never raises."""
        if not file or not file.name:
            return
        try:
            self._client.files.delete(name=file.name)
            logger.debug("Deleted uploaded file %s.", file.name)
        except Exception as exc:  # noqa: BLE001 - cleanup must not crash.
            logger.warning("Could not delete uploaded file %s: %s", file.name, exc)

    # ------------------------------------------------------------------ #
    # Generation                                                          #
    # ------------------------------------------------------------------ #

    def _generate_response(
        self,
        file: genai_types.File,
        *,
        duration_seconds: float,
        language_hint: str | None = None,
    ) -> genai_types.GenerateContentResponse:
        """Call the model, mapping SDK errors and retrying transient failures."""
        contents: list[Any] = [
            build_transcription_prompt(
                language_hint=language_hint,
                duration_seconds=duration_seconds,
            ),
            file,
        ]
        config = genai_types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=self._temperature,
        )

        @retry(
            reraise=True,
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=30),
            retry=retry_if_exception_type(RETRYABLE_EXCEPTIONS),
            before_sleep=before_sleep_log(logger, logging.WARNING),
        )
        def _call() -> genai_types.GenerateContentResponse:
            try:
                return self._client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
            except genai_errors.ClientError as exc:
                raise self._map_http_error(
                    exc, f"Generation failed (model={self._model})"
                ) from exc
            except genai_errors.ServerError as exc:
                raise GeminiServerError(
                    f"Google API server error (model={self._model}): "
                    f"{exc.code} {exc.message}"
                ) from exc
            except (genai_errors.APIError, ValueError) as exc:
                raise GeminiServerError(
                    f"Unexpected API error (model={self._model}): {exc}"
                ) from exc

        return _call()

    def _raise_if_blocked(self, response: genai_types.GenerateContentResponse) -> None:
        """Raise if the model refused the prompt for safety or other reasons."""
        feedback = response.prompt_feedback
        if feedback and feedback.block_reason and (
            feedback.block_reason
            != genai_types.BlockedReason.BLOCKED_REASON_UNSPECIFIED
        ):
            raise GeminiContentBlockedError(
                f"Prompt was blocked: {feedback.block_reason}. "
                f"{feedback.block_reason_message or ''}".strip()
            )

        candidates = response.candidates
        if not candidates:
            raise GeminiResponseError(
                "Model returned no candidates; the audio may be empty or "
                "unintelligible."
            )

        finish_reason = candidates[0].finish_reason
        if finish_reason in (
            genai_types.FinishReason.SAFETY,
            genai_types.FinishReason.RECITATION,
            genai_types.FinishReason.PROHIBITED_CONTENT,
            genai_types.FinishReason.BLOCKLIST,
            genai_types.FinishReason.SPII,
        ):
            raise GeminiContentBlockedError(
                f"Generation stopped early by safety filters: {finish_reason}."
            )

    # ------------------------------------------------------------------ #
    # Parsing                                                             #
    # ------------------------------------------------------------------ #

    def _parse_transcript(
        self, response: genai_types.GenerateContentResponse
    ) -> Transcript:
        """Extract JSON from the model response and validate it."""
        text = response.text
        if not text:
            reason = ""
            if response.candidates:
                reason = (
                    f" finish_reason={response.candidates[0].finish_reason}"
                )
            raise GeminiResponseError(
                f"Model returned an empty response.{reason}"
            )
        try:
            data = extract_json(text)
        except ValueError as exc:
            raise GeminiResponseError(str(exc)) from exc
        if not isinstance(data, dict):
            raise GeminiResponseError(
                f"Model response is not a JSON object; got {type(data).__name__}."
            )
        try:
            return Transcript.model_validate(data)
        except Exception as exc:  # noqa: BLE001 - surface validation detail.
            raise GeminiResponseError(
                f"Model response failed schema validation: {exc}"
            ) from exc

    # ------------------------------------------------------------------ #
    # Error mapping                                                       #
    # ------------------------------------------------------------------ #

    def _map_http_error(
        self, error: genai_errors.ClientError, context: str
    ) -> GeminiError:
        """Map a Google API HTTP error to a meaningful engine exception."""
        code = error.code
        detail = error.message or error.status or str(error)
        if code == 401:
            return GeminiAuthenticationError(
                f"{context}: invalid API key (HTTP 401). {detail}"
            )
        if code == 403:
            return GeminiPermissionError(
                f"{context}: permission denied (HTTP 403). {detail}"
            )
        if code == 429:
            return GeminiQuotaError(
                f"{context}: rate limit or quota exceeded (HTTP 429). {detail}"
            )
        if code in (400, 404, 422):
            return GeminiInvalidRequestError(
                f"{context}: request rejected (HTTP {code}). {detail}"
            )
        if code in _HTTP_RETRYABLE:
            return GeminiServerError(
                f"{context}: transient server error (HTTP {code}). {detail}"
            )
        return GeminiTransientError(
            f"{context}: unexpected API error (HTTP {code}). {detail}"
        )

    @property
    def model(self) -> str:
        """Name of the model this engine is configured with."""
        return self._model
