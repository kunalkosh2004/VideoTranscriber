"""Pydantic data models for transcriptions.

The :class:`Transcript` model is the canonical output of the pipeline and is
serialised directly to JSON for MotionCaption.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

JSON = dict[str, Any]


class Word(BaseModel):
    """An individual word with its timing and optional confidence.

    Currently reserved for future use (word-level timestamps).

    Attributes:
        word: The transcribed word.
        start: Start time of the word in seconds.
        end: End time of the word in seconds.
        confidence: Optional model confidence in the range ``[0, 1]``.
    """

    model_config = ConfigDict(extra="ignore")

    word: str = Field(..., min_length=1, description="The transcribed word.")
    start: float = Field(..., ge=0, description="Start time in seconds.")
    end: float = Field(..., gt=0, description="End time in seconds.")
    confidence: float | None = Field(
        default=None, ge=0, le=1, description="Model confidence in [0, 1]."
    )


class Segment(BaseModel):
    """A single subtitle-friendly segment of the transcript.

    Attributes:
        start: Start time of the segment in seconds.
        end: End time of the segment in seconds.
        text: Transcribed text for the segment.
        words: Optional word-level details (reserved for future use).
    """

    model_config = ConfigDict(extra="ignore")

    start: float = Field(..., ge=0, description="Start time in seconds.")
    end: float = Field(..., gt=0, description="End time in seconds.")
    text: str = Field("", description="Transcribed text for the segment.")
    words: list[Word] = Field(default_factory=list, description="Word details.")

    @field_validator("text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        """Trim surrounding whitespace from segment text."""
        return value.strip()

    @model_validator(mode="after")
    def _validate_timing(self) -> "Segment":
        """Enforce that ``end`` is strictly later than ``start``."""
        if self.end <= self.start:
            raise ValueError(
                f"Segment end ({self.end}) must be greater than "
                f"its start ({self.start})."
            )
        return self


class Transcript(BaseModel):
    """A complete transcription of an audio track.

    Attributes:
        language: ISO 639-1 language code (e.g. ``"en"``), or ``""`` unknown.
        duration: Total audio duration in seconds.
        segments: Ordered list of :class:`Segment` objects.
    """

    model_config = ConfigDict(extra="ignore")

    language: str = Field("", description="ISO 639-1 language code.")
    duration: float = Field(0, ge=0, description="Total duration in seconds.")
    segments: list[Segment] = Field(
        default_factory=list, description="Ordered transcript segments."
    )

    @property
    def full_text(self) -> str:
        """Join all segment text with newlines, excluding empty segments."""
        return "\n".join(segment.text for segment in self.segments if segment.text)

    def normalized_for_duration(self, actual_duration: float) -> "Transcript":
        """Return a copy whose timestamps are consistent with a measured audio.

        Models sometimes report timestamps beyond the real audio length. This
        scales every segment to fit within ``actual_duration`` seconds and
        sets ``duration`` to the measured value, keeping the JSON consumable
        by MotionCaption.

        Args:
            actual_duration: Measured duration of the audio in seconds.

        Returns:
            A new :class:`Transcript` with corrected timestamps. If there are
            no segments, only ``duration`` is updated.
        """
        if not self.segments or actual_duration <= 0:
            return self.model_copy(update={"duration": actual_duration})

        max_end = max(segment.end for segment in self.segments)
        factor = min(1.0, actual_duration / max_end) if max_end > 0 else 1.0

        scaled_segments: list[Segment] = []
        for segment in self.segments:
            start = min(segment.start * factor, actual_duration)
            end = min(segment.end * factor, actual_duration)
            scaled_segments.append(
                segment.model_copy(
                    update={
                        "start": round(start, 3),
                        "end": round(end, 3),
                    }
                )
            )
        return self.model_copy(
            update={"duration": actual_duration, "segments": scaled_segments}
        )

    def to_json_dict(self) -> JSON:
        """Return the transcript as a JSON-serialisable dictionary.

        Returns:
            A dictionary with ``language``, ``duration`` and ``segments`` keys
            suitable for ``json.dumps``.
        """
        return self.model_dump(mode="json")
