"""Prompt construction for the transcription model.

The prompt is kept separate from the engine so it can be tuned, localised or
replaced without touching any other code.
"""

from __future__ import annotations

TRANSCRIPTION_PROMPT = """\
You are an expert audio transcription engine.

Transcribe the attached audio file accurately and return ONLY a single JSON
object matching this exact schema:

{
  "language": "",
  "duration": 0,
  "segments": [
    {
      "start": 0,
      "end": 0,
      "text": ""
    }
  ]
}

Rules:

1. Return raw JSON only. No markdown code fences, no commentary, no
   explanation, no trailing text.
2. "language" must be the ISO 639-1 code of the dominant spoken language
   (for example "en", "es", "pa", "hi"). Use "" if it cannot be determined.
3. "duration" must be the total length of the audio in seconds.
4. Split the transcript into natural subtitle-friendly segments. Each segment
   should hold one sentence or thought and typically span 2 to 6 seconds.
5. Segment "start" and "end" are seconds from the beginning of the audio.
   They must be non-negative floats, and "end" must be strictly greater than
   "start". The first segment must start at 0 and the last segment must end at
   "duration".
6. Transcribe verbatim. Preserve names, numbers, code words and exact wording.
   Keep the original spoken language; do not translate.
7. If the audio contains no intelligible speech, return:
   {"language": "", "duration": 0, "segments": []}

No markdown. No explanation. JSON only.
"""


def build_transcription_prompt(
    language_hint: str | None = None,
    duration_seconds: float | None = None,
) -> str:
    """Build the transcription prompt, optionally anchoring timing.

    Args:
        language_hint: Optional ISO 639-1 code (e.g. ``"pa"``) that tells the
            model to expect that language.
        duration_seconds: The measured duration of the audio in seconds. The
            model uses this as ground truth so its timestamps stay accurate.

    Returns:
        The full prompt string to send alongside the audio.
    """
    prompt = TRANSCRIPTION_PROMPT
    notes: list[str] = []
    if language_hint:
        notes.append(
            f'The audio is expected to be in the language code "{language_hint}".'
            f' Use that code in the "language" field.'
        )
    if duration_seconds is not None and duration_seconds > 0:
        notes.append(
            f'The total duration of the audio is exactly '
            f"{duration_seconds:.3f} seconds. Anchor every segment timestamp "
            f"to this duration; the last segment must end at {duration_seconds:.3f}."
        )
    if not notes:
        return prompt
    return f"{prompt.rstrip()}\n\n" + "\n".join(notes) + "\n"
