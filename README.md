# VideoTranscriber

Convert any video into a structured, MotionCaption-ready transcript JSON
using Google's Gemini API.

```
input/boyfriend.mp4 ──► [extract audio] ──► [Gemini] ──► [validate] ──► output/boyfriend.json
```

## Features

- Extracts mono 16 kHz PCM WAV audio from any video via ffmpeg.
- Transcribes audio with Gemini (JSON-only response, retries with backoff).
- Validates every transcript against a strict Pydantic schema.
- Exports clean, UTF-8, MotionCaption-compatible JSON.
- Fully typed, Python 3.12+, zero hardcoded paths.
- Pluggable provider design — swap in OpenAI or Deepgram later.

## Requirements

- Python 3.12+
- [ffmpeg](https://ffmpeg.org/download.html) on your `PATH`
- A [Gemini API key](https://aistudio.google.com/app/apikey)

## Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env and set GEMINI_API_KEY
```

## Usage

### Command line

```bash
python main.py input/boyfriend.mp4 -o output/boyfriend.json
```

With a language hint:

```bash
python main.py input/boyfriend.mp4 --language-hint pa
```

### Python API

```python
from app.transcriber import VideoTranscriber

transcriber = VideoTranscriber()

transcriber.transcribe(
    "input/boyfriend.mp4",
    output_path="output/boyfriend.json",
)
```

`transcribe()` returns the validated `Transcript` object for programmatic use:

```python
transcript = transcriber.transcribe("input/boyfriend.mp4")
print(transcript.language)      # "en"
print(transcript.duration)      # 214.5
print(transcript.segments[0])   # Segment(start=0.0, end=3.24, text=...)
print(transcript.full_text)     # all segments joined
```

## Environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required)* | Gemini API key. |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Model used for transcription. |
| `GEMINI_MAX_RETRIES` | `3` | Attempts before a request is abandoned. |
| `GEMINI_TEMPERATURE` | `0.2` | Sampling temperature. |
| `GEMINI_FILE_WAIT_TIMEOUT` | `180` | Seconds to wait for file upload processing. |
| `GEMINI_FILE_POLL_INTERVAL` | `3` | Seconds between file readiness polls. |
| `AUDIO_SAMPLE_RATE` | `16000` | Output sample rate of extracted WAV. |
| `LOG_LEVEL` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, ...). |

## Architecture

```
main.py
└── VideoTranscriber (app/transcriber.py)
    │   uses TranscriptionProvider (Protocol) ── app/gemini_engine.py
    ├── app/audio.py        ffmpeg extraction -> mono 16 kHz WAV
    ├── app/prompts.py      the JSON-only transcription prompt
    ├── app/models.py       Pydantic: Transcript / Segment / Word
    ├── app/exporter.py     Transcript -> JSON file
    ├── app/config.py       .env loading + API key validation
    └── app/utils.py        logging, dirs, JSON parsing
```

Pipeline: **Video → Extract Audio → Gemini → Pydantic validation → Export JSON**

### Adding another provider

`VideoTranscriber` only depends on the `TranscriptionProvider` protocol:

```python
class TranscriptionProvider(Protocol):
    def transcribe_audio(self, audio_path: Path | str) -> Transcript: ...
```

Implement a `DeepgramEngine`/`OpenAIEngine` returning a `Transcript`, then:

```python
transcriber = VideoTranscriber(provider=DeepgramEngine(api_key=...))
```

## Example output

```json
{
  "language": "en",
  "duration": 24.0,
  "segments": [
    {
      "start": 0.0,
      "end": 3.24,
      "text": "I've been holding onto a dream for so long."
    },
    {
      "start": 3.24,
      "end": 7.01,
      "text": "And every night I wonder if I'll ever make it through."
    }
  ]
}
```

This document is directly consumable by MotionCaption.

## Error handling

Every failure surfaces as a meaningful exception:

| Situation | Exception |
| --- | --- |
| Missing/invalid API key | `ConfigurationError` / `GeminiAuthenticationError` |
| Rate limit / quota | `GeminiQuotaError` (retried) |
| Google 5xx | `GeminiServerError` (retried) |
| Safety filter blocked | `GeminiContentBlockedError` |
| Model returned bad JSON | `GeminiResponseError` |
| ffmpeg extraction failed | `AudioExtractionError` |

Transient failures (429/5xx/network) are retried with exponential backoff via
`tenacity`.

## Troubleshooting

- **`Configuration error: GEMINI_API_KEY is not set`** — create `.env` from
  `.env.example` and add your key.
- **`ffmpeg not found`** — install ffmpeg (`brew install ffmpeg`, or download
  from ffmpeg.org).
- **`AudioExtractionError`** — the file may not be a valid video; run
  `ffmpeg -i <file>` to inspect it.
