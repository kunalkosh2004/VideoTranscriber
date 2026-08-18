"""VideoTranscriber - convert any video into a MotionCaption-ready transcript.

Public API:

    from app.transcriber import VideoTranscriber

    transcriber = VideoTranscriber()
    transcriber.transcribe("input/boyfriend.mp4", output_path="output/boyfriend.json")
"""

from __future__ import annotations

from app.models import Segment, Transcript, Word
from app.transcriber import TranscriptionProvider, VideoTranscriber

__all__ = [
    "Segment",
    "Transcript",
    "TranscriptionProvider",
    "VideoTranscriber",
    "Word",
]

__version__ = "1.0.0"
