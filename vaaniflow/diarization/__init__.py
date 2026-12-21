"""Multi-speaker VAD, diarization, persistent speaker registry, and reference clip extraction."""

from vaaniflow.diarization.diarizer import DiarizationResult, DiarizationTurn, SpeakerDiarizer
from vaaniflow.diarization.ref_extractor import ReferenceClip, ReferenceClipExtractor
from vaaniflow.diarization.speaker_registry import RegisteredSpeaker, SpeakerRegistry
from vaaniflow.diarization.vad import SileroVAD, SpeechRegion

__all__ = [
    "DiarizationResult",
    "DiarizationTurn",
    "ReferenceClip",
    "ReferenceClipExtractor",
    "RegisteredSpeaker",
    "SileroVAD",
    "SpeakerDiarizer",
    "SpeakerRegistry",
    "SpeechRegion",
]
