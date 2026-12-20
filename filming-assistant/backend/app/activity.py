"""Local speech endpoint evidence. Silence opens a review opportunity;
it never means success or failure. Noise alone is not positive evidence.
"""
from dataclasses import dataclass


def speech_regions(pcm):
    # Silero is bundled with faster-whisper. This does NOT download a
    # Whisper model, send audio outside the machine, or call any API.
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    return get_speech_timestamps(
        pcm,
        VadOptions(threshold=0.5, min_speech_duration_ms=80,
                   min_silence_duration_ms=250, speech_pad_ms=200),
    )


@dataclass
class SpeechEvidence:
    audio_through: float = 0.0
    last_speech_end: float = 0.0
    last_speech_packet_end: float = 0.0
    transcribed_through: float = 0.0
    speech_version: int = 0
    reviewed_version: int = 0
    reliable_words: bool = False
    unavailable: bool = False

    def observe(self, start, end, regions):
        self.audio_through = max(self.audio_through, end)
        if regions:
            self.last_speech_end = max(self.last_speech_end,
                                       start + regions[-1]["end"] / 16000.0)
            self.last_speech_packet_end = max(self.last_speech_packet_end, end)
            self.speech_version += 1

    def ready(self, pause_seconds, *, require_words=True):
        return (not self.unavailable and self.speech_version > self.reviewed_version
                and (self.reliable_words or not require_words)
                and self.audio_through - self.last_speech_end >= pause_seconds
                and self.transcribed_through >= self.last_speech_packet_end)
