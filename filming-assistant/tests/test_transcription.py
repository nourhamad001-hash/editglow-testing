import asyncio
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.transcription import (  # noqa: E402
    TranscriptState,
    _decode_to_pcm,
    _dedupe_overlap,
    transcribe_chunk,
)


def _make_webm_tone(seconds=2.0, freq=440, silence=False) -> bytes:
    """Generate a short webm/opus audio clip with ffmpeg (sine wave, or
    silence), so decode/transcribe can be tested without real microphone
    input or network access."""
    with tempfile.NamedTemporaryFile(suffix=".webm") as out:
        if silence:
            src = f"anullsrc=r=16000:cl=mono"
        else:
            src = f"sine=frequency={freq}:sample_rate=16000:duration={seconds}"
        cmd = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", src,
            "-t", str(seconds),
            "-c:a", "libopus",
            out.name,
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return open(out.name, "rb").read()


def test_dedupe_overlap_trims_repeated_words():
    prev = "and then you add the milk"
    new = "you add the milk slowly"
    assert _dedupe_overlap(prev, new) == "slowly"


def test_dedupe_overlap_no_overlap_returns_full_text():
    assert _dedupe_overlap("hello there", "completely different words") == "completely different words"


def test_dedupe_overlap_empty_prev():
    assert _dedupe_overlap("", "fresh text") == "fresh text"


def test_decode_to_pcm_produces_correct_length_and_range():
    webm = _make_webm_tone(seconds=1.0)
    pcm = _decode_to_pcm(webm)
    assert isinstance(pcm, np.ndarray)
    assert pcm.dtype == np.float32
    # ~1 second at 16kHz, allow for container/codec rounding.
    assert 15000 <= len(pcm) <= 17000
    assert pcm.max() <= 1.0 and pcm.min() >= -1.0


def test_decode_to_pcm_invalid_bytes_raises():
    with pytest.raises(RuntimeError):
        _decode_to_pcm(b"this is not audio data at all")


class _StubSegment:
    def __init__(self, text):
        self.text = text


class _StubModel:
    """Stands in for faster_whisper.WhisperModel so the orchestration logic
    (decode -> run model -> dedupe -> accumulate) can be unit-tested without
    downloading a real model from Hugging Face, which this sandbox's egress
    policy does not allow. The real model is exercised in the manual/
    integration run documented in README.md, where network access is
    unrestricted."""

    def __init__(self, text_to_return=""):
        self.text_to_return = text_to_return

    def transcribe(self, pcm, language="en", vad_filter=True, beam_size=1, **kwargs):
        return [_StubSegment(self.text_to_return)], object()


@pytest.mark.asyncio
async def test_transcribe_chunk_silence_yields_no_segment(monkeypatch):
    import app.transcription as t
    monkeypatch.setattr(t, "get_model", lambda: _async_return(_StubModel(text_to_return="")))
    webm = _make_webm_tone(seconds=1.5, silence=True)
    state = TranscriptState()
    seg = await transcribe_chunk(webm, start_ts=0.0, end_ts=1.5, state=state)
    assert seg is None
    assert state.full_text() == ""


@pytest.mark.asyncio
async def test_transcribe_chunk_handles_tiny_audio_gracefully(monkeypatch):
    import app.transcription as t
    monkeypatch.setattr(t, "get_model", lambda: _async_return(_StubModel(text_to_return="hello")))
    # Extremely short/near-empty clip should not crash the pipeline.
    webm = _make_webm_tone(seconds=0.05, silence=True)
    state = TranscriptState()
    seg = await transcribe_chunk(webm, start_ts=0.0, end_ts=0.05, state=state)
    assert seg is None  # too little PCM to bother transcribing


@pytest.mark.asyncio
async def test_transcribe_chunk_with_stub_model_produces_segment(monkeypatch):
    import app.transcription as t
    monkeypatch.setattr(t, "get_model", lambda: _async_return(_StubModel(text_to_return="hello world")))
    webm = _make_webm_tone(seconds=1.0, freq=300)
    state = TranscriptState()
    seg = await transcribe_chunk(webm, start_ts=0.0, end_ts=1.0, state=state)
    assert seg is not None
    assert seg.text == "hello world"
    assert state.full_text() == "hello world"


async def _async_return(value):
    return value


@pytest.mark.asyncio
async def test_transcribe_chunk_model_unavailable_raises_and_tracks_failure(monkeypatch):
    import app.transcription as t

    async def _raise():
        raise t.TranscriptionUnavailable("no network")

    monkeypatch.setattr(t, "get_model", _raise)
    webm = _make_webm_tone(seconds=1.0)
    state = TranscriptState()
    with pytest.raises(t.TranscriptionUnavailable):
        await transcribe_chunk(webm, start_ts=0.0, end_ts=1.0, state=state)
    assert state.failure_streak == 1


def test_transcript_state_full_text_accumulates():
    state = TranscriptState()
    state.add("hello world", 0.0, 1.0)
    state.add("this is new", 1.0, 2.0)
    assert state.full_text() == "hello world this is new"


def test_transcript_state_dedupes_across_add_calls():
    state = TranscriptState()
    state.add("the quick brown fox", 0.0, 2.0)
    # Simulates an overlapping chunk repeating the tail then continuing.
    state.add("brown fox jumps over", 1.5, 3.5)
    assert state.full_text() == "the quick brown fox jumps over"


def test_transcript_state_reset_clears_dedupe_state_too():
    # Regression test: clearing only `segments` (the old behaviour) left
    # `_last_text_tail` pointing at the previous attempt's last chunk, so a
    # retried attempt's first chunk could be silently trimmed as if it
    # overlapped speech from a completely different recording.
    state = TranscriptState()
    state.add("the quick brown fox", 0.0, 2.0)
    state.reset()
    assert state.full_text() == ""
    assert state._last_text_tail == ""
    assert state._chunk_index == 0
    # A fresh attempt whose first words happen to echo the old tail must
    # NOT be trimmed -- there is nothing to deduplicate against anymore.
    state.add("brown fox jumps over", 10.0, 12.0)
    assert state.full_text() == "brown fox jumps over"


def test_decode_to_pcm_closes_handle_before_ffmpeg_runs(tmp_path, monkeypatch):
    # Regression test for the Windows-unsafe pattern: a NamedTemporaryFile
    # opened with delete=True (the default) stays locked/open while ffmpeg
    # tries to read it, which fails on Windows (though not on POSIX, so the
    # bug was invisible in this sandbox's own tests until checked
    # explicitly). Verify no stray temp files survive a decode, which is
    # only possible if the handle was closed before/independently of the
    # subprocess call and cleaned up afterwards.
    import glob
    import tempfile as _tempfile

    before = set(glob.glob(os.path.join(_tempfile.gettempdir(), "tmp*")))
    webm = _make_webm_tone(seconds=0.5)
    pcm = _decode_to_pcm(webm)
    assert pcm.size > 0
    after = set(glob.glob(os.path.join(_tempfile.gettempdir(), "tmp*")))
    assert after - before == set(), "decode must not leak temp files"


@pytest.mark.asyncio
async def test_transcribe_chunk_uses_configured_language(monkeypatch):
    import app.transcription as t
    from app.config import settings

    captured = {}

    class _CapturingModel:
        def transcribe(self, pcm, language=None, vad_filter=True, beam_size=1, **kwargs):
            captured["language"] = language
            return [_StubSegment("hello")], SimpleNamespace(language=language or "ar")

        pass

    monkeypatch.setattr(settings, "whisper_language", "ar")
    monkeypatch.setattr(t, "get_model", lambda: _async_return(_CapturingModel()))
    webm = _make_webm_tone(seconds=1.0)
    state = TranscriptState()
    seg = await transcribe_chunk(webm, start_ts=0.0, end_ts=1.0, state=state)
    assert captured["language"] == "ar"
    assert seg.language == "ar"


@pytest.mark.asyncio
async def test_transcribe_chunk_auto_language_lets_model_detect(monkeypatch):
    import app.transcription as t
    from app.config import settings

    captured = {}

    class _CapturingModel:
        def transcribe(self, pcm, language=None, vad_filter=True, beam_size=1, **kwargs):
            captured["language"] = language
            return [_StubSegment("marhaba")], SimpleNamespace(language="ar")

    monkeypatch.setattr(settings, "whisper_language", None)  # "auto" in .env maps to None
    monkeypatch.setattr(t, "get_model", lambda: _async_return(_CapturingModel()))
    webm = _make_webm_tone(seconds=1.0)
    state = TranscriptState()
    seg = await transcribe_chunk(webm, start_ts=0.0, end_ts=1.0, state=state)
    assert captured["language"] is None  # None => faster-whisper auto-detects
    assert seg.language == "ar"  # but we still record what it detected


@pytest.mark.asyncio
async def test_get_model_prefers_local_model_path(monkeypatch):
    import app.transcription as t
    from app.config import settings

    captured = {}

    class _FakeWhisperModel:
        def __init__(self, model_ref, **kwargs):
            captured["model_ref"] = model_ref
            captured["kwargs"] = kwargs

    monkeypatch.setattr(settings, "whisper_model_path", "/opt/models/whisper-small-ct2")
    monkeypatch.setattr(settings, "whisper_model_size", "small")
    t.reset_model_cache()

    import sys
    import types
    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = _FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)

    model = await t.get_model()
    assert captured["model_ref"] == "/opt/models/whisper-small-ct2"
    t.reset_model_cache()


def test_overlap_dedup_ignores_punctuation_changes():
    from app.transcription import _dedupe_overlap
    assert _dedupe_overlap("Please review this proposal.", "review this proposal now?") == "now?"


def test_audio_context_merges_overlap_and_replaces_provisional_text():
    state=TranscriptState()
    pcm=np.ones(32000,dtype=np.float32)
    first=state.audio_window(pcm,0,2)
    state.replace_window('Could you please review this proposal?',*first[1:],'en',True)
    second=state.audio_window(pcm,1,3)
    assert len(second[0])==48000
    state.replace_window('Could you please review this proposal now?',*second[1:],'en',True)
    assert state.full_text()=='Could you please review this proposal now?'
    assert len(state.segments)==1
    assert state.audio_window(pcm,0,2) is None
    state.reset()
    assert state._context_pcm is None


def test_audio_context_gap_does_not_invent_speech_or_erase_prior_windows():
    state=TranscriptState()
    pcm=np.ones(16000,dtype=np.float32)
    first=state.audio_window(pcm,0,1)
    state.replace_window('Hello.',*first[1:],'en',True)
    second=state.audio_window(pcm,4,5)
    state.replace_window('Another sentence.',*second[1:],'en',True)
    assert state.full_text()=='Hello. Another sentence.'
    assert len(state.segments)==2
