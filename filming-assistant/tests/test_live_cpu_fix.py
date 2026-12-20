"""Regression checks for late speech, review scheduling, and real face data.

No provider calls or model downloads are made by these tests.
"""
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app import main, vision
from app.claude_client import PlanStep, ReviewResult
from app.config import settings
from app.session import SessionState
from app.transcription import TranscriptState


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "sessions_dir", str(tmp_path))
    monkeypatch.setattr(settings, "anthropic_api_key", None)
    monkeypatch.setattr(settings, "review_cooldown_s", 0)
    s = SessionState("cpu-test", "introduce a coffee shop")
    s.set_plan([PlanStep("Intro", "Introduce the topic", "medium", "topic spoken")], True, None)
    s.start_new_attempt()
    s.recording_active = True
    s.add_recent_frame(1, b"stub-frame")
    s.transcript.add("Hello coffee shop", 1, 2)
    s.speech.observe(1, 2, [{"end": 16000}])
    s.speech.observe(2, 5, [])
    s.speech.transcribed_through = 2
    s.speech.reliable_words = True
    return s


def fake_review(captured):
    async def call(**kwargs):
        captured.append(kwargs)
        return ReviewResult("local stub", "incomplete", "continue", False, mocked=True)
    return call


@pytest.mark.asyncio
async def test_late_speech_is_not_excluded_by_previous_review_clock(session, monkeypatch):
    session.current_runtime().last_reviewed_frame_ts = 1000
    session.transcript = TranscriptState()
    session.transcript.add("Hello, we are opening a coffee shop", 1, 5)
    captured = []
    monkeypatch.setattr(main.claude_client, "request_review", fake_review(captured))
    await main._trigger_review(session, lambda m: None, "manual", force=True)
    assert captured[0]["transcript_excerpt"] == "Hello, we are opening a coffee shop"


@pytest.mark.asyncio
async def test_transcript_reviews_coalesce_and_respect_cooldown(session, monkeypatch):
    captured = []
    monkeypatch.setattr(main.claude_client, "request_review", fake_review(captured))
    rt = session.current_runtime()
    rt.review_in_progress = True
    tasks = [asyncio.create_task(main._review_after_transcript(session, lambda m: None, 0, session.current_attempt_id)) for _ in range(4)]
    await asyncio.sleep(.01)
    assert not captured
    rt.review_in_progress = False
    await asyncio.wait_for(asyncio.gather(*tasks), 1)
    assert len(captured) == 1


@pytest.mark.asyncio
async def test_stop_cancels_delayed_transcript_review(session, monkeypatch):
    captured = []
    monkeypatch.setattr(main.claude_client, "request_review", fake_review(captured))
    session.current_runtime().review_in_progress = True
    task = asyncio.create_task(main._review_after_transcript(session, lambda m: None, 0, session.current_attempt_id))
    await asyncio.sleep(.01)
    session.stop_recording()
    await asyncio.wait_for(task, 1)
    assert not captured


@pytest.mark.asyncio
async def test_late_transcript_event_requests_review_without_waiting_for_periodic_timer(session, monkeypatch):
    session.transcript = TranscriptState()
    captured = []
    monkeypatch.setattr(main.claude_client, "request_review", fake_review(captured))
    async def transcribe(raw, start, end, state):
        return state.add("Hello coffee shop", start, end)
    monkeypatch.setattr(main.transcription, "transcribe_chunk", transcribe)
    task = asyncio.create_task(main._audio_consumer(session, lambda m: None))
    session.transcription_queue.put_nowait((b"stub", 1, 5, 0, session.current_attempt_id))
    try:
        for _ in range(50):
            if captured:
                break
            await asyncio.sleep(.01)
        assert captured and captured[0]["transcript_excerpt"] == "Hello coffee shop"
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


def test_detected_face_quality_can_be_serialized(monkeypatch):
    class Cascade:
        def empty(self):
            return False
        def detectMultiScale(self, *args, **kwargs):
            return np.array([[90, 40, 100, 100]], dtype=np.int32)
    monkeypatch.setattr(vision, "_face_cascade", Cascade())
    signal = vision.QualityTracker().analyze(np.zeros((240, 320, 3), dtype=np.uint8), True)
    payload = json.loads(json.dumps(signal.to_dict()))
    assert payload["face_visible"] is True
    assert payload["face_centered"] is True


def test_adjacent_single_stream_chunks_preserve_actual_repeated_words():
    state = TranscriptState()
    state.add("Coffee", 0, 4)
    state.add("Coffee is our subject", 4, 8)
    assert state.full_text() == "Coffee Coffee is our subject"


def test_overlapping_legacy_chunks_still_deduplicate():
    state = TranscriptState()
    state.add("Coffee is our subject", 0, 4)
    state.add("our subject today", 3, 7)
    assert state.full_text() == "Coffee is our subject today"


@pytest.mark.asyncio
async def test_live_asr_uses_one_bounded_decoding_pass(monkeypatch):
    from types import SimpleNamespace
    from app import transcription
    captured = {}
    class Model:
        def transcribe(self, pcm, **kwargs):
            captured.update(kwargs)
            return [SimpleNamespace(text="Hello coffee shop")], SimpleNamespace(language="en")
    async def get_model():
        return Model()
    monkeypatch.setattr(transcription, "get_model", get_model)
    monkeypatch.setattr(transcription, "_decode_to_pcm", lambda _: np.ones(4 * 16000, dtype=np.float32) * .1)
    state = TranscriptState()
    result = await transcription.transcribe_chunk(b"stub audio", 0, 4, state)
    assert result.text == "Hello coffee shop"
    assert captured["temperature"] == 0.0
    assert captured["best_of"] == 1
    assert captured["condition_on_previous_text"] is False
    assert captured["max_new_tokens"] == 96
