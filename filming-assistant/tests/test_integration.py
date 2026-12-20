"""
End-to-end tests against the FastAPI app: HTTP session/plan/clip endpoints
plus the live websocket channel (frames, audio, control messages, review
triggers). Runs with Claude in mock mode (no ANTHROPIC_API_KEY in this
sandbox) and exercises graceful degradation when the whisper model can't be
downloaded (no Hugging Face egress here) -- both are real failure paths the
app must survive without crashing a session, matching the reliability
requirements in the spec.

Browser-only behaviour (camera/mic permission prompts, MediaRecorder) can't
be driven from here; see README.md for what was and wasn't verified.
"""
import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import pytest
from starlette.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from app import config, activity
    # Synthetic audio isolates legacy orchestration tests from actual VAD.
    monkeypatch.setattr(activity, "speech_regions", lambda pcm: [{"start": 0, "end": len(pcm)}])
    monkeypatch.setattr(config.settings, "sessions_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "anthropic_api_key", None)
    monkeypatch.setattr(config.settings, "claude_mock", False)
    monkeypatch.setattr(config.settings, "periodic_review_interval_s", 9999.0)
    from app import claude_client
    async def local_plan(topic):
        return claude_client._mock_plan(topic), True, None
    monkeypatch.setattr(claude_client, "generate_plan", local_plan)
    from app.main import app
    with TestClient(app) as c:
        yield c


def _fake_jpeg_b64(brightness=128) -> str:
    img = np.full((120, 160, 3), brightness, dtype=np.uint8)
    cv2.rectangle(img, (10, 10), (150, 110), (0, 0, 0), 3)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _fake_webm_audio_b64(seconds=1.0, silence=True) -> str:
    with tempfile.NamedTemporaryFile(suffix=".webm") as out:
        src = "anullsrc=r=16000:cl=mono" if silence else f"sine=frequency=300:sample_rate=16000:duration={seconds}"
        cmd = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", src, "-t", str(seconds), "-c:a", "libopus", out.name,
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        return base64.b64encode(open(out.name, "rb").read()).decode("ascii")


def test_create_session_returns_mock_plan(client):
    resp = client.post("/api/session", json={"topic": "make a sandwich"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["plan_mocked"] is True
    assert len(data["plan"]) >= 1
    assert data["current_step_index"] == 0


def test_create_session_requires_topic(client):
    resp = client.post("/api/session", json={"topic": "  "})
    assert resp.status_code == 400


def test_get_session_roundtrip(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    resp = client.get(f"/api/session/{created['session_id']}")
    assert resp.status_code == 200
    assert resp.json()["topic"] == "x"


def test_get_unknown_session_404(client):
    resp = client.get("/api/session/does-not-exist")
    assert resp.status_code == 404


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["claude_configured"] is False


def _complete_current(client, sid, step_index=None):
    """Helper: complete the session's CURRENT step/attempt (as the real
    frontend does -- it always knows the live values), with
    manual_override=true since these tests aren't exercising the
    "needs a saved clip" requirement (see test_complete_step_* for that)."""
    state = client.get(f"/api/session/{sid}").json()
    if step_index is None:
        step_index = state["current_step_index"]
    return client.post(
        f"/api/session/{sid}/step/complete",
        params={"step_index": step_index, "attempt_id": state["current_attempt_id"], "manual_override": "true"},
    )


def test_step_complete_retry_advance_flow(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    n_steps = len(created["plan"])

    r = _complete_current(client, sid)
    assert r.status_code == 200

    r = client.post(f"/api/session/{sid}/step/retry")
    assert r.status_code == 200

    # Walk through every step; the last advance should report finished.
    for i in range(n_steps):
        _complete_current(client, sid)
        r = client.post(f"/api/session/{sid}/step/advance")
        body = r.json()
        if i < n_steps - 1:
            assert body["advanced"] is True
        else:
            assert body["advanced"] is False
            assert body["finished"] is True


def test_clip_upload_list_download_delete(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]

    fake_video = b"fake-webm-bytes-not-real-video"
    resp = client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "0", "step_title": "Intro"},
        files={"file": ("clip.webm", fake_video, "video/webm")},
    )
    assert resp.status_code == 200
    filename = resp.json()["filename"]

    listing = client.get(f"/api/session/{sid}/clips").json()
    assert len(listing) == 1
    assert listing[0]["filename"] == filename

    download = client.get(f"/api/session/{sid}/clips/{filename}")
    assert download.status_code == 200
    assert download.content == fake_video

    deleted = client.delete(f"/api/session/{sid}/clips/{filename}")
    assert deleted.status_code == 200
    assert client.get(f"/api/session/{sid}/clips").json() == []


def test_clip_download_missing_is_404(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    resp = client.get(f"/api/session/{sid}/clips/does-not-exist.webm")
    assert resp.status_code == 404


def test_clip_path_traversal_is_contained(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    # os.path.basename strips any directory component, so this must 404
    # rather than reach outside the session's clips directory.
    resp = client.get(f"/api/session/{sid}/clips/..%2F..%2F..%2Fetc%2Fpasswd")
    assert resp.status_code == 404


def test_websocket_frame_produces_quality_signal(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "connected"

        ws.send_text(json.dumps({"type": "frame", "ts": time.time(), "data": _fake_jpeg_b64(10)}))
        msg = ws.receive_json()
        assert msg["type"] == "quality"
        assert "brightness" in msg


def test_websocket_unknown_session_closes(client):
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/session/does-not-exist") as ws:
            ws.receive_text()


def test_websocket_review_request_returns_mocked_review(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()  # connected
        ws.send_text(json.dumps({"type": "recording_state", "active": True}))
        ws.send_text(json.dumps({"type": "request_review"}))

        seen_types = []
        review = None
        for _ in range(5):
            msg = ws.receive_json()
            seen_types.append(msg["type"])
            if msg["type"] == "review":
                review = msg
                break
        assert "review_status" in seen_types or review is not None
        assert review is not None
        assert review["mocked"] is True
        assert review["status"] == "uncertain"


def test_websocket_audio_chunk_reports_unavailable_model_gracefully(client, monkeypatch):
    from app import transcription
    async def unavailable():
        raise transcription.TranscriptionUnavailable("test model unavailable")
    monkeypatch.setattr(transcription, "get_model", unavailable)
    # No egress to Hugging Face in this sandbox -> model load fails -> the
    # session must report transcript_status unavailable rather than crash.
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()  # connected
        ws.send_json({"type": "recording_state", "active": True, "start_request_id": 1})
        started = ws.receive_json()
        ws.send_json({"type": "capture_started", "step_index": 0,
                      "attempt_id": started["attempt_id"], "start_request_id": 1})
        assert ws.receive_json()["type"] == "recording_confirmed"
        audio_b64 = _fake_webm_audio_b64(seconds=1.0, silence=True)
        ws.send_text(json.dumps({
            "type": "audio_chunk", "start_ts": 0.0, "end_ts": 1.0, "data": audio_b64,
            "step_index": 0, "attempt_id": started["attempt_id"],
        }))
        msg = ws.receive_json()
        assert msg["type"] == "transcript_status"
        # Either explicitly unavailable, or (if a model happens to be cached
        # already) silently produced no segment -- both are non-crashing.
        if "available" in msg:
            assert msg["available"] is False


def test_websocket_survives_frame_burst_without_blocking(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()  # connected
        jpeg = _fake_jpeg_b64(128)
        # Fire far more frames than the bounded queue can hold; the server
        # must drop older ones rather than deadlock or crash.
        for i in range(25):
            ws.send_text(json.dumps({"type": "frame", "ts": time.time(), "data": jpeg}))
        # We should still get at least one quality message back promptly.
        msg = ws.receive_json()
        assert msg["type"] == "quality"


def test_websocket_malformed_message_does_not_crash_session(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        ws.send_text("this is not json")
        ws.send_text(json.dumps({"type": "unknown_type", "foo": "bar"}))
        # Session should still respond normally afterwards.
        ws.send_text(json.dumps({"type": "frame", "ts": time.time(), "data": _fake_jpeg_b64(128)}))
        msg = ws.receive_json()
        assert msg["type"] == "quality"


# --- attempt isolation -------------------------------------------------

def test_recording_state_assigns_fresh_attempt_id_each_time(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()  # connected
        ws.send_text(json.dumps({"type": "recording_state", "active": True}))
        first = ws.receive_json()
        assert first["type"] == "attempt_started"
        assert first["step_index"] == 0

        ws.send_text(json.dumps({"type": "recording_state", "active": False}))
        ws.send_text(json.dumps({"type": "recording_state", "active": True}))
        second = ws.receive_json()
        assert second["type"] == "attempt_started"
        assert second["attempt_id"] != first["attempt_id"]


def test_attempt_started_echoes_start_request_id_verbatim(client):
    """Regression test for the Phase 5 correlated start handshake: the
    frontend relies on the backend echoing start_request_id EXACTLY as
    sent, since that -- not step_index or attempt_id alone -- is what lets
    it tell two different recording-start requests on the same step apart.
    Confirms the real websocket handler (not a mock) does this, including
    across two requests in a row, each getting its OWN id echoed back
    (never the other's)."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()  # connected

        ws.send_text(json.dumps({
            "type": "recording_state", "active": True,
            "step_index": 0, "start_request_id": 111,
        }))
        first = ws.receive_json()
        assert first["type"] == "attempt_started"
        assert first["start_request_id"] == 111

        ws.send_text(json.dumps({"type": "recording_state", "active": False}))
        ws.send_text(json.dumps({
            "type": "recording_state", "active": True,
            "step_index": 0, "start_request_id": 222,
        }))
        second = ws.receive_json()
        assert second["type"] == "attempt_started"
        assert second["start_request_id"] == 222
        assert second["attempt_id"] != first["attempt_id"]


def test_stale_attempt_frame_is_dropped_before_analysis(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()  # connected

        # A frame tagged with an attempt_id that doesn't match the
        # session's current one (which starts at 0, so anything nonzero is
        # already stale) must produce no quality message at all.
        ws.send_text(json.dumps({
            "type": "frame", "ts": time.time(), "step_index": 0, "attempt_id": 999,
            "data": _fake_jpeg_b64(128),
        }))
        # Prove nothing was queued from the stale frame: the very next
        # message must be the pong for this ping, not a leftover "quality".
        ws.send_text(json.dumps({"type": "ping"}))
        msg = ws.receive_json()
        assert msg["type"] == "pong"


def test_stale_attempt_audio_is_dropped_before_transcription(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()  # connected
        ws.send_text(json.dumps({
            "type": "audio_chunk", "start_ts": 0.0, "end_ts": 1.0,
            "step_index": 0, "attempt_id": 999,
            "data": _fake_webm_audio_b64(seconds=1.0, silence=True),
        }))
        ws.send_text(json.dumps({"type": "ping"}))
        msg = ws.receive_json()
        assert msg["type"] == "pong"  # no transcript_status from the stale chunk


def test_frame_and_audio_tagged_with_current_attempt_are_processed(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()  # connected
        ws.send_text(json.dumps({
            "type": "frame", "ts": time.time(), "step_index": 0, "attempt_id": 0,
            "data": _fake_jpeg_b64(128),
        }))
        msg = ws.receive_json()
        assert msg["type"] == "quality"  # attempt_id 0 matches the fresh session's current attempt


# --- automatic step completion -----------------------------------------

def test_auto_complete_never_fires_for_mocked_review(client):
    # This fixture has no Claude API key -> every review is mocked, and a
    # mocked review must NEVER trigger automatic completion.
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "recording_state", "active": True}))
        ws.receive_json()  # attempt_started
        ws.send_text(json.dumps({"type": "request_review"}))
        seen = []
        for _ in range(5):
            msg = ws.receive_json()
            seen.append(msg["type"])
            if msg["type"] == "review":
                assert msg["mocked"] is True
                break
        assert "auto_action" not in seen


def test_auto_complete_fires_on_real_complete_review(client, monkeypatch):
    from app import claude_client as cc

    async def fake_request_review(**kwargs):
        return cc.ReviewResult(
            observation="Topic was clearly stated on camera.",
            status="complete",
            instruction="Nice, moving on.",
            needs_confirmation=False,
            mocked=False,
        )

    monkeypatch.setattr(cc, "request_review", fake_request_review)
    monkeypatch.setattr("app.main.settings.anthropic_api_key", "fake-key-for-this-test")
    monkeypatch.setattr("app.main.settings.claude_mock", False)

    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    from app.main import manager
    session = manager.get(sid)
    session.current_step().evaluation_mode = "visual"
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "recording_state", "active": True}))
        attempt_msg = ws.receive_json()
        assert attempt_msg["type"] == "attempt_started"
        session.confirm_capture_started(0, session.current_attempt_id, None)
        session.add_recent_frame(time.time(), b"test-frame")
        ws.send_text(json.dumps({"type": "request_review"}))

        review = None
        auto_action = None
        for _ in range(5):
            msg = ws.receive_json()
            if msg["type"] == "review":
                review = msg
            elif msg["type"] == "auto_action":
                auto_action = msg
                break
        assert review is not None and review["status"] == "complete" and review["mocked"] is False
        assert auto_action is not None
        assert auto_action["action"] == "stop_and_complete"
        assert auto_action["step_index"] == 0
        assert auto_action["attempt_id"] == attempt_msg["attempt_id"]


def test_auto_complete_does_not_fire_twice_for_the_same_attempt(client, monkeypatch):
    from app import claude_client as cc

    async def fake_request_review(**kwargs):
        return cc.ReviewResult(
            observation="still looks complete",
            status="complete",
            instruction="done",
            needs_confirmation=False,
            mocked=False,
        )

    monkeypatch.setattr(cc, "request_review", fake_request_review)
    monkeypatch.setattr("app.main.settings.anthropic_api_key", "fake-key-for-this-test")
    monkeypatch.setattr("app.main.settings.claude_mock", False)

    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    from app.main import manager
    session = manager.get(sid)
    session.current_step().evaluation_mode = "visual"
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "recording_state", "active": True}))
        ws.receive_json()  # attempt_started

        session.confirm_capture_started(0, session.current_attempt_id, None)
        session.add_recent_frame(time.time(), b"test-frame")
        auto_action_count = 0
        for request_n in range(2):
            ws.send_text(json.dumps({"type": "request_review"}))
            for _ in range(5):
                msg = ws.receive_json()
                if msg["type"] == "auto_action":
                    auto_action_count += 1
                    break
                if msg["type"] == "review":
                    break
        assert auto_action_count == 1, "the same attempt must only trigger auto-complete once"


def test_auto_complete_never_fires_for_uncertain_status(client, monkeypatch):
    from app import claude_client as cc

    async def fake_request_review(**kwargs):
        return cc.ReviewResult(
            observation="can't tell from these frames",
            status="uncertain",
            instruction="keep going",
            needs_confirmation=True,
            mocked=False,
        )

    monkeypatch.setattr(cc, "request_review", fake_request_review)
    monkeypatch.setattr("app.main.settings.anthropic_api_key", "fake-key-for-this-test")
    monkeypatch.setattr("app.main.settings.claude_mock", False)

    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"type": "recording_state", "active": True}))
        ws.receive_json()  # attempt_started
        ws.send_text(json.dumps({"type": "request_review"}))
        seen_types = []
        for _ in range(5):
            msg = ws.receive_json()
            seen_types.append(msg["type"])
            if msg["type"] == "review":
                break
        assert "auto_action" not in seen_types


# --- Phase 6: recording-start handshake (preparing vs confirmed) --------
#
# These are the real, end-to-end counterpart to test_session.py's unit
# tests: they drive the actual websocket handler (not SessionState
# directly) and specifically check that NO automatic review-related
# message (review_status/review/auto_action) is ever emitted unless the
# browser's capture_started confirmation actually validated. Every case
# sends a frame whose scene_changed is guaranteed True (the first frame of
# a fresh attempt always is -- see vision.py's _scene_diff), which is
# exactly the condition that triggers an automatic "visual_change" review
# when recording really is confirmed-active. If recording_active ever
# incorrectly became True from a mere acknowledgement, these would fail by
# producing a review when none should happen.

def test_missing_confirmation_produces_zero_automatic_review(client):
    """The exact bug this revision fixes: an acknowledged (attempt_started)
    but never-confirmed recording start -- whether because the browser's
    own ack timed out, the user never got around to it, or anything else --
    must never let an automatic review fire, even when a textbook
    scene-change frame arrives."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()  # connected
        ws.send_text(json.dumps({
            "type": "recording_state", "active": True,
            "step_index": 0, "start_request_id": 1,
        }))
        started = ws.receive_json()
        assert started["type"] == "attempt_started"
        attempt_id = started["attempt_id"]

        # Deliberately no "capture_started" sent.
        ws.send_text(json.dumps({
            "type": "frame", "ts": time.time(), "step_index": 0, "attempt_id": attempt_id,
            "data": _fake_jpeg_b64(200),
        }))
        quality_msg = ws.receive_json()
        assert quality_msg["type"] == "quality"
        assert quality_msg["scene_changed"] is True  # confirms this WOULD have triggered a review if active

        ws.send_text(json.dumps({"type": "ping"}))
        msg = ws.receive_json()
        assert msg["type"] == "pong"  # nothing review-related arrived in between


def test_timed_out_start_produces_zero_automatic_review_even_if_retried(client):
    """Models the frontend's own start-ack-timeout path: the user's start
    request is acknowledged, nothing ever confirms it (simulating a timeout
    or a cancel), and a second start is then tried on the same step. Only
    the SECOND attempt's own confirmation may ever enable a review -- the
    first (abandoned) one must produce zero automatic calls at any point."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({
            "type": "recording_state", "active": True,
            "step_index": 0, "start_request_id": 1,
        }))
        first = ws.receive_json()
        first_attempt = first["attempt_id"]

        # Simulate the frontend's own timeout/cancel: tell the backend to
        # stop/cancel (as cancelPendingRecordingStart does), then retry.
        ws.send_text(json.dumps({"type": "recording_state", "active": False}))
        ws.send_text(json.dumps({
            "type": "recording_state", "active": True,
            "step_index": 0, "start_request_id": 2,
        }))
        second = ws.receive_json()
        second_attempt = second["attempt_id"]
        assert second_attempt != first_attempt

        # The FIRST (abandoned) attempt's belated confirmation must be
        # rejected -- it is not the currently pending request.
        ws.send_text(json.dumps({
            "type": "capture_started", "step_index": 0,
            "attempt_id": first_attempt, "start_request_id": 1,
        }))
        ws.send_text(json.dumps({
            "type": "frame", "ts": time.time(), "step_index": 0, "attempt_id": second_attempt,
            "data": _fake_jpeg_b64(200),
        }))
        quality_msg = ws.receive_json()
        assert quality_msg["type"] == "quality"
        assert quality_msg["scene_changed"] is True

        ws.send_text(json.dumps({"type": "ping"}))
        msg = ws.receive_json()
        assert msg["type"] == "pong"  # no "recording_confirmed"/review ever appeared


def test_capture_failed_cancels_preparation_and_produces_zero_automatic_review(client):
    """If the browser's own capture call (getUserMedia/MediaRecorder) fails,
    it reports capture_failed; the backend must cancel that preparation and
    never let it enable a review -- and a late, stale capture_started for
    the now-cancelled request must also be rejected."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({
            "type": "recording_state", "active": True,
            "step_index": 0, "start_request_id": 3,
        }))
        started = ws.receive_json()
        attempt_id = started["attempt_id"]

        ws.send_text(json.dumps({
            "type": "capture_failed", "step_index": 0, "attempt_id": attempt_id,
            "start_request_id": 3, "reason": "NotAllowedError: permission revoked",
        }))
        # A late, stale confirmation for the now-cancelled preparation.
        ws.send_text(json.dumps({
            "type": "capture_started", "step_index": 0,
            "attempt_id": attempt_id, "start_request_id": 3,
        }))

        ws.send_text(json.dumps({
            "type": "frame", "ts": time.time(), "step_index": 0, "attempt_id": attempt_id,
            "data": _fake_jpeg_b64(200),
        }))
        quality_msg = ws.receive_json()
        assert quality_msg["type"] == "quality"
        assert quality_msg["scene_changed"] is True

        ws.send_text(json.dumps({"type": "ping"}))
        msg = ws.receive_json()
        assert msg["type"] == "pong"


def test_disconnect_clears_preparation_so_a_late_confirmation_is_rejected(client):
    """A disconnected browser cannot reliably tell the backend to cancel --
    the backend must clear a pending preparation on disconnect itself
    (session.stop_recording() in the websocket handler's finally block), so
    a very late confirmation that arrives after reconnecting has nothing
    left to match, and no automatic review can ever result from it."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws1:
        ws1.receive_json()
        ws1.send_text(json.dumps({
            "type": "recording_state", "active": True,
            "step_index": 0, "start_request_id": 9,
        }))
        started = ws1.receive_json()
        attempt_id = started["attempt_id"]
    # ws1's "with" block exits here: a clean disconnect. The handler's
    # finally block runs session.stop_recording(), clearing the pending
    # preparation (the session object itself persists across reconnects).

    with client.websocket_connect(f"/ws/session/{sid}") as ws2:
        ws2.receive_json()
        ws2.send_text(json.dumps({
            "type": "capture_started", "step_index": 0,
            "attempt_id": attempt_id, "start_request_id": 9,
        }))
        ws2.send_text(json.dumps({
            "type": "frame", "ts": time.time(), "step_index": 0, "attempt_id": attempt_id,
            "data": _fake_jpeg_b64(200),
        }))
        quality_msg = ws2.receive_json()
        assert quality_msg["type"] == "quality"
        assert quality_msg["scene_changed"] is True

        ws2.send_text(json.dumps({"type": "ping"}))
        msg = ws2.receive_json()
        assert msg["type"] == "pong"


def test_capture_started_confirms_and_enables_automatic_review(client, monkeypatch):
    """The other half of the fix: once the browser's capture_started message
    validates against the EXACT pending (step_index, attempt_id,
    start_request_id), recording_active flips True and the same kind of
    scene-change frame DOES trigger a real, automatic "visual_change"
    review -- confirming this isn't simply "reviews never fire again"."""
    from app import claude_client as cc

    async def fake_request_review(**kwargs):
        return cc.ReviewResult(
            observation="subject centered and well lit", status="incomplete",
            instruction="keep going", needs_confirmation=False, mocked=False,
        )

    monkeypatch.setattr(cc, "request_review", fake_request_review)
    monkeypatch.setattr("app.main.settings.anthropic_api_key", "fake-key-for-this-test")
    monkeypatch.setattr("app.main.settings.claude_mock", False)

    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    from app.main import manager
    session = manager.get(sid)
    session.current_step().evaluation_mode = "visual"
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({
            "type": "recording_state", "active": True,
            "step_index": 0, "start_request_id": 7,
        }))
        started = ws.receive_json()
        attempt_id = started["attempt_id"]

        ws.send_text(json.dumps({
            "type": "capture_started", "step_index": 0,
            "attempt_id": attempt_id, "start_request_id": 7,
        }))
        confirmed = ws.receive_json()
        assert confirmed["type"] == "recording_confirmed"
        assert confirmed["attempt_id"] == attempt_id

        ws.send_text(json.dumps({
            "type": "frame", "ts": time.time(), "step_index": 0, "attempt_id": attempt_id,
            "data": _fake_jpeg_b64(200),
        }))
        seen_types = []
        review_seen = False
        for _ in range(6):
            msg = ws.receive_json()
            seen_types.append(msg["type"])
            if msg["type"] == "review":
                review_seen = True
                assert msg["trigger"] == "visual_change"
                break
        assert review_seen, f"expected an automatic visual_change review, saw: {seen_types}"


def test_server_side_prepare_expiry_rejects_late_confirmation(client, monkeypatch):
    """Server-side backstop (independent of any message from the browser,
    which cannot be relied on to ever send one): a preparation that sits
    unconfirmed past recording_prepare_timeout_s is expired by
    _prepare_expiry_loop on its own, and a confirmation that then arrives
    late has nothing left to match."""
    from app import config, activity
    # Synthetic audio isolates legacy orchestration tests from actual VAD.
    monkeypatch.setattr(activity, "speech_regions", lambda pcm: [{"start": 0, "end": len(pcm)}])
    monkeypatch.setattr(config.settings, "recording_prepare_timeout_s", 0.05)

    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({
            "type": "recording_state", "active": True,
            "step_index": 0, "start_request_id": 1,
        }))
        started = ws.receive_json()
        attempt_id = started["attempt_id"]

        expired = ws.receive_json()
        assert expired["type"] == "recording_prepare_expired"
        assert expired["attempt_id"] == attempt_id

        # The now-expired preparation's confirmation has nothing to match.
        ws.send_text(json.dumps({
            "type": "capture_started", "step_index": 0,
            "attempt_id": attempt_id, "start_request_id": 1,
        }))
        ws.send_text(json.dumps({"type": "ping"}))
        msg = ws.receive_json()
        assert msg["type"] == "pong"  # no "recording_confirmed" ever arrived


# --- step lifecycle guards ----------------------------------------------

def test_advance_requires_completion_first(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    resp = client.post(f"/api/session/{sid}/step/advance")
    assert resp.status_code == 409


def test_complete_step_is_idempotent_via_api(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    r1 = client.post(
        f"/api/session/{sid}/step/complete",
        params={"step_index": 0, "attempt_id": 0, "manual_override": "true"},
    )
    assert r1.json()["changed"] is True
    r2 = client.post(
        f"/api/session/{sid}/step/complete",
        params={"step_index": 0, "attempt_id": 0, "manual_override": "true"},
    )
    assert r2.json()["changed"] is False


def test_complete_step_rejects_unrelated_attempt_id_via_api(client):
    """Regression test for requirement #4: the API used to accept
    completion with an attempt_id that had nothing to do with the session's
    actual current attempt. It must now require the CURRENT (step_index,
    attempt_id), and reject (409) anything else -- manual_override does not
    change this, since it only ever bypasses the "needs a saved clip"
    check, never the identity check."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    unrelated_attempt_id = 9999  # the session's real current_attempt_id is 0
    resp = client.post(
        f"/api/session/{sid}/step/complete",
        params={"step_index": 0, "attempt_id": unrelated_attempt_id, "manual_override": "true"},
    )
    assert resp.status_code == 409
    # Confirm nothing was actually completed.
    state = client.get(f"/api/session/{sid}").json()
    assert state["steps_completed"][0] is False


def test_complete_step_without_manual_override_requires_saved_clip(client):
    """Regression test for requirement #4: completion must confirm a
    successfully saved clip exists before accepting it, even when the
    step_index/attempt_id are exactly correct."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]

    # Correct step/attempt, but no clip has been uploaded -> rejected.
    resp = client.post(f"/api/session/{sid}/step/complete", params={"step_index": 0, "attempt_id": 0})
    assert resp.status_code == 409
    assert "clip" in resp.json()["detail"].lower()

    # Upload a real clip for this attempt, then the same request succeeds.
    client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "0", "step_title": "Intro", "attempt_id": "0"},
        files={"file": ("clip.webm", b"real-clip-bytes", "video/webm")},
    )
    resp = client.post(f"/api/session/{sid}/step/complete", params={"step_index": 0, "attempt_id": 0})
    assert resp.status_code == 200
    assert resp.json()["changed"] is True


def test_concurrent_uploads_for_same_attempt_never_duplicate(client):
    """Regression test for requirement #4's concurrency requirement: two
    'concurrent' uploads for the exact same attempt_id must never both
    write a file -- exactly one write happens, and the other gets back the
    idempotent duplicate response, however the requests are interleaved."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]

    async def _run():
        from app.main import upload_clip
        from starlette.datastructures import UploadFile
        import io

        async def one_upload():
            f = UploadFile(filename="clip.webm", file=io.BytesIO(b"race-bytes"))
            return await upload_clip(sid, step_index=0, step_title="Intro", attempt_id=0, file=f)

        results = await asyncio.gather(one_upload(), one_upload())
        return results

    results = asyncio.run(_run())
    duplicates = [r for r in results if r.get("duplicate")]
    fresh = [r for r in results if not r.get("duplicate")]
    assert len(fresh) == 1 and len(duplicates) == 1

    listing = client.get(f"/api/session/{sid}/clips").json()
    assert len(listing) == 1  # never two files for the same attempt


# --- reliable uploads ----------------------------------------------------

def test_clip_upload_with_duplicate_attempt_id_is_idempotent(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    video_bytes = b"fake-video-bytes"

    r1 = client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "0", "step_title": "Intro", "attempt_id": "0"},
        files={"file": ("clip.webm", video_bytes, "video/webm")},
    )
    assert r1.status_code == 200
    assert r1.json()["duplicate"] is False

    r2 = client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "0", "step_title": "Intro", "attempt_id": "0"},
        files={"file": ("clip.webm", video_bytes, "video/webm")},
    )
    assert r2.status_code == 200
    assert r2.json()["duplicate"] is True
    assert r2.json()["filename"] == r1.json()["filename"]

    listing = client.get(f"/api/session/{sid}/clips").json()
    assert len(listing) == 1  # no duplicate file was written


def test_clip_upload_preserves_mp4_extension_for_safari_style_clients(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    resp = client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "0", "step_title": "Intro"},
        files={"file": ("clip.mp4", b"fake-mp4-bytes", "video/mp4")},
    )
    assert resp.status_code == 200
    assert resp.json()["filename"].endswith(".mp4")


def test_clip_upload_failed_save_reports_error_and_does_not_mark_uploaded(client, monkeypatch):
    # Simulates a disk/IO failure while saving a clip (e.g. disk full, or
    # (on Windows) the destination briefly locked by another process). The
    # upload must fail loudly (500) rather than silently losing the
    # recording or marking the attempt as successfully uploaded -- the
    # frontend relies on exactly this to retain the clip and offer retry.
    import os as os_module
    from app import main as main_module

    def _raising_replace(*args, **kwargs):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(os_module, "replace", _raising_replace)

    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    resp = client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "0", "step_title": "Intro", "attempt_id": "0"},
        files={"file": ("clip.webm", b"some-real-looking-video-bytes", "video/webm")},
    )
    assert resp.status_code == 500

    session = main_module.manager.get(sid)
    assert not session.is_clip_uploaded(0, 0)  # not marked as successfully saved
    # No partial/leftover file should be left behind as a finished clip.
    listing = client.get(f"/api/session/{sid}/clips").json()
    assert listing == []


def test_clip_upload_rejects_empty_file(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    resp = client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "0", "step_title": "Intro"},
        files={"file": ("clip.webm", b"", "video/webm")},
    )
    assert resp.status_code == 400


# --- config / misc --------------------------------------------------------

def test_client_config_reflects_settings(client, monkeypatch):
    from app import config, activity
    # Synthetic audio isolates legacy orchestration tests from actual VAD.
    monkeypatch.setattr(activity, "speech_regions", lambda pcm: [{"start": 0, "end": len(pcm)}])
    monkeypatch.setattr(config.settings, "frame_sample_interval_ms", 777)
    monkeypatch.setattr(config.settings, "audio_chunk_seconds", 3.5)
    resp = client.get("/api/client-config")
    body = resp.json()
    assert body["frame_sample_interval_ms"] == 777
    assert body["audio_chunk_ms"] == 3500


def test_access_token_protection(client, monkeypatch):
    from app import config, activity
    # Synthetic audio isolates legacy orchestration tests from actual VAD.
    monkeypatch.setattr(activity, "speech_regions", lambda pcm: [{"start": 0, "end": len(pcm)}])
    monkeypatch.setattr(config.settings, "access_token", "s3cr3t")

    denied = client.get("/api/health")
    assert denied.status_code == 401

    with_header = client.get("/api/health", headers={"X-Access-Token": "s3cr3t"})
    assert with_header.status_code == 200

    with_query = client.get("/api/health?token=s3cr3t")
    assert with_query.status_code == 200

    wrong = client.get("/api/health", headers={"X-Access-Token": "nope"})
    assert wrong.status_code == 401


def test_access_token_not_required_when_unset(client):
    # Default state (no ACCESS_TOKEN configured): everything just works.
    resp = client.get("/api/health")
    assert resp.status_code == 200


# --- requirement #2: authenticated clip playback/download, with seeking ---

def test_clip_download_requires_token_when_access_protected(client, monkeypatch):
    """Regression test for requirement #2: a plain, unauthenticated GET to a
    clip's URL (exactly what a <video src=...> or <a href=...> issues --
    neither can attach a custom header) must be rejected when ACCESS_TOKEN
    is set, and must succeed once the token travels as a query parameter
    (exactly what the frontend's clipUrl() helper now appends)."""
    from app import config, activity
    # Synthetic audio isolates legacy orchestration tests from actual VAD.
    monkeypatch.setattr(activity, "speech_regions", lambda pcm: [{"start": 0, "end": len(pcm)}])
    monkeypatch.setattr(config.settings, "access_token", "s3cr3t")

    created = client.post(
        "/api/session", json={"topic": "x"}, headers={"X-Access-Token": "s3cr3t"},
    ).json()
    sid = created["session_id"]
    upload = client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "0", "step_title": "Intro"},
        files={"file": ("clip.webm", b"some-video-bytes-here", "video/webm")},
        headers={"X-Access-Token": "s3cr3t"},
    )
    assert upload.status_code == 200
    filename = upload.json()["filename"]

    # Exactly what a bare <video src> / <a href> would send: no header, no
    # query param -- must be rejected, not silently served.
    no_token = client.get(f"/api/session/{sid}/clips/{filename}")
    assert no_token.status_code == 401

    # What the frontend's clipUrl() now produces: the token as a query
    # param. This is the actual fix -- a native browser request can carry
    # this (it's part of the URL), unlike a custom header.
    with_token = client.get(f"/api/session/{sid}/clips/{filename}?token=s3cr3t")
    assert with_token.status_code == 200
    assert with_token.content == b"some-video-bytes-here"


def test_clip_download_supports_range_requests_for_seeking(client, monkeypatch):
    """Regression test for requirement #2's "including video seeking" part:
    a video element seeks by issuing byte-Range GET requests against the
    SAME src URL -- which must still carry the token (it does, since it's
    part of the URL) and must get back a real partial-content response, not
    the whole file or an error."""
    from app import config, activity
    # Synthetic audio isolates legacy orchestration tests from actual VAD.
    monkeypatch.setattr(activity, "speech_regions", lambda pcm: [{"start": 0, "end": len(pcm)}])
    monkeypatch.setattr(config.settings, "access_token", "s3cr3t")

    created = client.post(
        "/api/session", json={"topic": "x"}, headers={"X-Access-Token": "s3cr3t"},
    ).json()
    sid = created["session_id"]
    body = b"0123456789" * 100  # 1000 bytes, long enough to meaningfully range over
    upload = client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "0", "step_title": "Intro"},
        files={"file": ("clip.webm", body, "video/webm")},
        headers={"X-Access-Token": "s3cr3t"},
    )
    filename = upload.json()["filename"]

    resp = client.get(
        f"/api/session/{sid}/clips/{filename}?token=s3cr3t",
        headers={"Range": "bytes=100-199"},
    )
    assert resp.status_code == 206
    assert resp.content == body[100:200]
    assert resp.headers.get("content-range") == f"bytes 100-199/{len(body)}"


# --- Phase 6: session recovery (GET /api/session/{id} + clip listing/
# deletion as the frontend's recovery screen uses them) --------------------

def test_recovery_endpoint_works_after_a_simulated_server_restart(client):
    """The actual endpoint the frontend's session-recovery screen calls
    (GET /api/session/{id}) must reflect the session's real state even
    after it has fallen out of the in-memory cache entirely (simulating a
    server restart) -- reloaded from the persisted meta.json, not merely
    "still there because the process never stopped"."""
    created = client.post("/api/session", json={"topic": "make coffee"}).json()
    sid = created["session_id"]

    from app.main import manager as mgr
    # Simulate a server restart: the session is gone from memory (disk is
    # unaffected) -- manager.get() must lazily reload it, exactly as
    # load_all_from_disk does for every session at real startup.
    assert sid in mgr._sessions
    del mgr._sessions[sid]

    resp = client.get(f"/api/session/{sid}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["session_id"] == sid
    assert data["topic"] == "make coffee"
    assert data["recovered"] is True
    assert len(data["plan"]) >= 1
    assert data["steps_completed"] == [False] * len(data["plan"])

    # The clip list for a recovered session must also work (it will
    # normally be empty here, but the ENDPOINT itself must not error).
    clips_resp = client.get(f"/api/session/{sid}/clips")
    assert clips_resp.status_code == 200
    assert clips_resp.json() == []


def test_recovery_endpoint_reflects_completed_steps_after_restart(client):
    """A step completed and advanced past BEFORE the simulated restart must
    still show as completed afterwards -- recovery must never look like a
    fresh, un-started session."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    client.post(f"/api/session/{sid}/step/complete?step_index=0&attempt_id=0&manual_override=true")
    client.post(f"/api/session/{sid}/step/advance")

    from app.main import manager as mgr
    del mgr._sessions[sid]

    resp = client.get(f"/api/session/{sid}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["current_step_index"] == 1
    assert data["steps_completed"][0] is True


def test_recovery_endpoint_requires_token_when_access_protected(client, monkeypatch):
    """Regression test tying access-token protection (already verified
    generically via /api/health) specifically to the session-recovery
    endpoint the frontend actually calls."""
    from app import config, activity
    # Synthetic audio isolates legacy orchestration tests from actual VAD.
    monkeypatch.setattr(activity, "speech_regions", lambda pcm: [{"start": 0, "end": len(pcm)}])
    monkeypatch.setattr(config.settings, "access_token", "s3cr3t")

    created = client.post(
        "/api/session", json={"topic": "x"}, headers={"X-Access-Token": "s3cr3t"},
    ).json()
    sid = created["session_id"]

    no_token = client.get(f"/api/session/{sid}")
    assert no_token.status_code == 401

    wrong_token = client.get(f"/api/session/{sid}", headers={"X-Access-Token": "nope"})
    assert wrong_token.status_code == 401

    with_token = client.get(f"/api/session/{sid}", headers={"X-Access-Token": "s3cr3t"})
    assert with_token.status_code == 200
    assert with_token.json()["session_id"] == sid


def test_recovery_endpoint_404_for_a_session_that_never_existed(client, monkeypatch):
    """Distinguishing the two error cases the recovery screen must tell
    apart: a session that simply never existed (and has no meta.json to
    recover) is a clean 404 -- not a 401, not a crash -- even with access
    protection enabled."""
    from app import config, activity
    # Synthetic audio isolates legacy orchestration tests from actual VAD.
    monkeypatch.setattr(activity, "speech_regions", lambda pcm: [{"start": 0, "end": len(pcm)}])
    monkeypatch.setattr(config.settings, "access_token", "s3cr3t")

    resp = client.get("/api/session/never-existed-at-all", headers={"X-Access-Token": "s3cr3t"})
    assert resp.status_code == 404


def test_clip_listing_and_deletion_require_token_when_access_protected(client, monkeypatch):
    """Rounds out requirement #2's token protection: listing and deletion
    (the recovery screen's other two clip operations, alongside the
    already-tested download/seek) must be equally protected, not only
    download."""
    from app import config, activity
    # Synthetic audio isolates legacy orchestration tests from actual VAD.
    monkeypatch.setattr(activity, "speech_regions", lambda pcm: [{"start": 0, "end": len(pcm)}])
    monkeypatch.setattr(config.settings, "access_token", "s3cr3t")

    created = client.post(
        "/api/session", json={"topic": "x"}, headers={"X-Access-Token": "s3cr3t"},
    ).json()
    sid = created["session_id"]
    upload = client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "0", "step_title": "Intro"},
        files={"file": ("clip.webm", b"some-bytes", "video/webm")},
        headers={"X-Access-Token": "s3cr3t"},
    )
    filename = upload.json()["filename"]

    # Listing: rejected without a token, succeeds with one.
    assert client.get(f"/api/session/{sid}/clips").status_code == 401
    listed = client.get(f"/api/session/{sid}/clips", headers={"X-Access-Token": "s3cr3t"})
    assert listed.status_code == 200
    assert len(listed.json()) == 1

    # Deletion: rejected without a token (and the clip must survive that
    # rejected attempt), succeeds with one.
    denied_delete = client.delete(f"/api/session/{sid}/clips/{filename}")
    assert denied_delete.status_code == 401
    still_listed = client.get(f"/api/session/{sid}/clips", headers={"X-Access-Token": "s3cr3t"})
    assert len(still_listed.json()) == 1

    ok_delete = client.delete(f"/api/session/{sid}/clips/{filename}", headers={"X-Access-Token": "s3cr3t"})
    assert ok_delete.status_code == 200


# --- requirement #3: isolation of in-flight (not just already-stale)
# frame analysis and transcription -----------------------------------------

def test_frame_analysis_result_dropped_if_attempt_changes_mid_analysis(client, monkeypatch):
    """Regression test for requirement #3: a frame that was CURRENT at the
    moment it was queued, but whose (slow, worker-thread) local analysis
    only finishes AFTER the user has already retried, must still be
    dropped -- the consumer has to re-check attempt identity AFTER the
    await completes, not only before it starts. (This is a different, more
    subtle race than test_stale_attempt_frame_is_dropped_before_analysis
    above, which covers a frame that was ALREADY stale the moment it
    arrived.)"""
    from app import vision

    original_analyze = vision.QualityTracker.analyze

    def slow_analyze(self, img, requires_face):
        time.sleep(0.3)  # long enough for the retry below to land first
        return original_analyze(self, img, requires_face)

    monkeypatch.setattr(vision.QualityTracker, "analyze", slow_analyze)

    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()  # connected
        ws.send_text(json.dumps({
            "type": "frame", "ts": time.time(), "step_index": 0, "attempt_id": 0,
            "data": _fake_jpeg_b64(128),
        }))
        # Retry WHILE the frame above is still "analyzing" (asleep in its
        # worker thread) -- this bumps attempt_id, so when that analysis
        # finally finishes, it must be discarded rather than shown.
        r = client.post(f"/api/session/{sid}/step/retry")
        assert r.status_code == 200
        ws.send_text(json.dumps({"type": "ping"}))
        msg = ws.receive_json()
        # If the stale result had been emitted, it would have arrived
        # before this pong (the websocket is a single ordered stream) --
        # proving it never got emitted at all.
        assert msg["type"] == "pong"


def test_transcription_result_dropped_if_attempt_changes_mid_transcription(client, monkeypatch):
    """Same race as above, for the audio/transcription path."""
    from app import transcription

    async def slow_transcribe_chunk(raw_bytes, start_ts, end_ts, state):
        await asyncio.sleep(0.3)
        return transcription.TranscriptSegment(
            text="late result from an abandoned attempt", start_ts=start_ts, end_ts=end_ts,
            chunk_index=1, language="en",
        )

    monkeypatch.setattr(transcription, "transcribe_chunk", slow_transcribe_chunk)

    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({
            "type": "audio_chunk", "start_ts": 0.0, "end_ts": 1.0,
            "step_index": 0, "attempt_id": 0,
            "data": _fake_webm_audio_b64(seconds=1.0, silence=True),
        }))
        r = client.post(f"/api/session/{sid}/step/retry")
        assert r.status_code == 200
        ws.send_text(json.dumps({"type": "ping"}))
        msg = ws.receive_json()
        assert msg["type"] == "pong"  # the late "transcript" never arrived


def test_transcript_messages_are_tagged_for_frontend_staleness_filtering(client, monkeypatch):
    """The frontend keeps its own staleness guard (isCurrentMessage in
    app.js) as defense-in-depth against messages already in flight at the
    moment of a local retry/advance -- which only works if the backend
    tags every quality/transcript/transcript_status message with the
    (step_index, attempt_id) it was produced under. This is a regression
    test against silently dropping those tags again."""
    from app import transcription

    async def fast_transcribe_chunk(raw_bytes, start_ts, end_ts, state):
        return transcription.TranscriptSegment(
            text="hello", start_ts=start_ts, end_ts=end_ts, chunk_index=1, language="en",
        )

    monkeypatch.setattr(transcription, "transcribe_chunk", fast_transcribe_chunk)

    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({
            "type": "audio_chunk", "start_ts": 0.0, "end_ts": 1.0,
            "step_index": 0, "attempt_id": 0,
            "data": _fake_webm_audio_b64(seconds=1.0, silence=True),
        }))
        msg = ws.receive_json()
        assert msg["type"] == "transcript"
        assert msg["step_index"] == 0
        assert msg["attempt_id"] == 0


# --- requirement #6: pre-recording preview frames --------------------------

def test_preview_frame_produces_untagged_quality_message(client):
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()  # connected
        ws.send_text(json.dumps({"type": "preview_frame", "ts": time.time(), "data": _fake_jpeg_b64(20)}))
        msg = ws.receive_json()
        assert msg["type"] == "quality"
        assert msg["preview"] is True
        assert msg["attempt_id"] is None
        assert msg["step_index"] is None


def test_preview_frame_never_triggers_a_claude_review(client):
    """Regression test for requirement #6: pre-recording quality checks
    must never cause a (potentially paid) Claude review call -- even a big
    brightness swing between consecutive preview frames (which WOULD count
    as scene_changed on the recording path) must not start one, since
    recording_active is still False and _preview_frame_consumer never
    creates a review task at all."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        for b in (10, 250, 10, 250):
            ws.send_text(json.dumps({"type": "preview_frame", "ts": time.time(), "data": _fake_jpeg_b64(b)}))
            msg = ws.receive_json()
            assert msg["type"] == "quality"
        ws.send_text(json.dumps({"type": "ping"}))
        msg = ws.receive_json()
        assert msg["type"] == "pong"  # no "review_status"/"review" ever appeared


def test_preview_quality_state_does_not_leak_into_recording_attempt(client):
    """Regression test for requirement #6's isolation clause: the
    pre-recording preview tracker must be entirely separate from the
    attempt-isolated recording tracker, so heavy smoothed state built up
    during preview (e.g. several dark frames) can never bleed into the
    first frame of an actual recording attempt."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.receive_json()
        for _ in range(5):
            ws.send_text(json.dumps({"type": "preview_frame", "ts": time.time(), "data": _fake_jpeg_b64(5)}))
            msg = ws.receive_json()
            assert any("dark" in issue.lower() for issue in msg["issues"])

        ws.send_text(json.dumps({"type": "recording_state", "active": True}))
        started = ws.receive_json()
        assert started["type"] == "attempt_started"
        attempt_id = started["attempt_id"]

        # First RECORDING frame is bright -- the recording tracker's EMA
        # must start fresh (a brand-new QualityTracker, per start_new_attempt),
        # not inherit the preview tracker's dark average.
        ws.send_text(json.dumps({
            "type": "frame", "ts": time.time(), "step_index": 0, "attempt_id": attempt_id,
            "data": _fake_jpeg_b64(200),
        }))
        msg = ws.receive_json()
        assert msg["type"] == "quality"
        assert msg["preview"] is False
        assert not any("dark" in issue.lower() for issue in msg["issues"])


# --- regression tests: fix #4 (step/attempt validation at upload) --------

def test_upload_rejects_step_index_mismatched_with_current_attempt(client):
    """Regression test for Phase 3 fix #4. Reproduces the reported failure:
    an upload tagged with a step_index that does not belong to the
    session's actual current step (here 99, when the real current step is
    0) must be rejected outright, even though its attempt_id (0) matches the
    session's real current attempt_id -- attempt_id alone is not enough
    identity to accept an upload on, since it is a session-wide counter, not
    scoped to one step."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]

    resp = client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "99", "step_title": "Bogus", "attempt_id": "0"},
        files={"file": ("clip.webm", b"mislabeled-bytes", "video/webm")},
    )
    assert resp.status_code == 409

    from app import main as main_module
    session = main_module.manager.get(sid)
    assert not session.is_clip_uploaded(0, 0)
    assert not session.is_clip_uploaded(99, 0)
    # No file should have been written for the rejected upload.
    listing = client.get(f"/api/session/{sid}/clips").json()
    assert listing == []


def test_mislabeled_upload_cannot_satisfy_a_different_steps_completion(client):
    """End-to-end reproduction of the exact reported scenario: a clip
    uploaded with the wrong step_index must not be usable to complete some
    OTHER step/attempt pair, even one that matches the session's real
    current state. The /clips endpoint now rejects the mismatched upload
    before it is ever saved (previous test), so completing the real current
    step/attempt correctly still requires its OWN real upload."""
    created = client.post("/api/session", json={"topic": "x"}).json()
    sid = created["session_id"]

    # The mislabeled upload is rejected...
    bad = client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "99", "step_title": "Bogus", "attempt_id": "0"},
        files={"file": ("clip.webm", b"mislabeled-bytes", "video/webm")},
    )
    assert bad.status_code == 409

    # ...so completing the session's real current step/attempt (0, 0) must
    # still fail for lack of a genuinely saved clip -- the rejected upload
    # must not have silently counted.
    complete = client.post(
        f"/api/session/{sid}/step/complete", params={"step_index": 0, "attempt_id": 0},
    )
    assert complete.status_code == 409
    assert "clip" in complete.json()["detail"].lower()

    # A correctly-labeled upload for the real step/attempt then succeeds
    # normally.
    good = client.post(
        f"/api/session/{sid}/clips",
        data={"step_index": "0", "step_title": "Intro", "attempt_id": "0"},
        files={"file": ("clip.webm", b"real-bytes", "video/webm")},
    )
    assert good.status_code == 200
    complete2 = client.post(
        f"/api/session/{sid}/step/complete", params={"step_index": 0, "attempt_id": 0},
    )
    assert complete2.status_code == 200
    assert complete2.json()["changed"] is True
