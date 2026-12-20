import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.claude_client import PlanStep  # noqa: E402
from app.session import DroppingQueue, SessionManager, SessionState  # noqa: E402


def _make_plan():
    return [
        PlanStep("Intro", "say hi", "close", "said hi", True),
        PlanStep("Demo", "show it", "wide", "shown", False),
    ]


@pytest.fixture(autouse=True)
def _isolated_sessions_dir(tmp_path, monkeypatch):
    """Every test in this module gets its own throwaway sessions_dir, so
    none of them write into (or depend on) the real backend/sessions/."""
    from app import config
    monkeypatch.setattr(config.settings, "sessions_dir", str(tmp_path))
    yield


@pytest.mark.asyncio
async def test_dropping_queue_drops_oldest_under_backpressure():
    q = DroppingQueue(maxsize=2)
    q.put_nowait("a")
    q.put_nowait("b")
    q.put_nowait("c")  # should drop "a"
    assert q.dropped == 1
    first = await q.get()
    second = await q.get()
    assert [first, second] == ["b", "c"]


@pytest.mark.asyncio
async def test_dropping_queue_never_raises_on_overflow():
    q = DroppingQueue(maxsize=1)
    for i in range(50):
        q.put_nowait(i)  # must never raise QueueFull
    assert q.qsize() == 1


def test_session_state_set_plan_and_navigation(tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config.settings, "sessions_dir", str(tmp_path))
    s = SessionState("abc123", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    assert s.current_step().title == "Intro"
    assert s.current_step_index == 0

    # advance_step refuses to move on until the step is marked completed.
    assert s.advance_step() is False
    assert s.current_step_index == 0

    # manual_override=True: these tests aren't exercising the "a saved clip
    # must exist" requirement (see test_complete_step_* below for that) --
    # they're exercising navigation, so bypass only the clip-exists check.
    changed, reason = s.complete_step(step_index=0, attempt_id=s.current_attempt_id, manual_override=True)
    assert changed is True and reason is None
    advanced = s.advance_step()
    assert advanced is True
    assert s.current_step().title == "Demo"

    # No next step yet (Demo isn't completed), and even completing it with
    # no further steps should report "nothing to advance to".
    assert s.advance_step() is False
    changed, reason = s.complete_step(step_index=1, attempt_id=s.current_attempt_id, manual_override=True)
    assert changed is True and reason is None
    advanced_again = s.advance_step()
    assert advanced_again is False  # no more steps
    assert s.current_step_index == 1  # unchanged


def test_complete_step_is_idempotent():
    s = SessionState("abcidem", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    attempt = s.current_attempt_id
    changed, reason = s.complete_step(step_index=0, attempt_id=attempt, manual_override=True)
    assert (changed, reason) == (True, None)
    # Same (step_index, attempt_id) again: already recorded as completed ->
    # idempotent no-op, not an error.
    changed, reason = s.complete_step(step_index=0, attempt_id=attempt, manual_override=True)
    assert (changed, reason) == (False, None)


def test_complete_step_rejects_unrelated_attempt_id():
    """Regression test for requirement #4: the backend used to accept
    completion with an unrelated attempt_id (even one belonging to a
    different, stale attempt), as long as that exact id hadn't been used
    before. It must now require the CURRENT step/attempt, not merely "any
    id not seen yet"."""
    s = SessionState("abcunrelated", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    current = s.current_attempt_id
    unrelated = current + 999  # never issued by this session at all
    changed, reason = s.complete_step(step_index=0, attempt_id=unrelated, manual_override=True)
    assert (changed, reason) == (False, "attempt_mismatch")
    assert s.current_runtime().completed is False  # must NOT have completed anything

    # A stale id from a PAST (abandoned) attempt of this same session is
    # equally rejected, even though it's a real id that once existed.
    s.start_new_attempt()
    stale = current  # the attempt_id before start_new_attempt bumped it
    changed, reason = s.complete_step(step_index=0, attempt_id=stale, manual_override=True)
    assert (changed, reason) == (False, "attempt_mismatch")
    assert s.current_runtime().completed is False

    # manual_override does NOT bypass the identity check -- only the
    # "no saved clip" check (tested separately below).
    changed, reason = s.complete_step(step_index=99, attempt_id=s.current_attempt_id, manual_override=True)
    assert (changed, reason) == (False, "attempt_mismatch")


def test_complete_step_requires_saved_clip_unless_overridden():
    """Regression test for requirement #4: completion must confirm a
    successfully saved clip exists for this attempt, not just that the
    attempt_id matches -- unless the caller explicitly passes
    manual_override=True."""
    s = SessionState("abcneedsclip", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    attempt = s.current_attempt_id

    # No clip uploaded yet for this attempt -> rejected without override.
    changed, reason = s.complete_step(step_index=0, attempt_id=attempt)
    assert (changed, reason) == (False, "no_saved_clip")
    assert s.current_runtime().completed is False

    # Simulate a real successful upload (what the /clips endpoint does),
    # then the same call succeeds.
    s.mark_clip_uploaded(0, attempt)
    changed, reason = s.complete_step(step_index=0, attempt_id=attempt)
    assert (changed, reason) == (True, None)


def test_advance_step_bumps_attempt_id_and_resets_state():
    s = SessionState("abcattempt", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    before = s.current_attempt_id
    s.add_recent_frame(1.0, b"frame-from-step-0")
    s.transcript.add("hello from step zero", 0.0, 1.0)
    s.complete_step(step_index=0, attempt_id=before, manual_override=True)
    s.advance_step()
    assert s.current_attempt_id != before
    assert s.recent_frames == []
    assert s.transcript.full_text() == ""


def test_start_new_attempt_increments_and_resets():
    s = SessionState("abcnewattempt", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    s.add_recent_frame(1.0, b"stale-frame")
    s.transcript.add("stale words", 0.0, 1.0)
    first = s.start_new_attempt()
    second = s.start_new_attempt()
    assert second == first + 1
    assert s.recent_frames == []
    assert s.transcript.full_text() == ""


def test_is_current_attempt():
    s = SessionState("abcisattempt", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    attempt = s.start_new_attempt()
    assert s.is_current_attempt(step_index=0, attempt_id=attempt) is True
    assert s.is_current_attempt(step_index=0, attempt_id=attempt - 1) is False
    assert s.is_current_attempt(step_index=1, attempt_id=attempt) is False


def test_claude_call_budget_enforced():
    from app import config
    s = SessionState("abcbudget", "make coffee")
    orig = config.settings.max_claude_calls_per_session
    config.settings.max_claude_calls_per_session = 2
    try:
        assert s.try_reserve_claude_call() is True
        assert s.try_reserve_claude_call() is True
        assert s.try_reserve_claude_call() is False  # cap hit
    finally:
        config.settings.max_claude_calls_per_session = orig


def test_claude_call_budget_zero_means_uncapped():
    from app import config
    s = SessionState("abcuncapped", "make coffee")
    orig = config.settings.max_claude_calls_per_session
    config.settings.max_claude_calls_per_session = 0
    try:
        for _ in range(50):
            assert s.try_reserve_claude_call() is True
    finally:
        config.settings.max_claude_calls_per_session = orig


def test_session_state_retry_clears_runtime(tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config.settings, "sessions_dir", str(tmp_path))
    s = SessionState("abc124", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    rt = s.current_runtime()
    rt.last_feedback = "some feedback"
    rt.last_status = "complete"
    s.add_recent_frame(1.0, b"fake-jpeg")
    s.transcript.add("hello", 0.0, 1.0)

    s.retry_step()

    rt2 = s.current_runtime()
    assert rt2.last_feedback is None
    assert rt2.last_status == "incomplete"
    assert s.recent_frames == []
    assert s.transcript.full_text() == ""


def test_session_state_complete_marks_runtime(tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config.settings, "sessions_dir", str(tmp_path))
    s = SessionState("abc125", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    assert s.current_runtime().completed is False
    s.complete_step(step_index=0, attempt_id=s.current_attempt_id, manual_override=True)
    assert s.current_runtime().completed is True


def test_session_state_frames_since(tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config.settings, "sessions_dir", str(tmp_path))
    s = SessionState("abc126", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    s.add_recent_frame(1.0, b"f1")
    s.add_recent_frame(2.0, b"f2")
    s.add_recent_frame(3.0, b"f3")
    # Timestamps must travel with each frame (used in the Claude review
    # prompt), not just raw bytes.
    assert s.frames_since(2.0) == [(2.0, b"f2"), (3.0, b"f3")]
    assert s.frames_since(10.0) != []  # falls back to most recent frames


def test_session_state_review_cooldown(tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config.settings, "sessions_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "review_cooldown_s", 1000.0)
    s = SessionState("abc127", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    assert s.review_cooldown_elapsed() is True  # never reviewed yet
    s.current_runtime().last_review_ts = __import__("time").time()
    assert s.review_cooldown_elapsed() is False


@pytest.mark.asyncio
async def test_session_manager_creates_unique_sessions(tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config.settings, "sessions_dir", str(tmp_path))
    mgr = SessionManager()
    s1 = await mgr.create("topic a")
    s2 = await mgr.create("topic b")
    assert s1.id != s2.id
    assert mgr.get(s1.id) is s1
    assert mgr.get("nonexistent") is None
    assert set(mgr.all_ids()) == {s1.id, s2.id}


def test_clips_dir_created(tmp_path, monkeypatch):
    from app import config
    monkeypatch.setattr(config.settings, "sessions_dir", str(tmp_path))
    s = SessionState("abc128", "topic")
    assert os.path.isdir(s.clips_dir)
    assert s.clips_dir.startswith(str(tmp_path))


# --- persistence across a (simulated) server restart -----------------------

def test_session_metadata_persisted_and_reloaded():
    s = SessionState("abcpersist", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    s.complete_step(step_index=0, attempt_id=s.current_attempt_id, manual_override=True)
    s.advance_step()

    # Simulate a restart: nothing but the on-disk meta.json survives.
    reloaded = SessionState.load_from_meta("abcpersist")
    assert reloaded is not None
    assert reloaded.topic == "make coffee"
    assert reloaded.recovered is True
    assert len(reloaded.plan) == 2
    assert reloaded.current_step_index == 1
    assert reloaded.plan[0].title == "Intro"
    # First step's completion survived the round-trip.
    assert reloaded.steps_runtime[0].completed is True
    assert reloaded.steps_runtime[1].completed is False


def test_load_from_meta_missing_session_returns_none():
    assert SessionState.load_from_meta("does-not-exist-at-all") is None


def test_session_manager_recovers_from_disk_lazily():
    s = SessionState("abclazy", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)

    fresh_manager = SessionManager()  # simulates a new process
    recovered = fresh_manager.get("abclazy")
    assert recovered is not None
    assert recovered.topic == "make coffee"
    assert recovered.recovered is True


def test_session_manager_load_all_from_disk_at_startup():
    s1 = SessionState("abcboot1", "topic one")
    s1.set_plan(_make_plan(), mocked=True, error=None)
    s2 = SessionState("abcboot2", "topic two")
    s2.set_plan(_make_plan(), mocked=True, error=None)

    fresh_manager = SessionManager()
    fresh_manager.load_all_from_disk()
    assert set(fresh_manager.all_ids()) == {"abcboot1", "abcboot2"}
    assert fresh_manager.get("abcboot1").topic == "topic one"


# --- recording-start handshake: preparing vs confirmed (Phase 6) ----------

def test_begin_preparing_recording_does_not_set_recording_active():
    """Regression test for the Phase 6 bug: acknowledging a recording-start
    request (attempt_started) must NOT by itself make recording_active
    True -- only a later, matching capture_started confirmation may."""
    s = SessionState("abcprep1", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    attempt = s.begin_preparing_recording(start_request_id=1)
    assert s.recording_active is False
    assert s.preparing_recording == {
        "step_index": 0, "attempt_id": attempt, "start_request_id": 1,
        "created_at": s.preparing_recording["created_at"],
    }


def test_confirm_capture_started_requires_exact_triple_match():
    s = SessionState("abcprep2", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    attempt = s.begin_preparing_recording(start_request_id=5)

    # Wrong start_request_id, wrong attempt_id, and wrong step_index are all
    # rejected individually -- none of them may activate recording.
    assert s.confirm_capture_started(0, attempt, start_request_id=999) is False
    assert s.recording_active is False
    assert s.confirm_capture_started(0, attempt_id=attempt + 1, start_request_id=5) is False
    assert s.recording_active is False
    assert s.confirm_capture_started(1, attempt, start_request_id=5) is False
    assert s.recording_active is False

    # The exact matching triple succeeds, and only then.
    assert s.confirm_capture_started(0, attempt, start_request_id=5) is True
    assert s.recording_active is True
    assert s.preparing_recording is None


def test_confirm_capture_started_rejects_stale_confirmation_after_restart_on_same_step():
    """The exact scenario the correlated handshake exists for: Stop, then
    Start again on the SAME step, before the first request's confirmation
    arrives. The first (stale) confirmation must never activate the SECOND
    (current) attempt."""
    s = SessionState("abcprep3", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    first_attempt = s.begin_preparing_recording(start_request_id=1)
    # User stops, then starts again on the same step -- a new preparation
    # supersedes the old one (same step_index, new attempt_id).
    second_attempt = s.begin_preparing_recording(start_request_id=2)
    assert second_attempt != first_attempt

    # The FIRST request's belated confirmation (old attempt_id/start_request_id)
    # must be rejected -- it is not what is currently pending.
    assert s.confirm_capture_started(0, first_attempt, start_request_id=1) is False
    assert s.recording_active is False

    # The second (current) request's own confirmation still works normally.
    assert s.confirm_capture_started(0, second_attempt, start_request_id=2) is True
    assert s.recording_active is True


def test_cancel_preparing_recording_matches_before_clearing():
    s = SessionState("abcprep4", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    attempt = s.begin_preparing_recording(start_request_id=10)

    # A cancel for a DIFFERENT start_request_id must not touch this one.
    assert s.cancel_preparing_recording(step_index=0, start_request_id=999) is False
    assert s.preparing_recording is not None

    # The matching cancel clears it.
    assert s.cancel_preparing_recording(step_index=0, start_request_id=10) is True
    assert s.preparing_recording is None

    # A later confirmation for the now-cancelled request has nothing to
    # match and is rejected.
    assert s.confirm_capture_started(0, attempt, start_request_id=10) is False
    assert s.recording_active is False


def test_stop_recording_only_stops_the_matching_confirmed_attempt():
    """A stale "stop" for an attempt that has already been superseded must
    not stop a NEWER, unrelated confirmed recording."""
    s = SessionState("abcprep5", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    old_attempt = s.begin_preparing_recording(start_request_id=1)
    s.confirm_capture_started(0, old_attempt, start_request_id=1)
    assert s.recording_active is True

    # The user retries (abandoning the old attempt) and starts a NEW one,
    # confirmed too.
    s.retry_step()
    new_attempt = s.begin_preparing_recording(start_request_id=2)
    s.confirm_capture_started(0, new_attempt, start_request_id=2)
    assert s.recording_active is True

    # A stale stop naming the OLD attempt must not stop the new one.
    s.stop_recording(step_index=0, attempt_id=old_attempt)
    assert s.recording_active is True

    # A stop naming the CURRENT attempt does stop it.
    s.stop_recording(step_index=0, attempt_id=new_attempt)
    assert s.recording_active is False


def test_stop_recording_also_cancels_a_pending_preparation():
    s = SessionState("abcprep6", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    attempt = s.begin_preparing_recording(start_request_id=1)
    s.stop_recording(step_index=0, attempt_id=attempt)  # never confirmed -- still "preparing"
    assert s.preparing_recording is None
    assert s.confirm_capture_started(0, attempt, start_request_id=1) is False


def test_retry_and_advance_clear_any_preparing_or_confirmed_recording():
    s = SessionState("abcprep7", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    attempt = s.begin_preparing_recording(start_request_id=1)
    s.confirm_capture_started(0, attempt, start_request_id=1)
    assert s.recording_active is True

    s.retry_step()
    assert s.recording_active is False
    assert s.preparing_recording is None

    attempt2 = s.begin_preparing_recording(start_request_id=2)
    s.confirm_capture_started(0, attempt2, start_request_id=2)
    s.complete_step(step_index=0, attempt_id=s.current_attempt_id, manual_override=True)
    s.advance_step()
    assert s.recording_active is False
    assert s.preparing_recording is None


def test_expire_stale_preparation_respects_timeout_and_clears_only_preparing():
    s = SessionState("abcprep8", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    attempt = s.begin_preparing_recording(start_request_id=1)

    # Not old enough yet -- nothing expires.
    assert s.expire_stale_preparation(timeout_s=1.0) is None
    assert s.preparing_recording is not None

    # Back-date created_at instead of sleeping, to keep the test fast and
    # deterministic.
    s.preparing_recording["created_at"] -= 5.0
    expired = s.expire_stale_preparation(timeout_s=1.0)
    assert expired is not None
    assert expired["attempt_id"] == attempt
    assert s.preparing_recording is None
    assert s.recording_active is False  # expiry never activates anything

    # A confirmation that arrives after expiry has nothing left to match.
    assert s.confirm_capture_started(0, attempt, start_request_id=1) is False

    # Expiry never touches an already-CONFIRMED recording (it only clears
    # `preparing_recording`, which is None once confirmed).
    attempt2 = s.begin_preparing_recording(start_request_id=2)
    s.confirm_capture_started(0, attempt2, start_request_id=2)
    assert s.expire_stale_preparation(timeout_s=0.0) is None
    assert s.recording_active is True


def test_uploaded_clip_is_keyed_by_step_and_attempt_not_attempt_alone():
    """Regression test for Phase 3 fix #4 at the SessionState layer
    (defense in depth beneath the /clips endpoint's own validation). A clip
    "uploaded" for the WRONG step_index (99) but the right attempt_id (the
    session's real current attempt) must not count as uploaded for the
    REAL current step (0) -- attempt_id alone used to be the only key, so
    a mislabeled upload like this could incorrectly satisfy a different
    step's completion."""
    s = SessionState("abcmislabel", "make coffee")
    s.set_plan(_make_plan(), mocked=True, error=None)
    attempt = s.current_attempt_id  # 0; current_step_index is also 0

    # Simulate a clip saved under the WRONG step_index for this attempt_id.
    s.mark_clip_uploaded(99, attempt)

    assert s.is_clip_uploaded(99, attempt) is True
    assert s.is_clip_uploaded(0, attempt) is False

    # Completing the session's REAL current step/attempt must still be
    # rejected for lack of a genuinely-saved clip -- the mislabeled upload
    # must not count.
    changed, reason = s.complete_step(step_index=0, attempt_id=attempt)
    assert (changed, reason) == (False, "no_saved_clip")

    # A correctly-labeled upload for the real step then lets it succeed.
    s.mark_clip_uploaded(0, attempt)
    changed, reason = s.complete_step(step_index=0, attempt_id=attempt)
    assert (changed, reason) == (True, None)
