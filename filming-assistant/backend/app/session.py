"""
In-memory per-session state: the filming plan, current step, transcript,
quality history, review bookkeeping, and the bounded queues that decouple
recording from analysis.

Attempt isolation: every time recording starts for a step (or the step is
retried/advanced), the session gets a new monotonic `attempt_id`. Frames,
audio chunks, and clip uploads from the frontend are tagged with the
(step_index, attempt_id) they were produced under; anything that arrives
after the session has moved on to a different step or a new attempt is
dropped rather than applied to the wrong recording (see `is_current_attempt`
and main.py, where incoming websocket/HTTP messages are checked against it).

Recording-start handshake (preparing vs confirmed): a recording-start
request does not make `recording_active` True by itself. It first enters
"preparing" (`preparing_recording` set, `begin_preparing_recording`); only
once the browser's own capture call has actually succeeded and it sends a
matching "capture_started" confirmation does `confirm_capture_started` flip
`recording_active` to True. Automatic Claude reviews are gated on
`recording_active`, never on "preparing" alone -- see main.py's
`_frame_consumer`/`_periodic_review_loop`. A preparation that is cancelled,
times out, fails in the browser, or whose browser disappears without ever
confirming is cleared without ever having enabled a review.

Persistence: session metadata (topic, plan, step completion, which clips
exist) is written to <sessions_dir>/<id>/meta.json on every meaningful
change, and reloaded at startup, so clips recorded before a server restart
can still be listed/downloaded/deleted afterwards. A reloaded session is
read-only for live filming (there is no websocket to resume) -- see
`recovered` below and README.md.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field

from .guidance_language import ASR_LANGUAGES, SPEECHIFY_VOICES, DEFAULT_LANGUAGE, GuidanceLanguage
from .claude_client import PlanStep
from .config import settings
from .transcription import TranscriptState
from .groq_asr import GroqBudget
from .activity import SpeechEvidence
from .vision import QualityTracker

logger = logging.getLogger("filming_assistant.session")


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class StepRuntime:
    """Per-step bookkeeping that resets review history on retry."""
    last_feedback: str | None = None
    last_status: str = "incomplete"
    last_reviewed_frame_ts: float = 0.0
    last_review_ts: float = 0.0
    review_in_progress: bool = False
    transcript_review_attempt: int | None = None
    completed: bool = False
    retry_required: bool = False
    reviewed_speech_version: int = -1
    # Guards against sending more than one auto-complete trigger for the
    # same attempt (e.g. a visual-change review and a periodic review
    # landing back-to-back both concluding "complete").
    auto_action_sent: bool = False
    review_generation: int = 0
    resume_after_ts: float = -1.0
    review_clock_ts: float = field(default_factory=time.time)


class DroppingQueue:
    """A bounded queue that drops the OLDEST item on overflow, so recent
    analysis frames are preferred and the producer (the websocket receive
    loop / recording path) never blocks on a slow consumer."""

    def __init__(self, maxsize: int):
        self._q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self.dropped = 0

    def put_nowait(self, item):
        while True:
            try:
                self._q.put_nowait(item)
                return
            except asyncio.QueueFull:
                try:
                    self._q.get_nowait()
                    self.dropped += 1
                except asyncio.QueueEmpty:
                    continue

    async def get(self):
        return await self._q.get()

    def qsize(self) -> int:
        return self._q.qsize()


class SessionState:
    def __init__(self, session_id: str, topic: str, recovered: bool = False, *,
                 guidance_language: GuidanceLanguage = DEFAULT_LANGUAGE):
        self.id = session_id
        self.topic = topic
        self.guidance_language = guidance_language
        self.created_at = time.time()
        self.plan: list[PlanStep] = []
        self.plan_mocked = False
        self.plan_error: str | None = None
        self.current_step_index = 0
        self.steps_runtime: list[StepRuntime] = []

        # Shared across all steps/retries in this in-memory session.
        self.groq_budget = GroqBudget()
        self.transcript = self._new_transcript()
        self.speech = SpeechEvidence()
        self.visual_revision = 0
        self.quality_tracker = QualityTracker()
        # A separate tracker for PRE-RECORDING preview frames (camera-enabled
        # but "Start recording" not yet pressed). Kept apart from
        # quality_tracker so its EMA/smoothing state never leaks into (or is
        # reset by) the attempt-isolated recording tracker, and vice versa --
        # see _preview_frame_consumer in main.py. Preview frames never carry
        # an attempt_id and never reach Claude (no review is ever triggered
        # from them), so this tracker intentionally has no attempt isolation
        # of its own: it simply reflects "what the camera looks like right
        # now", valid only until recording starts.
        self.preview_quality_tracker = QualityTracker()

        self.frame_queue = DroppingQueue(settings.frame_queue_maxsize)
        self.audio_queue = DroppingQueue(settings.audio_queue_maxsize)
        self.transcription_queue = DroppingQueue(settings.audio_queue_maxsize)
        # Pre-recording preview frames (camera on, not yet recording) --
        # untagged by step/attempt on purpose; see _preview_frame_consumer.
        self.preview_frame_queue = DroppingQueue(settings.frame_queue_maxsize)

        # Ring buffer of recent (ts, jpeg_bytes) for Claude review -- a
        # timestamp always travels with each frame so Claude's prompt can
        # say exactly when each still was captured (see claude_client.py).
        self.recent_frames: list[tuple[float, bytes]] = []
        self._recent_frames_cap = 12

        # recording_active is True ONLY once the browser has CONFIRMED that
        # capture (video recorder + audio samplers) actually started --
        # see confirm_capture_started below. It is this flag, not merely
        # "a recording_state active=true message arrived", that gates
        # automatic Claude reviews (_frame_consumer's visual_change trigger
        # and _periodic_review_loop in main.py): a recording-start request
        # that is acknowledged but never confirmed (timed out, cancelled,
        # the browser's capture call itself failed, or the browser vanished
        # before confirming) must never let a periodic or visual-change
        # review run against a session nothing is actually being recorded
        # for.
        self.recording_active = False
        # Set while a recording-start request has been acknowledged
        # (attempt_started sent) but not yet confirmed by the browser's
        # "capture_started" message. None means no start is in flight.
        # See begin_preparing_recording / confirm_capture_started /
        # cancel_preparing_recording / expire_stale_preparation below, and
        # _prepare_expiry_loop in main.py for the server-side timeout that
        # cleans this up even if the browser can never tell us to.
        self.preparing_recording: dict | None = None
        self.claude_unavailable_reason: str | None = None
        self.transcription_unavailable_reason: str | None = None

        # --- attempt isolation ---
        # Monotonic counter, bumped on every recording start / retry /
        # advance. A message tagged with a stale (step_index, attempt_id)
        # is dropped rather than applied (see is_current_attempt).
        self.current_attempt_id = 0
        # Keyed by the EXACT (step_index, attempt_id) pair a clip was saved
        # for -- not by attempt_id alone. attempt_id is a session-wide
        # monotonic counter, so keying on it alone would let a clip uploaded
        # with a wrong/stale step_index (e.g. a mislabeled or buggy client
        # request tagging step_index=99 while attempt_id happens to match the
        # real current attempt) still be treated as "uploaded for step 0",
        # and then satisfy that OTHER step's completion check. See
        # is_clip_uploaded/mark_clip_uploaded and the upload_clip endpoint in
        # main.py, which validates the pair against the session's actual
        # current step/attempt before accepting an upload at all.
        self.uploaded_clips: set[tuple[int, int]] = set()
        self.accepted_attempts: dict[str, int] = {}
        self.completed_attempts: set[int] = set()  # prevents duplicate step completion
        # One lock per attempt_id, serializing concurrent upload requests for
        # that SAME attempt (e.g. a frontend retry racing a slow first
        # request) so only one of them can ever actually write the file and
        # mark it uploaded -- the other sees the idempotent "duplicate"
        # response instead of writing a second copy. Different attempts
        # don't block each other. See get_upload_lock / main.py.
        self.upload_locks: dict[int, asyncio.Lock] = {}

        # --- Claude call budget ---
        self.claude_call_count = 0

        self.lock = asyncio.Lock()  # guards review-in-progress / step transitions

        self.recovered = recovered  # loaded from disk after a restart; no live websocket
        self.clips_dir = os.path.join(settings.sessions_dir, session_id, "clips")
        os.makedirs(self.clips_dir, exist_ok=True)

    # --- plan / steps -----------------------------------------------------

    def set_plan(self, steps: list[PlanStep], mocked: bool, error: str | None):
        self.plan = steps
        self.plan_mocked = mocked
        self.plan_error = error
        self.steps_runtime = [StepRuntime() for _ in steps]
        self.current_step_index = 0
        self._save_meta()

    def current_step(self) -> PlanStep | None:
        if 0 <= self.current_step_index < len(self.plan):
            return self.plan[self.current_step_index]
        return None

    def current_runtime(self) -> StepRuntime | None:
        if 0 <= self.current_step_index < len(self.steps_runtime):
            return self.steps_runtime[self.current_step_index]
        return None

    def start_new_attempt(self) -> int:
        """Call when recording starts for the current step. Returns the new
        attempt_id; the caller (main.py) sends this to the frontend, which
        must tag every subsequent frame/audio/clip-upload message with it."""
        self.current_attempt_id += 1
        rt = self.current_runtime()
        if rt:
            rt.retry_required = False
            rt.auto_action_sent = False
            rt.review_generation += 1
            rt.resume_after_ts = -1.0
            rt.review_clock_ts = time.time()
        # Fresh analysis state for this attempt: an EMA baseline or a
        # transcript tail from a previous attempt must never leak in.
        # Reassigning (not mutating in place) matters here: a transcription
        # task already in flight for the ABANDONED attempt holds a reference
        # to the OLD TranscriptState object it was given when it started, so
        # even if it finishes late, it can only mutate that orphaned object
        # -- never the new one this attempt's audio consumer reads from. See
        # _audio_consumer in main.py.
        self.quality_tracker = QualityTracker()
        self.transcript = self._new_transcript()
        self.speech = SpeechEvidence()
        self.visual_revision = 0
        self.recent_frames.clear()
        return self.current_attempt_id

    def is_current_attempt(self, step_index: int, attempt_id: int) -> bool:
        return step_index == self.current_step_index and attempt_id == self.current_attempt_id

    # --- recording-start handshake: preparing vs confirmed ----------------
    #
    # A recording-start request goes through two backend-tracked states:
    #   1. "preparing" -- the attempt_id has been assigned and acknowledged
    #      (attempt_started sent) but the browser has not yet confirmed that
    #      capture (MediaRecorder + audio samplers) actually started.
    #   2. "confirmed" (recording_active=True) -- the browser's
    #      "capture_started" message has been validated against the exact
    #      pending (step_index, attempt_id, start_request_id) triple.
    # Automatic Claude reviews (periodic + visual-change, see main.py) are
    # gated on state 2 only: a start that is acknowledged but never
    # confirmed -- timed out, cancelled, the browser's own capture call
    # failed, or the browser disappeared entirely -- must never let a review
    # fire against a session nothing is actually being recorded for.

    def begin_preparing_recording(self, start_request_id) -> int:
        """Call when a recording-start request (recording_state active=true)
        arrives. Bumps the attempt counter (via start_new_attempt) and marks
        the new attempt as PREPARING rather than immediately active -- the
        caller still sends the new attempt_id back as "attempt_started", but
        recording_active stays False until confirm_capture_started
        validates a matching "capture_started" from the browser. Any
        previous (abandoned) preparation is implicitly replaced."""
        self.recording_active = False
        new_attempt = self.start_new_attempt()
        self.preparing_recording = {
            "step_index": self.current_step_index,
            "attempt_id": new_attempt,
            "start_request_id": start_request_id,
            "created_at": time.time(),
        }
        return new_attempt

    def confirm_capture_started(self, step_index: int, attempt_id: int, start_request_id) -> bool:
        """Validates the browser's "capture_started" message against the
        EXACT pending preparation -- step_index, attempt_id, AND
        start_request_id must all match. Only then does recording_active
        become True (enabling automatic reviews). A stale/duplicate/
        mismatched confirmation (e.g. arriving late for an attempt that has
        since been superseded by a newer recording-start on the same step)
        is rejected and changes nothing -- it can never activate a newer
        attempt it wasn't for."""
        p = self.preparing_recording
        if (
            p is not None
            and p["step_index"] == step_index
            and p["attempt_id"] == attempt_id
            and p["start_request_id"] == start_request_id
        ):
            self.preparing_recording = None
            self.recording_active = True
            if self.current_runtime():
                self.current_runtime().review_clock_ts = time.time()
            return True
        return False

    def cancel_preparing_recording(
        self, step_index: int | None = None, attempt_id: int | None = None, start_request_id=None
    ) -> bool:
        """Clears a pending (unconfirmed) preparation. When any identifying
        field is given, the pending preparation is cleared ONLY if it
        matches on every field given -- this is what stops a stale/delayed
        cancellation (e.g. from an abandoned start request) from wiping out
        a DIFFERENT, newer preparation that has since replaced it. With no
        fields given, clears unconditionally. Returns True iff a pending
        preparation was actually cleared."""
        p = self.preparing_recording
        if p is None:
            return False
        if step_index is not None and p["step_index"] != step_index:
            return False
        if attempt_id is not None and p["attempt_id"] != attempt_id:
            return False
        if start_request_id is not None and p["start_request_id"] != start_request_id:
            return False
        self.preparing_recording = None
        return True

    def stop_recording(self, step_index: int | None = None, attempt_id: int | None = None) -> None:
        """Ends a CONFIRMED recording, or cancels a pending preparation --
        whichever currently applies. When step_index/attempt_id are given,
        a confirmed recording is only stopped if they match the session's
        CURRENT attempt (via is_current_attempt) -- a stale stop for an
        attempt that has already been superseded can never end a newer,
        unrelated one. With neither given, stops/cancels unconditionally
        (used for an explicit, untargeted stop)."""
        if step_index is None and attempt_id is None:
            self.recording_active = False
            self.preparing_recording = None
            return
        if self.recording_active and self.is_current_attempt(step_index, attempt_id):
            self.recording_active = False
            return
        self.cancel_preparing_recording(step_index=step_index, attempt_id=attempt_id)

    def expire_stale_preparation(self, timeout_s: float) -> dict | None:
        """Called periodically (see _prepare_expiry_loop in main.py) to
        expire a preparation that has sat unconfirmed for too long --
        independent of any message from the browser, which cannot be
        relied on to ever send one (crashed tab, killed process, a network
        partition with no clean disconnect). Returns the expired
        preparation's info dict (for logging/notifying) if one was expired,
        else None; never touches an already-confirmed recording_active."""
        p = self.preparing_recording
        if p is not None and (time.time() - p["created_at"]) >= timeout_s:
            self.preparing_recording = None
            return p
        return None

    def retry_step(self):
        rt = self.current_runtime()
        if rt:
            rt.last_feedback = None
            rt.last_status = "incomplete"
            rt.last_reviewed_frame_ts = 0.0
            rt.completed = False
            self.accepted_attempts.pop(str(self.current_step_index), None)
            rt.retry_required = False
            rt.auto_action_sent = False
            rt.review_generation += 1
            rt.resume_after_ts = -1.0
            rt.review_clock_ts = time.time()
        # Bump the attempt counter so any message already in flight from the
        # just-abandoned attempt is recognized as stale and dropped.
        self.current_attempt_id += 1
        self.quality_tracker = QualityTracker()
        self.transcript = self._new_transcript()
        self.speech = SpeechEvidence()
        self.visual_revision = 0  # see start_new_attempt's comment
        self.recent_frames.clear()
        # A retry abandons whatever recording-start state existed for the
        # step being retried -- any still-preparing or still-confirmed
        # recording belonged to the old attempt and must not carry over.
        self.recording_active = False
        self.preparing_recording = None
        self._save_meta()

    def advance_step(self) -> bool:
        """Returns False (and does nothing) if the current step hasn't been
        marked completed yet, or if there is no next step -- callers must
        check which case applies via current_runtime().completed."""
        rt = self.current_runtime()
        if rt and not rt.completed:
            return False
        if self.current_step_index + 1 < len(self.plan):
            self.current_step_index += 1
            self.current_attempt_id += 1
            self.quality_tracker = QualityTracker()
            self.transcript = self._new_transcript()
            self.speech = SpeechEvidence()
            self.visual_revision = 0  # see start_new_attempt's comment
            self.recent_frames.clear()
            # Same reasoning as retry_step: advancing abandons any
            # recording-start state tied to the step just left behind.
            self.recording_active = False
            self.preparing_recording = None
            self._save_meta()
            return True
        return False

    def complete_step(
        self, step_index: int, attempt_id: int, manual_override: bool = False
    ) -> tuple[bool, str | None]:
        """Mark the CURRENT step complete for the CURRENT attempt only.

        Returns (changed, reason):
          (True, None)    -- newly marked complete.
          (False, None)   -- already completed (idempotent no-op; not an
                              error -- a duplicate request, e.g. a retried
                              HTTP call, should succeed quietly).
          (False, "attempt_mismatch") -- step_index/attempt_id does not
                              match the session's CURRENT step/attempt. This
                              is never bypassed by manual_override: it is
                              what stops a stale or unrelated attempt_id
                              (e.g. from an abandoned retry, or a confused
                              client) from completing a step it has no
                              connection to.
          (False, "no_saved_clip") -- the identity check passed, but no clip
                              has been successfully uploaded for THIS EXACT
                              (step_index, attempt_id) pair yet (see
                              SessionState.uploaded_clips, set by the /clips
                              upload endpoint only after a real saved file
                              whose own step_index/attempt_id were validated
                              against the session's current state).
                              manual_override=True is the ONLY way past this
                              specific check, for the explicit "complete this
                              step without a recording" case -- it must be
                              requested deliberately by the caller, never
                              assumed.
        """
        if step_index != self.current_step_index or attempt_id != self.current_attempt_id:
            return False, "attempt_mismatch"
        rt = self.current_runtime()
        if not rt:
            return False, "attempt_mismatch"
        if rt.retry_required:
            return False, "retry_required"
        if attempt_id in self.completed_attempts or rt.completed:
            return False, None
        if not manual_override and (step_index, attempt_id) not in self.uploaded_clips:
            return False, "no_saved_clip"
        rt.completed = True
        self.completed_attempts.add(attempt_id)
        self.accepted_attempts.pop(str(step_index), None)
        if self.is_clip_uploaded(step_index, attempt_id):
            self.accepted_attempts[str(step_index)] = attempt_id
        self._save_meta()
        return True, None

    def is_clip_uploaded(self, step_index: int, attempt_id: int) -> bool:
        return (step_index, attempt_id) in self.uploaded_clips

    def mark_clip_uploaded(self, step_index: int, attempt_id: int) -> None:
        self.uploaded_clips.add((step_index, attempt_id))

    def get_upload_lock(self, attempt_id: int) -> asyncio.Lock:
        lock = self.upload_locks.get(attempt_id)
        if lock is None:
            lock = asyncio.Lock()
            self.upload_locks[attempt_id] = lock
        return lock

    # --- Claude call budget ----------------------------------------------

    def try_reserve_claude_call(self) -> bool:
        """Returns False (without incrementing) once the per-session cap is
        hit. 0 means uncapped."""
        if settings.max_claude_calls_per_session and self.claude_call_count >= settings.max_claude_calls_per_session:
            return False
        self.claude_call_count += 1
        return True

    # --- frames -------------------------------------------------------

    def add_recent_frame(self, ts: float, jpeg_bytes: bytes):
        self.recent_frames.append((ts, jpeg_bytes))
        if len(self.recent_frames) > self._recent_frames_cap:
            self.recent_frames.pop(0)

    def frames_since(self, since_ts: float) -> list[tuple[float, bytes]]:
        """Returns (timestamp, jpeg_bytes) pairs -- timestamps always travel
        with frames sent on to Claude (see claude_client.request_review)."""
        frames = [(ts, b) for ts, b in self.recent_frames if ts >= since_ts]
        return frames or self.recent_frames[-settings.review_frames_count:]

    # --- review gating --------------------------------------------------

    def review_cooldown_elapsed(self) -> bool:
        rt = self.current_runtime()
        if not rt:
            return False
        return (time.time() - rt.last_review_ts) >= settings.review_cooldown_s

    def _new_transcript(self) -> TranscriptState:
        return TranscriptState(groq_budget=self.groq_budget,
                               language=ASR_LANGUAGES[self.guidance_language])

    def to_public_dict(self) -> dict:
        return {
            "session_id": self.id,
            "topic": self.topic,
            "guidance_language": self.guidance_language,
            "plan": [
                {
                    "title": s.title,
                    "instructions": s.instructions,
                    "framing": s.framing,
                    "completion_criteria": s.completion_criteria,
                    "requires_face": s.requires_face,
                    "evaluation_mode": s.evaluation_mode,
                }
                for s in self.plan
            ],
            "plan_mocked": self.plan_mocked,
            "plan_error": self.plan_error,
            "current_step_index": self.current_step_index,
            "current_attempt_id": self.current_attempt_id,
            "steps_completed": [rt.completed for rt in self.steps_runtime],
            "recovered": self.recovered,
        }

    # --- persistence --------------------------------------------------

    def _meta_path(self) -> str:
        return os.path.join(settings.sessions_dir, self.id, "meta.json")

    def _save_meta(self):
        """Best-effort: a metadata write failure must never break the live
        session. Only enough is persisted to recover clip access after a
        restart (not to resume live recording -- see module docstring)."""
        try:
            os.makedirs(os.path.dirname(self._meta_path()), exist_ok=True)
            data = {
                "id": self.id,
                "topic": self.topic,
                "guidance_language": self.guidance_language,
                "created_at": self.created_at,
                "plan": [
                    {
                        "title": s.title,
                        "instructions": s.instructions,
                        "framing": s.framing,
                        "completion_criteria": s.completion_criteria,
                        "requires_face": s.requires_face,
                        "evaluation_mode": s.evaluation_mode,
                    }
                    for s in self.plan
                ],
                "plan_mocked": self.plan_mocked,
                "plan_error": self.plan_error,
                "current_step_index": self.current_step_index,
                "accepted_attempts": self.accepted_attempts,
                "current_attempt_id": self.current_attempt_id,
                "steps_completed": [rt.completed for rt in self.steps_runtime],
            }
            tmp = self._meta_path() + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, self._meta_path())
        except OSError as exc:
            logger.warning("failed to persist session metadata for %s: %s", self.id, exc)

    @classmethod
    def load_from_meta(cls, session_id: str) -> "SessionState | None":
        meta_path = os.path.join(settings.sessions_dir, session_id, "meta.json")
        if not os.path.isfile(meta_path):
            return None
        try:
            with open(meta_path) as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("failed to read session metadata %s: %s", meta_path, exc)
            return None

        language = data.get("guidance_language", DEFAULT_LANGUAGE)
        if not isinstance(language, str) or language not in SPEECHIFY_VOICES:
            language = DEFAULT_LANGUAGE
        s = cls(data["id"], data.get("topic", ""), recovered=True, guidance_language=language)
        s.created_at = data.get("created_at", time.time())
        steps = [
            PlanStep(
                title=p["title"], instructions=p["instructions"], framing=p["framing"],
                completion_criteria=p["completion_criteria"], requires_face=p.get("requires_face", True),
                evaluation_mode=p.get("evaluation_mode", "speech"),
            )
            for p in data.get("plan", [])
        ]
        s.plan = steps
        s.plan_mocked = data.get("plan_mocked", True)
        s.plan_error = data.get("plan_error")
        s.steps_runtime = [StepRuntime() for _ in steps]
        completed = data.get("steps_completed", [])
        for rt, done in zip(s.steps_runtime, completed):
            rt.completed = done
        s.accepted_attempts = data.get("accepted_attempts", {})
        persisted_attempt = data.get("current_attempt_id", 0)
        # A clip may have been saved just before the process exited.
        # Reserve those attempt IDs even if metadata predates that upload.
        disk_attempts = []
        for filename in os.listdir(s.clips_dir):
            step, _, suffix = filename.partition("_attempt")
            attempt = suffix.partition("_")[0]
            if step.startswith("step") and step[4:].isdigit() and attempt.isascii() and attempt.isdigit():
                disk_attempts.append(int(attempt))
        s.current_attempt_id = max(persisted_attempt, *s.accepted_attempts.values(), *disk_attempts, 0) + 1
        s.current_step_index = data.get("current_step_index", 0)
        return s


class SessionManager:
    def __init__(self):
        self._sessions: dict[str, SessionState] = {}
        self._lock = asyncio.Lock()

    async def create(self, topic: str, guidance_language: GuidanceLanguage = DEFAULT_LANGUAGE) -> SessionState:
        sid = _new_id()
        s = SessionState(sid, topic, guidance_language=guidance_language)
        async with self._lock:
            self._sessions[sid] = s
        return s

    def get(self, session_id: str) -> SessionState | None:
        s = self._sessions.get(session_id)
        if s is not None:
            return s
        # Not in memory (fresh process, or just never touched this run) --
        # try to recover it from disk so its clips remain reachable.
        recovered = SessionState.load_from_meta(session_id)
        if recovered is not None:
            self._sessions[session_id] = recovered
        return recovered

    def all_ids(self) -> list[str]:
        return list(self._sessions.keys())

    def load_all_from_disk(self):
        """Call once at startup: pre-populate every session that has
        metadata on disk, so GET /api/session/{id}/clips works immediately
        after a restart without waiting for a lazy `get()`."""
        base = settings.sessions_dir
        if not os.path.isdir(base):
            return
        for name in os.listdir(base):
            if name in self._sessions:
                continue
            if os.path.isfile(os.path.join(base, name, "meta.json")):
                s = SessionState.load_from_meta(name)
                if s is not None:
                    self._sessions[name] = s


manager = SessionManager()
