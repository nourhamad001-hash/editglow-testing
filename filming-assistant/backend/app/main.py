"""
FastAPI backend for the live filming assistant.

Routes:
  GET    /api/client-config                    sampling/timing config for the frontend
  POST   /api/session                           create a session + filming plan
  GET    /api/session/{id}                     fetch session state
  POST   /api/session/{id}/step/complete       mark current step complete
  POST   /api/session/{id}/step/retry          reset current step (new attempt)
  POST   /api/session/{id}/step/advance        move to next step (requires completed)
  POST   /api/session/{id}/clips               upload a recorded clip (multipart)
  GET    /api/session/{id}/clips               list recorded clips
  GET    /api/session/{id}/clips/{filename}    download a clip
  DELETE /api/session/{id}/clips/{filename}    delete a clip
  GET    /api/health                           capability/availability status
  WS     /ws/session/{id}                      live frames/audio/control channel

Static frontend is served from /.

Automatic step completion: a step is auto-completed ONLY when a REAL
(non-mocked) Claude review returns status == "complete" with
needs_confirmation == False -- see `_maybe_auto_complete`. A mocked review
or an "uncertain"/"incomplete" status never triggers it; the user's manual
stop/retry/confirm/advance controls remain available at all times, and the
next step's recording is never started automatically.

Attempt isolation: every frame/audio_chunk message must carry the
step_index/attempt_id it was captured under (see session.py); anything
that no longer matches the session's current attempt is dropped rather
than analyzed, transcribed, or reviewed.

Recording-start handshake: a "recording_state active=true" message starts
a PREPARING attempt (acknowledged via "attempt_started", echoing the
frontend's start_request_id) but does not itself enable automatic reviews.
Only the browser's own "capture_started" message -- confirming its
MediaRecorder/audio samplers actually started, for the exact
step/attempt/start_request_id it was asked to prepare -- flips the
session into a CONFIRMED recording, which is what
_periodic_review_loop/_frame_consumer actually gate on. "capture_failed"
(the browser's own capture call threw), a plain "recording_state
active=false" (stop/cancel), a retry/advance, a disconnect, or the
server's own _prepare_expiry_loop (a backstop for a browser that can never
tell us it's gone) all clear a preparation without ever having enabled a
review for it. See session.py's module docstring for the state machine.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
import urllib.parse
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import claude_client, transcription, activity, speechify_tts
from .guidance_language import DEFAULT_LANGUAGE, SPEECHIFY_VOICES
from .config import settings
from .session import SessionState, manager
from .vision import decode_jpeg

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("filming_assistant.main")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    manager.load_all_from_disk()
    logger.info("Loaded %d session(s) from disk.", len(manager.all_ids()))
    yield


app = FastAPI(title="Live Filming Assistant", lifespan=_lifespan)

FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"

# Maps an uploaded clip's declared content-type to the file extension we
# store it under, so a browser that actually recorded MP4 (e.g. Safari/iOS,
# which generally cannot produce WebM) is never silently mislabeled .webm.
_CONTENT_TYPE_EXTENSIONS = {
    "video/webm": ".webm",
    "video/mp4": ".mp4",
    "video/x-matroska": ".mkv",
    "video/ogg": ".ogv",
}


# ---------------------------------------------------------------------------
# Access protection (optional -- set ACCESS_TOKEN before exposing beyond
# localhost, e.g. via ngrok; see README.md)
# ---------------------------------------------------------------------------

class AccessTokenMiddleware:
    """Pure-ASGI middleware (works for both HTTP and websocket scopes,
    unlike Starlette's BaseHTTPMiddleware) guarding /api and /ws. No-op when
    ACCESS_TOKEN is unset, which is the default for local-only use."""

    def __init__(self, asgi_app):
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        if not settings.access_token or scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        if not (path.startswith("/api") or path.startswith("/ws")):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        token = headers.get(b"x-access-token", b"").decode("utf-8", "ignore")
        if not token:
            qs = urllib.parse.parse_qs((scope.get("query_string") or b"").decode())
            token = (qs.get("token") or [""])[0]

        if token != settings.access_token:
            if scope["type"] == "http":
                response = JSONResponse({"detail": "invalid or missing access token"}, status_code=401)
                await response(scope, receive, send)
            else:
                await send({"type": "websocket.close", "code": 4401})
            return

        await self.app(scope, receive, send)


app.add_middleware(AccessTokenMiddleware)


# ---------------------------------------------------------------------------
# Client config (sampling/timing -- the frontend has no hardcoded constants)
# ---------------------------------------------------------------------------

@app.get("/api/client-config")
async def client_config():
    return {
        "frame_sample_interval_ms": settings.frame_sample_interval_ms,
        "frame_min_interval_ms": settings.frame_min_interval_ms,
        "audio_chunk_ms": int(settings.audio_chunk_seconds * 1000),
        "audio_overlap_ms": int(settings.audio_chunk_overlap_seconds * 1000),
        "speechify_enabled": bool(settings.speechify_api_key),
    }


# ---------------------------------------------------------------------------
# Session / plan endpoints
# ---------------------------------------------------------------------------

@app.post("/api/session")
async def create_session(payload: dict):
    topic = (payload or {}).get("topic", "").strip()
    if not topic:
        raise HTTPException(400, "topic is required")
    language = payload.get("guidance_language", DEFAULT_LANGUAGE)
    if not isinstance(language, str) or language not in SPEECHIFY_VOICES:
        raise HTTPException(400, "Unsupported spoken guidance language.")
    session = await manager.create(topic, guidance_language=language)
    if settings.has_real_claude() and not session.try_reserve_claude_call():
        steps, mocked, error = claude_client._mock_plan(topic, language), True, "per-session Claude call limit reached"
    else:
        language_options = {"language": language} if language != DEFAULT_LANGUAGE else {}
        steps, mocked, error = await claude_client.generate_plan(topic, **language_options)
    session.set_plan(steps, mocked, error)
    return session.to_public_dict()


@app.post("/api/session/{session_id}/guidance-audio")
async def guidance_audio(session_id: str, payload: dict):
    session = _require_session(session_id)
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > 2000:
        raise HTTPException(400, "Guidance text must be between 1 and 2000 characters.")
    if not settings.speechify_api_key:
        raise HTTPException(503, "Speechify is not configured.")
    try:
        audio = await asyncio.to_thread(speechify_tts.synthesize, text.strip(), session.guidance_language)
    except speechify_tts.SpeechifyUnavailable as exc:
        logger.warning("%s", exc)
        raise HTTPException(502, "Speechify could not generate the guidance audio.") from None
    return Response(content=audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/session/{session_id}")
async def get_session(session_id: str):
    session = _require_session(session_id)
    return session.to_public_dict()


@app.post("/api/session/{session_id}/step/complete")
async def complete_step(
    session_id: str,
    step_index: int = Query(...),
    attempt_id: int = Query(...),
    manual_override: bool = Query(default=False),
):
    """Requires the CALLER to name the exact step/attempt being completed --
    this is never inferred from "whatever the session is currently on", so a
    stale request (left over from an abandoned attempt, or simply wrong) is
    rejected rather than silently applied to whatever step happens to be
    current now. By default also requires a clip to have been successfully
    uploaded for this EXACT step/attempt pair first (see /clips and
    SessionState.uploaded_clips);
    manual_override=true is the explicit, deliberate way to complete a step
    with no recording -- it does not weaken the step/attempt identity check
    above."""
    session = _require_session(session_id)
    async with session.lock:
        changed, reason = session.complete_step(
            step_index=step_index, attempt_id=attempt_id, manual_override=manual_override
        )
    if reason == "attempt_mismatch":
        raise HTTPException(
            409,
            "step_index/attempt_id does not match this session's current step/attempt "
            "(stale or unrelated request) -- re-check state and retry with the current values",
        )
    if reason == "retry_required":
        raise HTTPException(409, "This take needs a retry; start a fresh attempt for this step.")
    if reason == "no_saved_clip":
        raise HTTPException(
            409,
            "no successfully uploaded clip exists yet for this attempt -- upload it first, "
            "or pass manual_override=true to complete this step without a recording",
        )
    body = session.to_public_dict()
    body["changed"] = changed  # False means "already completed" (duplicate call, safely ignored)
    return body


@app.post("/api/session/{session_id}/step/retry")
async def retry_step(session_id: str):
    session = _require_session(session_id)
    session.retry_step()
    return session.to_public_dict()


@app.post("/api/session/{session_id}/step/advance")
async def advance_step(session_id: str):
    session = _require_session(session_id)
    rt = session.current_runtime()
    if rt and not rt.completed:
        raise HTTPException(409, "current step is not marked complete yet")
    advanced = session.advance_step()
    body = session.to_public_dict()
    body["advanced"] = advanced
    body["finished"] = (not advanced) and bool(session.steps_runtime) and all(
        rt.completed for rt in session.steps_runtime
    )
    return body


# ---------------------------------------------------------------------------
# Clip storage
# ---------------------------------------------------------------------------

def _existing_attempt_clip(session: SessionState, attempt_id: int) -> dict:
    existing = [f for f in os.listdir(session.clips_dir) if f"_attempt{attempt_id}_" in f]
    return {
        "filename": existing[0] if existing else None,
        "duplicate": True,
        "size": os.path.getsize(os.path.join(session.clips_dir, existing[0])) if existing else 0,
    }


@app.post("/api/session/{session_id}/clips")
async def upload_clip(
    session_id: str,
    step_index: int = Form(...),
    step_title: str = Form(""),
    attempt_id: int | None = Form(default=None),
    file: UploadFile = File(...),
):
    session = _require_session(session_id)

    # Requirement fix #4: validate the claimed (step_index, attempt_id) pair
    # against the session's ACTUAL current step/attempt before accepting the
    # upload at all, rather than only keying the later idempotency/
    # completion check by attempt_id alone. Without this check, a clip
    # uploaded with a wrong or stale step_index (attempt_id happening to
    # still match the real current attempt) would be saved to disk and --
    # worse -- could go on to satisfy a DIFFERENT step's completion check,
    # since attempt_id is a session-wide monotonic counter, not scoped to a
    # single step. attempt_id=None (manual_override / "no recording" path)
    # is exempt -- there is no attempt-tagged clip for that endpoint to
    # confuse with another step's.
    if attempt_id is not None and not session.is_current_attempt(step_index, attempt_id):
        raise HTTPException(
            409,
            "step_index/attempt_id does not match this session's current step/attempt "
            "-- stale or mislabeled upload rejected",
        )

    data = await file.read()
    if not data:
        raise HTTPException(400, "uploaded clip was empty")

    # Concurrency: two near-simultaneous requests for the SAME attempt_id
    # (e.g. a frontend auto-retry racing the original, slow request) must
    # never both pass the idempotency check and both write a file. Reading
    # the file body above needs no lock (no shared state touched yet); the
    # check-write-mark sequence below is serialized per attempt_id so the
    # second request always sees the first one's result instead of racing
    # it. Uploads for DIFFERENT attempts never block each other.
    lock = session.get_upload_lock(attempt_id) if attempt_id is not None else None

    async def _do_upload() -> dict:
        if attempt_id is not None and session.is_clip_uploaded(step_index, attempt_id):
            return _existing_attempt_clip(session, attempt_id)

        safe_title = "".join(c for c in step_title if c.isalnum() or c in ("-", "_"))[:40] or "step"
        ts = int(time.time() * 1000)
        ext = _CONTENT_TYPE_EXTENSIONS.get((file.content_type or "").lower())
        if ext is None:
            # Fall back to whatever extension the browser's filename already
            # has (it reflects the MediaRecorder MIME type actually used),
            # rather than assuming .webm for everyone (Safari/iOS often
            # can't produce WebM at all).
            _, given_ext = os.path.splitext(file.filename or "")
            ext = given_ext if given_ext else ".webm"
        attempt_part = f"_attempt{attempt_id}" if attempt_id is not None else ""
        filename = f"step{step_index:02d}{attempt_part}_{safe_title}_{ts}{ext}"
        dest = os.path.join(session.clips_dir, filename)

        tmp_dest = dest + ".part"
        try:
            with open(tmp_dest, "wb") as f:
                f.write(data)
            os.replace(tmp_dest, dest)  # atomic on POSIX and Windows
        except OSError as exc:
            try:
                os.remove(tmp_dest)
            except OSError:
                pass
            raise HTTPException(500, f"failed to save clip: {exc}") from exc

        if attempt_id is not None:
            session.mark_clip_uploaded(step_index, attempt_id)
        return {"filename": filename, "size": len(data), "duplicate": False}

    if lock is not None:
        async with lock:
            return await _do_upload()
    return await _do_upload()


@app.get("/api/session/{session_id}/clips")
async def list_clips(session_id: str):
    session = _require_session(session_id)
    out = []
    for name in sorted(os.listdir(session.clips_dir)):
        if name.endswith(".part"):
            continue  # an in-progress/failed upload, not a finished clip
        path = os.path.join(session.clips_dir, name)
        if os.path.isfile(path):
            out.append({
                "filename": name,
                "size": os.path.getsize(path),
                "url": f"/api/session/{session_id}/clips/{name}",
            })
    return out


@app.get("/api/session/{session_id}/guided-export")
def guided_export(session_id: str):
    from .guided_export import export_guided_video

    return export_guided_video(_require_session(session_id))


@app.get("/api/session/{session_id}/clips/{filename}")
async def download_clip(session_id: str, filename: str):
    session = _require_session(session_id)
    path = _safe_clip_path(session, filename)
    if not os.path.isfile(path):
        raise HTTPException(404, "clip not found")
    media_type = "video/mp4" if filename.endswith(".mp4") else "video/webm"
    return FileResponse(path, media_type=media_type, filename=filename)


@app.delete("/api/session/{session_id}/clips/{filename}")
async def delete_clip(session_id: str, filename: str):
    session = _require_session(session_id)
    path = _safe_clip_path(session, filename)
    if os.path.isfile(path):
        os.remove(path)
        return {"deleted": True}
    raise HTTPException(404, "clip not found")


def _safe_clip_path(session: SessionState, filename: str) -> str:
    # Prevent path traversal: only allow plain filenames inside clips_dir.
    name = os.path.basename(filename)
    return os.path.join(session.clips_dir, name)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    return {
        "claude_configured": settings.has_real_claude(),
        "claude_model": settings.claude_model,
        "whisper_model_size": settings.whisper_model_path or settings.whisper_model_size,
        "whisper_language": settings.whisper_language or "auto",
        "sessions_active": len(manager.all_ids()),
        "access_protected": bool(settings.access_token),
    }


def _require_session(session_id: str) -> SessionState:
    session = manager.get(session_id)
    if session is None:
        raise HTTPException(404, "session not found")
    return session


# ---------------------------------------------------------------------------
# WebSocket: live frames / audio / control
# ---------------------------------------------------------------------------

def _trusted_text(session):
    return " ".join(seg.text for seg in session.transcript.segments if getattr(seg, "reliable", True))


def _shot_ready(session):
    step = session.current_step()
    rt = session.current_runtime()
    if not step or not rt or not session.recording_active or rt.completed or rt.retry_required:
        return False
    if step.evaluation_mode == "visual":
        return bool(session.recent_frames)
    if step.requires_face and not session.recent_frames:
        return False
    return (not session.speech.unavailable and session.speech.speech_version > 0
            and any(seg.reliable and seg.text.strip() and seg.end_ts > rt.resume_after_ts
                    for seg in session.transcript.segments))


def _review_ready(session):
    """Review timing is independent of recognized words or a speech pause."""
    step, rt = session.current_step(), session.current_runtime()
    if (not step or not rt or not session.recording_active
            or rt.completed or rt.retry_required or rt.auto_action_sent):
        return False
    return bool(session.recent_frames) or session.speech.audio_through > 0


def _retry_review_ready(session):
    """Do not turn missing/broken/pending speech processing into a retry."""
    if not _review_ready(session):
        return False
    if session.current_step().evaluation_mode == "visual":
        return bool(session.recent_frames)
    speech = session.speech
    return (not speech.unavailable
            and not session.transcription_unavailable_reason
            and speech.audio_through > 0
            and speech.transcribed_through >= speech.last_speech_packet_end)


def _pause_ready(session):
    return _shot_ready(session) and session.speech.ready(settings.speech_pause_seconds)


async def _maybe_auto_complete(session: SessionState, rt, step_index: int, attempt_id: int, result, emit):
    if (not settings.auto_complete_enabled or result.mocked or result.error
            or result.needs_confirmation or result.status not in ("complete", "retry")
            or not session.is_current_attempt(step_index, attempt_id)
            or not (_retry_review_ready(session) if result.status == "retry"
                    else _shot_ready(session)) or rt.auto_action_sent):
        return
    reason = result.observation
    if result.status == "retry":
        reason = result.retry_reason
        if not (reason and result.raw.get("criterion_failed") and result.raw.get("evidence")):
            return
        rt.retry_required = True
    rt.auto_action_sent = True
    emit({
        "type": "auto_action",
        "action": "stop_and_retry" if result.status == "retry" else "stop_and_complete",
        "step_index": step_index, "attempt_id": attempt_id,
        "reason": reason, "review_generation": rt.review_generation,
        "instruction": result.instruction if result.status == "retry" else None,
    })


async def _trigger_review(session: SessionState, emit, trigger: str, force: bool = False):
    rt = session.current_runtime()
    step = session.current_step()
    if not rt or not step or not _review_ready(session):
        return
    if trigger == "speech_pause" and not _pause_ready(session):
        return
    step_index, attempt_id = session.current_step_index, session.current_attempt_id
    speech_version = session.speech.speech_version
    generation = rt.review_generation
    was_recording = session.recording_active
    visual_revision = session.visual_revision
    async with session.lock:
        if rt.review_in_progress:
            return
        if not force and not session.review_cooldown_elapsed():
            return
        rt.review_in_progress = True
        rt.review_clock_ts = time.time()
    try:
        if settings.has_real_claude() and not session.try_reserve_claude_call():
            emit({"type": "review_status", "state": "limit_reached", "step_index": step_index, "attempt_id": attempt_id})
            return
        emit({"type": "review_status", "state": "requesting", "step_index": step_index, "attempt_id": attempt_id})
        language = session.guidance_language
        language_options = {"language": language} if language != DEFAULT_LANGUAGE else {}
        logger.info("shot-review session=%s step=%s attempt=%s trigger=%s speech_version=%s",
                    session.id, step_index, attempt_id, trigger, speech_version)
        result = await claude_client.request_review(
            topic=session.topic, step=step,
            frames=session.frames_since(rt.last_reviewed_frame_ts),
            transcript_excerpt=_trusted_text(session),
            quality_summary=session.quality_tracker.summary(),
            previous_feedback=rt.last_feedback,
            **language_options,
        )
        if (not session.is_current_attempt(step_index, attempt_id)
                or generation != rt.review_generation or (was_recording and not session.recording_active)
                or rt.auto_action_sent):
            return
        rt.last_review_ts = time.time()
        rt.last_reviewed_frame_ts = time.time()
        # A materially changed visual scene still invalidates old visual evidence.
        # The evidence already showed completion: later speech cannot undo it.
        changed = ((step.evaluation_mode == "visual" and session.visual_revision != visual_revision)
                   or (step.evaluation_mode == "speech" and result.status == "retry"
                       and session.speech.speech_version != speech_version))
        can_act = not changed and (_retry_review_ready(session) if result.status == "retry"
                                   else _shot_ready(session))
        if changed:
            emit({"type": "review_status", "state": "listening", "step_index": step_index, "attempt_id": attempt_id})
            return
        rt.last_feedback, rt.last_status = result.instruction, result.status
        # Mark the pause reviewed only AFTER deciding whether an automatic
        # action may be sent; ready() must remain true during that check.
        emit({"type": "review", "trigger": trigger, "step_index": step_index,
              "attempt_id": attempt_id, "observation": result.observation,
              "status": result.status, "instruction": result.instruction,
              "needs_confirmation": result.needs_confirmation,
              "retry_reason": result.retry_reason, "mocked": result.mocked, "error": result.error})
        if can_act:
            await _maybe_auto_complete(session, rt, step_index, attempt_id, result, emit)
        if step.evaluation_mode == "speech" and not result.error:
            session.speech.reviewed_version = speech_version
    finally:
        rt.review_in_progress = False


async def _frame_consumer(session: SessionState, emit):
    loop = asyncio.get_event_loop()
    while True:
        ts, jpeg_bytes, step_index, attempt_id = await session.frame_queue.get()
        if not session.is_current_attempt(step_index, attempt_id):
            continue  # stale frame from an abandoned attempt/step
        try:
            img = decode_jpeg(jpeg_bytes)
            if img is None:
                continue
            step = session.current_step()
            requires_face = step.requires_face if step else False
            # Capture the tracker object NOW (while this attempt is still
            # current): analyze() runs in a worker thread and may take long
            # enough that a retry/advance reassigns session.quality_tracker
            # to a brand-new instance before it returns. Analyzing against
            # this captured reference keeps that (now orphaned) object's
            # state self-contained -- it can never contaminate the new
            # attempt's tracker. The re-check right after the await is what
            # actually stops a late result from being shown to the user.
            tracker = session.quality_tracker
            signal = await loop.run_in_executor(None, tracker.analyze, img, requires_face)
            if not session.is_current_attempt(step_index, attempt_id):
                logger.info("dropping stale frame analysis for step=%s attempt=%s", step_index, attempt_id)
                continue  # the user retried/advanced while this was analyzing
            emit({**signal.to_dict(), "step_index": step_index, "attempt_id": attempt_id, "preview": False})
            session.add_recent_frame(ts, jpeg_bytes)
            if signal.scene_changed:
                session.visual_revision += 1
            if signal.scene_changed and session.recording_active and step and step.evaluation_mode == "visual":
                asyncio.create_task(_trigger_review(session, emit, "visual_change"))
        except Exception as exc:  # never let one bad frame kill the loop
            logger.warning("frame analysis error: %s", exc)


async def _preview_frame_consumer(session: SessionState, emit):
    """Pre-recording quality checks: frames sampled while the camera is on
    but "Start recording" hasn't been pressed yet (requirement #6). These
    never carry a step/attempt tag, are analyzed with a dedicated
    `preview_quality_tracker` kept entirely separate from the attempt-
    isolated `quality_tracker`, are never added to `recent_frames` (so they
    can never be sent to Claude), and never trigger a review -- only local
    OpenCV signals are computed, so this never causes a paid API call.
    Once recording starts, the frontend stops sending preview_frame
    messages and switches to attempt-tagged "frame" messages handled by
    _frame_consumer above, which is a fully separate code path and tracker,
    so no preview state leaks into a recording attempt."""
    loop = asyncio.get_event_loop()
    while True:
        jpeg_bytes = await session.preview_frame_queue.get()
        try:
            img = decode_jpeg(jpeg_bytes)
            if img is None:
                continue
            step = session.current_step()
            requires_face = step.requires_face if step else False
            signal = await loop.run_in_executor(
                None, session.preview_quality_tracker.analyze, img, requires_face
            )
            emit({**signal.to_dict(), "step_index": None, "attempt_id": None, "preview": True})
        except Exception as exc:
            logger.warning("preview frame analysis error: %s", exc)


async def _review_after_transcript(session: SessionState, emit, step_index: int, attempt_id: int):
    rt = session.current_runtime()
    if rt is None or rt.transcript_review_attempt == attempt_id:
        return
    rt.transcript_review_attempt = attempt_id
    try:
        while session.is_current_attempt(step_index, attempt_id) and _pause_ready(session) and not rt.auto_action_sent:
            if rt.review_in_progress:
                await asyncio.sleep(.02)
                continue
            await _trigger_review(session, emit, "speech_pause", force=True)
            return
    finally:
        if rt.transcript_review_attempt == attempt_id:
            rt.transcript_review_attempt = None


async def _audio_intake_consumer(session: SessionState, emit):
    """Fast local VAD runs independently of potentially slow Whisper.
    One decode per chunk; silence/noise alone never queues inference/reviews.
    """
    loop = asyncio.get_running_loop()
    while True:
        raw, start, end, si, ai = await session.audio_queue.get()
        if not session.is_current_attempt(si, ai):
            continue
        try:
            def inspect():
                pcm = transcription._decode_to_pcm(raw)
                return pcm, activity.speech_regions(pcm)
            pcm, regions = await loop.run_in_executor(None, inspect)
            if not session.is_current_attempt(si, ai):
                continue
            session.speech.unavailable = False
            session.speech.observe(start, end, regions)
            if regions:
                session.transcription_queue.put_nowait((pcm, start, end, si, ai))
            elif _pause_ready(session) and session.current_step().evaluation_mode == "speech":
                asyncio.create_task(_review_after_transcript(session, emit, si, ai))
        except Exception as exc:
            if session.is_current_attempt(si, ai):
                session.speech.unavailable = True
                emit({"type": "transcript_status", "available": False, "detail": "Local speech detection unavailable: " + type(exc).__name__,
                      "step_index": si, "attempt_id": ai})


async def _audio_consumer(session: SessionState, emit):
    while True:
        raw_bytes, start_ts, end_ts, step_index, attempt_id = await session.transcription_queue.get()
        rt = session.current_runtime()
        if not session.is_current_attempt(step_index, attempt_id) or (rt is not None and (rt.completed or rt.retry_required)):
            continue  # stale or already-finished audio does not need inference
        # Captured now, not read again later: start_new_attempt/retry_step
        # REASSIGN session.transcript to a new object (they never mutate the
        # old one in place -- see session.py), so even if this transcription
        # finishes after the user has already retried, it can only append
        # into this orphaned, abandoned TranscriptState -- never into the
        # new attempt's live transcript. The is_current_attempt re-check
        # below is what stops a late result from ever reaching the user.
        my_transcript = session.transcript
        try:
            seg = await transcription.transcribe_chunk(raw_bytes, start_ts, end_ts, my_transcript)
            if not session.is_current_attempt(step_index, attempt_id):
                logger.info("dropping stale transcription result for step=%s attempt=%s", step_index, attempt_id)
                continue  # the user retried/advanced while this was transcribing
            rt = session.current_runtime()
            if rt is not None and (rt.completed or rt.retry_required):
                continue
            session.transcription_unavailable_reason = None
            session.speech.transcribed_through = max(session.speech.transcribed_through, end_ts)
            session.speech.reliable_words = any(getattr(item, "reliable", True) for item in my_transcript.segments)
            if seg:
                emit({
                    "type": "transcript",
                    "step_index": step_index,
                    "attempt_id": attempt_id,
                    "text": seg.text,
                    "language": seg.language,
                    "start_ts": seg.start_ts,
                    "end_ts": seg.end_ts,
                    "full_text": my_transcript.full_text(),
                })
            elif my_transcript.silence_streak and my_transcript.silence_streak % 3 == 0:
                emit({"type": "transcript_status", "step_index": step_index, "attempt_id": attempt_id, "silence": True})
            # A fully duplicate overlap still finishes pending ASR work and can
            # make the already-observed pause ready for immediate evaluation.
            if _pause_ready(session) and session.current_step().evaluation_mode == "speech":
                asyncio.create_task(_review_after_transcript(session, emit, step_index, attempt_id))
        except transcription.TranscriptionUnavailable as exc:
            if not session.is_current_attempt(step_index, attempt_id):
                continue
            session.transcription_unavailable_reason = str(exc)
            emit({
                "type": "transcript_status", "step_index": step_index, "attempt_id": attempt_id,
                "available": False, "detail": str(exc),
            })
        except Exception as exc:
            logger.warning("audio processing error: %s", exc)
            if session.is_current_attempt(step_index, attempt_id):
                emit({
                    "type": "transcript_status", "step_index": step_index, "attempt_id": attempt_id,
                    "available": True, "detail": "transient error",
                })


async def _periodic_review_loop(session: SessionState, emit):
    while True:
        await asyncio.sleep(0.1)
        rt = session.current_runtime()
        if (session.recording_active and rt and not rt.auto_action_sent
                and time.time() - rt.review_clock_ts >= 5.0):
            await _trigger_review(session, emit, "periodic", force=False)


async def _prepare_expiry_loop(session: SessionState, emit):
    """Server-side backstop for an abandoned recording-start preparation.
    The frontend has its own (shorter) start-ack timeout and is expected to
    cancel proactively, but a browser that has crashed, been killed, or lost
    its network connection without a clean disconnect cannot be relied on
    to ever send that cancellation -- this loop notices and expires it
    independently, so "preparing" can never silently persist forever (and,
    more importantly, so recording_active -- which a preparation never sets
    on its own anyway -- can never be left stuck pending a confirmation that
    will now never arrive). Runs as its own task, so it keeps working even
    if the websocket's receive loop is itself stuck (e.g. a half-open
    connection that never raises)."""
    while True:
        await asyncio.sleep(1.0)
        expired = session.expire_stale_preparation(settings.recording_prepare_timeout_s)
        if expired is not None:
            logger.info(
                "expired abandoned recording preparation for session=%s step=%s attempt=%s",
                session.id, expired.get("step_index"), expired.get("attempt_id"),
            )
            emit({
                "type": "recording_prepare_expired",
                "step_index": expired.get("step_index"),
                "attempt_id": expired.get("attempt_id"),
                "start_request_id": expired.get("start_request_id"),
            })


@app.websocket("/ws/session/{session_id}")
async def ws_session(websocket: WebSocket, session_id: str):
    session = manager.get(session_id)
    if session is None:
        await websocket.close(code=4404)
        return

    await websocket.accept()
    out_queue: asyncio.Queue = asyncio.Queue()

    def emit(msg: dict):
        try:
            out_queue.put_nowait(msg)
        except asyncio.QueueFull:
            pass

    async def sender():
        while True:
            msg = await out_queue.get()
            if msg is None:
                return
            await websocket.send_text(json.dumps(msg))

    tasks = [
        asyncio.create_task(_frame_consumer(session, emit)),
        asyncio.create_task(_preview_frame_consumer(session, emit)),
        asyncio.create_task(_audio_intake_consumer(session, emit)),
        asyncio.create_task(_audio_consumer(session, emit)),
        asyncio.create_task(_periodic_review_loop(session, emit)),
        asyncio.create_task(_prepare_expiry_loop(session, emit)),
        asyncio.create_task(sender()),
    ]
    emit({"type": "connected", "claude_configured": settings.has_real_claude()})

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            mtype = msg.get("type")

            if mtype == "frame":
                step_index = msg.get("step_index", session.current_step_index)
                attempt_id = msg.get("attempt_id", session.current_attempt_id)
                if not session.is_current_attempt(step_index, attempt_id):
                    continue  # drop stale frame before it even reaches the queue
                jpeg_bytes = base64.b64decode(msg["data"])
                session.frame_queue.put_nowait(
                    (msg.get("ts", time.time()), jpeg_bytes, step_index, attempt_id)
                )

            elif mtype == "audio_chunk":
                step_index = msg.get("step_index", session.current_step_index)
                attempt_id = msg.get("attempt_id", session.current_attempt_id)
                if not session.is_current_attempt(step_index, attempt_id):
                    continue  # drop stale audio before it even reaches the queue
                raw_bytes = base64.b64decode(msg["data"])
                session.audio_queue.put_nowait((
                    raw_bytes, msg.get("start_ts", time.time()), msg.get("end_ts", time.time()),
                    step_index, attempt_id,
                ))

            elif mtype == "preview_frame":
                # Pre-recording only (requirement #6): no step/attempt tag,
                # never queued for Claude review, never added to
                # recent_frames. Accepted at any time, but the frontend only
                # sends these before "Start recording" is pressed.
                jpeg_bytes = base64.b64decode(msg["data"])
                session.preview_frame_queue.put_nowait(jpeg_bytes)

            elif mtype == "recording_state":
                active = bool(msg.get("active", False))
                if active:
                    # Correlated start handshake, step 1 of 2: the request
                    # enters PREPARING -- recording_active stays False (so
                    # no automatic review can fire) until the browser's own
                    # "capture_started" confirms capture actually started
                    # (see the capture_started/capture_failed branches
                    # below, and SessionState.begin_preparing_recording /
                    # confirm_capture_started). The frontend sends a unique
                    # start_request_id with every request, echoed back
                    # verbatim in "attempt_started"; it only honors a reply
                    # matching the exact request it is currently waiting on.
                    start_request_id = msg.get("start_request_id")
                    new_attempt = session.begin_preparing_recording(start_request_id)
                    emit({
                        "type": "attempt_started",
                        "step_index": session.current_step_index,
                        "attempt_id": new_attempt,
                        "start_request_id": start_request_id,
                    })
                else:
                    # Stop (a confirmed recording) or cancel (a still-
                    # preparing one). When the frontend names the exact
                    # step/attempt (a real stop) or step/start_request_id
                    # (a cancel of a still-pending start) it was acting on,
                    # that identity is matched before anything is cleared --
                    # a stale/delayed message for an attempt that has since
                    # been superseded can never stop or cancel a NEWER one.
                    # With none of those fields (a bare, untargeted stop),
                    # clears unconditionally.
                    step_index = msg.get("step_index")
                    attempt_id = msg.get("attempt_id")
                    start_request_id = msg.get("start_request_id")
                    if step_index is None and attempt_id is None and start_request_id is None:
                        session.stop_recording()
                    elif attempt_id is not None and step_index is not None:
                        session.stop_recording(step_index=step_index, attempt_id=attempt_id)
                    else:
                        session.cancel_preparing_recording(
                            step_index=step_index, start_request_id=start_request_id,
                        )

            elif mtype == "capture_started":
                # Correlated start handshake, step 2 of 2: the browser is
                # telling us its MediaRecorder + audio samplers actually
                # started, for the EXACT (step_index, attempt_id,
                # start_request_id) it was asked to prepare. Only a match
                # flips recording_active True -- a stale/duplicate/
                # mismatched confirmation changes nothing (see
                # SessionState.confirm_capture_started).
                step_index = msg.get("step_index")
                attempt_id = msg.get("attempt_id")
                start_request_id = msg.get("start_request_id")
                if step_index is not None and attempt_id is not None:
                    confirmed = session.confirm_capture_started(step_index, attempt_id, start_request_id)
                    if confirmed:
                        emit({
                            "type": "recording_confirmed",
                            "step_index": step_index,
                            "attempt_id": attempt_id,
                            "start_request_id": start_request_id,
                        })
                    else:
                        logger.info(
                            "dropping stale/mismatched capture_started for session=%s step=%s attempt=%s",
                            session.id, step_index, attempt_id,
                        )

            elif mtype == "capture_failed":
                # The browser's own capture call (getUserMedia/MediaRecorder)
                # threw. Cancel the matching preparation so no review can
                # ever be gated open by it; recording_active was never set
                # for it in the first place. Matched the same way a cancel
                # is, so a stale failure report can't cancel a newer
                # preparation it wasn't for.
                step_index = msg.get("step_index")
                attempt_id = msg.get("attempt_id")
                start_request_id = msg.get("start_request_id")
                session.cancel_preparing_recording(
                    step_index=step_index, attempt_id=attempt_id, start_request_id=start_request_id,
                )
                logger.info(
                    "browser reported capture_failed for session=%s step=%s attempt=%s: %s",
                    session.id, step_index, attempt_id, msg.get("reason"),
                )

            elif mtype == "client_save_status":
                # Static diagnostic labels only; never log token, media or transcript.
                stage = msg.get("stage")
                allowed = {"capture_stopping", "capture_stopped", "uploading", "upload_failed",
                           "saved", "completing", "completed", "advancing", "save_failed", "advance_failed"}
                si, ai = msg.get("step_index"), msg.get("attempt_id")
                if isinstance(stage, str) and stage in allowed and session.is_current_attempt(si, ai):
                    logger.info("phone-save session=%s step=%s attempt=%s stage=%s", session.id, si, ai, stage)

            elif mtype == "request_review":
                asyncio.create_task(_trigger_review(session, emit, "manual", force=True))

            elif mtype == "ping":
                emit({"type": "pong", "ts": time.time()})

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("websocket error: %s", exc)
    finally:
        # The browser is gone (cleanly or not) -- any confirmed recording or
        # still-preparing start it had in flight is abandoned with it. This
        # is the fast path for a clean disconnect; _prepare_expiry_loop is
        # the backstop for the unclean case (no exception ever raised here
        # at all, e.g. a silently dead connection) and is cancelled below
        # along with the other per-connection tasks either way.
        session.stop_recording()
        for t in tasks:
            t.cancel()
        await out_queue.put(None)


# ---------------------------------------------------------------------------
# Static frontend (mounted last so /api and /ws take precedence)
# ---------------------------------------------------------------------------

app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
