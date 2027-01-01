"""Account-scoped guided shoot recordings and Create-page B-roll selections."""
import asyncio
import copy
import hashlib
import importlib
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from types import SimpleNamespace

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection

log = logging.getLogger(__name__)
SESSION_ID = re.compile(r"[0-9a-f]{12}")
RECORD_ID = re.compile(r"[0-9a-f]{12}-[0-9a-f]{16}")
_owner_lock = threading.Lock()
_locks_lock = threading.Lock()
_save_locks = {}
_camera_modules = None
_api = None


def _modules():
    if _camera_modules is None:
        raise HTTPException(503, "Guided filming has not started. Restart EditGlow.")
    return _camera_modules


def _lock(uid, sid):
    with _locks_lock:
        return _save_locks.setdefault((uid, sid), threading.Lock())


def _folder(uid):
    return Path(_api.DATA) / "saved-shoots" / str(uid)


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _legacy_allowed(user, connection):
    peer = connection.scope.get("client")
    if not peer or peer[0] not in ("127.0.0.1", "::1", "testclient"):
        return False
    if user["is_admin"]:
        return True
    return _api.store.q("SELECT COUNT(*) FROM users WHERE deleted IS NULL")[0][0] == 1


def _owner(session):
    existing = getattr(session, "owner_id", None)
    if existing is not None:
        return existing
    path = Path(session.clips_dir).parent / "editglow-owner.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))["owner_id"]
    except (OSError, ValueError, KeyError):
        # An unreadable ownership record must not become an unowned session.
        raise HTTPException(409, "This filming session's ownership record could not be read.")


def _claim(session, uid):
    with _owner_lock:
        existing = _owner(session)
        if existing is not None and existing != uid:
            raise HTTPException(404, "Filming session not found.")
        _write_json(Path(session.clips_dir).parent / "editglow-owner.json", {"owner_id": uid})


def _session(sid, user, connection, claim=False):
    if not SESSION_ID.fullmatch(sid):
        raise HTTPException(404, "Filming session not found.")
    session = _modules().session.manager.get(sid)
    if session is None:
        raise HTTPException(404, "Filming session not found.")
    owner = _owner(session)
    if owner != user["id"] and not (owner is None and _legacy_allowed(user, connection)):
        raise HTTPException(404, "Filming session not found.")
    if claim and owner is None:
        _claim(session, user["id"])
    return session


def _records(uid):
    out = []
    folder = _folder(uid)
    for path in folder.glob("*.json"):
        if not RECORD_ID.fullmatch(path.stem):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("id") == path.stem and (folder / (path.stem + ".mp4")).is_file():
                out.append(record)
        except (OSError, ValueError):
            log.warning("Unreadable saved shoot metadata %s", path.name)
    return out


def _public(record):
    return {**record, "status": "saved", "url": "/api/saved-shoots/" + record["id"] + "/file"}


def _snapshot(session, partial=False):
    if session.recording_active or getattr(session, "preparing_recording", None):
        raise HTTPException(409, "Wait until filming has stopped before saving this shoot.")
    snapshot = copy.copy(session)
    snapshot.accepted_attempts = dict(session.accepted_attempts)
    if partial:
        snapshot.export_step_indices = [i for i, step in enumerate(session.steps_runtime)
                                        if step.completed and str(i) in snapshot.accepted_attempts]
    snapshot.steps_runtime = [SimpleNamespace(completed=step.completed) for step in session.steps_runtime]
    return snapshot


def save_shoot(session, uid, partial=False):
    """A saved MP4 is immutable. New accepted takes produce another version."""
    with _lock(uid, session.id):
        session = _snapshot(session, partial=partial)
        clips = _modules().export.accepted_clips(session)
        revision = [(path.name, path.stat().st_size, path.stat().st_mtime_ns) for path in clips]
        signature = hashlib.sha256(json.dumps(revision).encode()).hexdigest()[:16]
        record_id = session.id + "-" + signature
        folder = _folder(uid)
        destination = folder / (record_id + ".mp4")
        metadata = folder / (record_id + ".json")
        for record in _records(uid):
            if record["id"] == record_id:
                return _public(record)

        with _api.CLEAN_LOCK:
            if not _api.store.q("SELECT id FROM users WHERE id=? AND deleted IS NULL", (uid,)):
                raise HTTPException(410, "This AI Director account is no longer available.")
            folder.mkdir(parents=True, exist_ok=True)
        response = _modules().export.export_guided_video(session)
        temporary = None
        try:
            duration = _api.media.probe(str(response.path))["duration"]
            with tempfile.NamedTemporaryFile(dir=folder, suffix=".mp4", delete=False) as handle:
                temporary = Path(handle.name)
            shutil.copyfile(response.path, temporary)
            with _api.CLEAN_LOCK:
                if not _api.store.q("SELECT id FROM users WHERE id=? AND deleted IS NULL", (uid,)):
                    raise HTTPException(410, "This AI Director account is no longer available.")
                os.replace(temporary, destination)
                record = {
                    "id": record_id, "session_id": session.id, "topic": session.topic,
                    "language": session.guidance_language, "created": session.created_at,
                    "saved": time.time(), "duration": round(duration, 3), "shots": len(clips),
                    "size": destination.stat().st_size,
                    "partial": len(clips) < len(session.steps_runtime),
                }
                _write_json(metadata, record)
            return _public(record)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            if response.background:
                asyncio.run(response.background())


def list_shoots(user, connection):
    records = [_public(record) for record in _records(user["id"])]
    saved_sessions = {record["session_id"] for record in records}
    manager = _modules().session.manager
    manager.load_all_from_disk()
    for sid in manager.all_ids():
        if sid in saved_sessions:
            continue
        try:
            session = _session(sid, user, connection)
            if not session.steps_runtime or not all(step.completed for step in session.steps_runtime):
                continue
            row = {
                "session_id": sid, "topic": session.topic, "created": session.created_at,
                "language": session.guidance_language, "shots": len(session.steps_runtime),
                "status": "ready_to_save",
            }
            try:
                _modules().export.accepted_clips(_snapshot(session))
            except HTTPException as error:
                row.update(status="unavailable", detail=error.detail)
            records.append(row)
        except HTTPException:
            continue
    return sorted(records, key=lambda record: record.get("saved", record["created"]), reverse=True)


def bank_visuals(raw, uid, duration):
    try:
        requested = json.loads(raw)
    except (ValueError, TypeError):
        raise HTTPException(400, "B-roll selections could not be read.")
    if not isinstance(requested, list) or len(requested) > 30:
        raise HTTPException(400, "Choose up to 30 B-roll clips.")
    specs = []
    for item in requested:
        if not isinstance(item, dict) or not isinstance(item.get("bank_shot"), str):
            raise HTTPException(400, "Choose a saved B-roll clip.")
        shot = _api.store.bank_shot_get(uid, item["bank_shot"])
        if not shot or shot["status"] != "accepted" or not shot["path"] or not Path(shot["path"]).is_file():
            raise HTTPException(409, "A selected B-roll clip is no longer available. Choose it again.")
        at, seconds = item.get("src_at"), item.get("dur")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
               for value in (at, seconds)):
            raise HTTPException(400, "Enter a valid start time and duration for each B-roll clip.")
        if not 0 <= at < duration or not 0.8 <= seconds <= 8:
            raise HTTPException(400, "B-roll must start inside your main video and last between 0.8 and 8 seconds.")
        layout = item.get("layout")
        if layout not in ("full", "split"):
            raise HTTPException(400, "Choose full screen or split screen for B-roll.")
        specs.append({"type": "video", "bank_shot": item["bank_shot"],
                      "src_at": round(at, 3), "dur": round(seconds, 3), "layout": layout})
    return specs


class CaptureSavedShoots:
    """Associate new sessions with the editor account and archive completed shoots."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        connection = HTTPConnection(scope)
        try:
            user = await run_in_threadpool(_api.current_user, connection)
            path = scope["path"].removeprefix(scope.get("root_path", ""))
            match = re.match(r"^/(?:api|ws)/session/([0-9a-f]{12})(?:/|$)", path)
            session = None
            if match:
                session = await run_in_threadpool(_session, match[1], user, connection)
        except HTTPException as error:
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 4401 if error.status_code == 401 else 4404})
            else:
                await JSONResponse({"detail": error.detail}, error.status_code)(scope, receive, send)
            return

        create = scope["type"] == "http" and scope["method"] == "POST" and path == "/api/session"
        archive = bool(session and scope["type"] == "http" and scope["method"] == "POST"
                       and path.endswith(("/step/complete", "/step/advance")))
        status, body = 0, bytearray()

        async def reply(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            elif create and message["type"] == "http.response.body" and status == 200:
                body.extend(message.get("body", b""))
                if not message.get("more_body"):
                    sid = json.loads(body)["session_id"]
                    created = _modules().session.manager.get(sid)
                    await run_in_threadpool(_claim, created, user["id"])
            await send(message)

        await self.app(scope, receive, reply)
        if archive and status == 200 and all(step.completed for step in session.steps_runtime):
            try:
                await run_in_threadpool(_claim, session, user["id"])
                await run_in_threadpool(save_shoot, session, user["id"])
            except Exception:
                # The recordings are still saved in the original session.
                # Save/use from the library can retry an interrupted merge.
                log.exception("Automatic archive failed for filming session %s", session.id)


def attach_camera(camera):
    global _camera_modules
    if getattr(camera.state, "saved_media_attached", False):
        return
    package = next(route.endpoint.__module__.rsplit(".", 1)[0]
                   for route in camera.routes if getattr(route, "path", "") == "/api/session")
    _camera_modules = SimpleNamespace(
        session=importlib.import_module(package + ".session"),
        export=importlib.import_module(package + ".guided_export"),
    )
    camera.add_middleware(CaptureSavedShoots)
    camera.state.saved_media_attached = True


def _saved_source(record_id, user):
    if not RECORD_ID.fullmatch(record_id):
        raise HTTPException(404, "Saved shoot not found.")
    record = next((r for r in _records(user["id"]) if r["id"] == record_id), None)
    source = _folder(user["id"]) / (record_id + ".mp4")
    if record is None or not source.is_file():
        raise HTTPException(404, "This saved video is no longer available.")
    return record, source


def _call_with_saved_video(function_name, source, form, user):
    import inspect
    from fastapi import UploadFile
    from starlette.datastructures import Headers, UploadFile as StarletteUploadFile
    operation = getattr(_api, function_name, None)
    if not callable(operation) or inspect.iscoroutinefunction(operation):
        raise HTTPException(503, "This editor version needs inspection before server-side selection can be used.")
    signature = inspect.signature(operation)
    if not {"video", "user"}.issubset(signature.parameters):
        raise HTTPException(503, "Unsupported editor video operation. No edit was submitted.")
    options = {}
    for name, parameter in signature.parameters.items():
        if name in ("video", "user"):
            continue
        default = getattr(parameter.default, "default", parameter.default)
        if not (default is None or isinstance(default, (str, bool, int, float))):
            raise HTTPException(503, "Unsupported editor option: " + name)
        value = "" if name == "draft" else form.get(name, default)
        if isinstance(value, StarletteUploadFile) and name != "reference":
            raise HTTPException(400, "Unexpected uploaded field: " + name)
        options[name] = value
    with source.open("rb") as handle:
        video = UploadFile(file=handle, filename="guided-shoot.mp4", size=source.stat().st_size,
                           headers=Headers({"content-type": "video/mp4"}))
        return operation(video=video, user=user, **options)


def _submit_saved_job(record_id, form, user):
    nonce = form.get("saved_request", "")
    if not isinstance(nonce, str) or not re.fullmatch(r"[0-9a-f]{32}", nonce):
        raise HTTPException(400, "Missing edit request identifier. Select the saved shoot again.")
    _, source = _saved_source(record_id, user)
    with _lock(user["id"], "submit-" + nonce):
        receipt = _folder(user["id"]) / "submissions" / (nonce + ".json")
        if receipt.is_file():
            previous = json.loads(receipt.read_text(encoding="utf-8"))
            if previous.get("record_id") != record_id:
                raise HTTPException(409, "This request belongs to another saved shoot. Select your shoot again.")
            if previous.get("result"):
                return previous["result"]
            raise HTTPException(409, "This edit may already be starting. Check My reels before submitting it again.")
        _write_json(receipt, {"record_id": record_id, "created": time.time(), "state": "pending"})
        try:
            result = _call_with_saved_video("create_job", source, form, user)
        except HTTPException:
            receipt.unlink(missing_ok=True)
            raise
        _write_json(receipt, {"record_id": record_id, "created": time.time(), "result": result})
        return result


def _draft_saved_video(record_id, form, user):
    _, source = _saved_source(record_id, user)
    return _call_with_saved_video("draft_create", source, form, user)


def install(api):
    global _api
    _api = api
    router = APIRouter()

    @router.get("/api/saved-shoots")
    def saved_shoots(request: Request, user=Depends(api.current_user)):
        return list_shoots(user, request)

    @router.post("/api/saved-shoots/sessions/{sid}")
    def archive_session(sid: str, request: Request, user=Depends(api.current_user)):
        session = _session(sid, user, request, claim=True)
        return save_shoot(session, user["id"])

    @router.post("/api/saved-shoots/sessions/{sid}/close")
    async def close_saved_session(sid: str, request: Request, user=Depends(api.current_user)):
        session = _session(sid, user, request, claim=True)
        async with session.lock:
            snapshot = _snapshot(session, partial=True)
        if not snapshot.export_step_indices:
            return {"status": "empty", "session_id": sid}
        return await run_in_threadpool(save_shoot, snapshot, user["id"], True)

    @router.get("/api/saved-shoots/{record_id}/file")
    def saved_file(record_id: str, user=Depends(api.current_user)):
        if not RECORD_ID.fullmatch(record_id):
            raise HTTPException(404, "Saved shoot not found.")
        if not any(record["id"] == record_id for record in _records(user["id"])):
            raise HTTPException(404, "Saved shoot not found.")
        return FileResponse(_folder(user["id"]) / (record_id + ".mp4"), media_type="video/mp4",
                            filename="guided-shoot.mp4", content_disposition_type="inline", headers={"Cache-Control": "no-store"})

    @router.get("/api/saved-shoots/server-mode")
    def server_video_mode(user=Depends(api.current_user)):
        return {"mode": "server-video-1"}

    @router.post("/api/saved-shoots/{record_id}/jobs")
    async def create_saved_job(record_id: str, request: Request, user=Depends(api.current_user)):
        form = await request.form()
        return await run_in_threadpool(_submit_saved_job, record_id, form, user)

    @router.post("/api/saved-shoots/{record_id}/drafts")
    async def create_saved_draft(record_id: str, request: Request, user=Depends(api.current_user)):
        form = await request.form()
        return await run_in_threadpool(_draft_saved_video, record_id, form, user)

    from .reel_posters import install as install_reel_posters
    install_reel_posters(api)
    from .saved_shoot_posters import install as install_saved_shoot_posters
    install_saved_shoot_posters(api)
    api.app.include_router(router)
    if hasattr(api, "guided_shoot"):
        attach_camera(api.guided_shoot.app)
