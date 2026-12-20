"""Mobile compatibility for the existing EditGlow server; no provider credentials in the app."""
from collections import OrderedDict
import os
import re
import secrets
import threading
import time
from urllib.parse import urlsplit

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from starlette.responses import Response

_PROTOCOL = 1
_tickets = OrderedDict()
_lock = threading.Lock()


def configured_origin():
    value = os.environ.get("REELFORGE_MOBILE_ORIGIN", "").strip().rstrip("/")
    try:
        parsed = urlsplit(value)
        valid = (parsed.scheme == "https" and parsed.netloc and not parsed.username
                 and not parsed.password and not parsed.path and not parsed.query and not parsed.fragment)
        # Validate the port as well.
        parsed.port
    except ValueError:
        valid = False
    return value if valid else ""


def allowed_request(scope):
    """Retain local desktop use; enable only the configured same HTTPS origin remotely."""
    headers = dict(scope.get("headers", []))
    host = headers.get(b"host", b"").decode("latin1")
    origin = headers.get(b"origin", b"").decode("latin1")
    peer = scope.get("client")
    local = bool(peer and peer[0] in ("127.0.0.1", "::1")
                 and host in ("localhost:8000", "127.0.0.1:8000"))
    if local and (not origin or origin == "http://" + host):
        return True
    expected = configured_origin()
    if not expected or scope.get("scheme") not in ("https", "wss"):
        return False
    if "https://" + host != expected:
        return False
    if scope["type"] == "websocket":
        return origin == expected
    return not origin or origin == expected


def download_name(path):
    """Only existing read-only account-scoped export routes may be ticketed."""
    rules = [
        (r"/api/jobs/[a-zA-Z0-9_-]+/video", "editglow-reel.mp4"),
        (r"/api/jobs/[a-zA-Z0-9_-]+/export", "editglow-project.zip"),
        (r"/api/jobs/[a-zA-Z0-9_-]+/notes", "editglow-notes.md"),
        (r"/api/saved-shoots/[0-9a-f]{12}-[0-9a-f]{16}/file", "guided-shoot.mp4"),
        (r"/api/splitscreen/[a-zA-Z0-9_-]+/file", "editglow-splitscreen.mp4"),
        (r"/api/carousels/[a-zA-Z0-9_-]+/export", "editglow-carousel.zip"),
        (r"/api/account/data", "editglow-account.json"),
        (r"/api/studio/[0-9]+/file", "editglow-visual.png"),
    ]
    return next((name for pattern, name in rules if re.fullmatch(pattern, path)), None)


class _Download(Response):
    def __init__(self, api, request, ticket):
        super().__init__()
        self.api, self.request, self.ticket = api, request, ticket

    async def __call__(self, scope, receive, send):
        entry = self.ticket
        original = self.request.scope
        # Replay this one read through the ordinary endpoint, including its ownership checks.
        headers = [(k, v) for k, v in original.get("headers", [])
                   if k not in (b"cookie", b"authorization", b"x-editglow-download", b"content-length", b"range")]
        headers += entry["auth"]
        child = dict(original, path=entry["path"], raw_path=entry["path"].encode(),
                     query_string=b"", method="GET", headers=headers)
        async def reply(message):
            if message["type"] == "http.response.start":
                message = dict(message, headers=[*message.get("headers", []),
                    (b"cache-control", b"no-store"), (b"referrer-policy", b"no-referrer")])
            await send(message)
        await self.api.app(child, receive, reply)


def install(api):
    if getattr(api.app.state, "mobile_installed", False):
        return
    router = APIRouter()

    @router.get("/api/mobile/status")
    def status():
        return {"application": "EditGlow", "protocol": _PROTOCOL, "origin": configured_origin(),
                "client": "hybrid", "authentication": "existing-cookie-login"}

    @router.post("/api/mobile/download-tickets")
    def issue(request: Request, body: dict = Body(...), user=Depends(api.current_user)):
        if not allowed_request(request.scope):
            raise HTTPException(403, "Use your configured HTTPS server.")
        # Require a browser origin here; no cross-site token issuance.
        origin = request.headers.get("origin", "")
        if not origin or origin != str(request.base_url).rstrip("/"):
            raise HTTPException(403, "Download must start in EditGlow.")
        path = body.get("path")
        name = download_name(path) if isinstance(path, str) and len(path) < 256 else None
        if not name:
            raise HTTPException(400, "Unsupported download. Use the video's Download or Export button.")
        if path.startswith("/api/studio/"):
            asset = api.store.asset_get(int(path.split("/")[3]))
            if not asset or asset["user_id"] != user["id"] or not asset["path"]:
                raise HTTPException(404, "No such visual.")
            name = os.path.basename(asset["path"])
        now = time.monotonic()
        with _lock:
            for key in list(_tickets):
                if _tickets[key]["expires"] <= now:
                    del _tickets[key]
            if len(_tickets) >= 1024 or sum(x["uid"] == user["id"] for x in _tickets.values()) >= 16:
                raise HTTPException(429, "Finish a download before starting another.")
            key, secret = secrets.token_hex(16), secrets.token_hex(32)
            _tickets[key] = {"secret": secret, "uid": user["id"], "path": path, "expires": now + 90,
                            "auth": [(k, v) for k, v in request.scope["headers"] if k in (b"cookie", b"authorization")]}
        return {"path": "/api/mobile/downloads/" + key, "secret": secret, "filename": name, "expires_in": 90}

    @router.get("/api/mobile/downloads/{key}")
    def download(key: str, request: Request):
        if not allowed_request(request.scope):
            raise HTTPException(403, "Use your configured HTTPS server.")
        given = request.headers.get("x-editglow-download", "")
        with _lock:
            item = _tickets.get(key)
            if not item or item["expires"] <= time.monotonic():
                _tickets.pop(key, None)
                raise HTTPException(410, "Download expired. Start it again.")
            if not secrets.compare_digest(item["secret"], given):
                raise HTTPException(403, "Invalid download.")
            del _tickets[key]
        return _Download(api, request, item)

    api.app.include_router(router)
    api.app.state.mobile_installed = True
