"""Run EditGlow and the guided camera on the same local ASGI server."""
from contextlib import asynccontextmanager
import logging
import os
import re
from pathlib import Path
import sys

from .api import app as editor

ROOT = Path(__file__).with_name("guided_filming_root.txt")
filming_root = Path(os.environ.get("REELFORGE_FILMING_ROOT") or ROOT.read_text(encoding="utf-8").strip())
backend = filming_root / "backend"
sys.path.insert(0, str(backend))
saved_environment = dict(os.environ)
original_cwd = Path.cwd()
try:
    from dotenv import dotenv_values

    # The two projects each retain their own provider credentials.
    values = dotenv_values(filming_root / ".env", encoding="utf-8-sig")
    for key, value in values.items():
        if value is not None:
            os.environ[key] = value
    # The editor captures keys on package import. Give the camera the same
    # server-side credentials only during its settings initialization.
    from .config import secret
    for name in ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "SPEECHIFY_API_KEY"):
        if not os.environ.get(name) and secret(name):
            os.environ[name] = secret(name)
    os.environ["GUIDED_FACE_MODEL"] = str(
        Path(__file__).with_name("models") / "face_detection_yunet_2023mar.onnx"
    )
    os.chdir(backend)
    from app.main import app as camera
    from app.config import settings

    settings.sessions_dir = str(Path(settings.sessions_dir).resolve())
    if settings.whisper_model_path:
        settings.whisper_model_path = str(Path(settings.whisper_model_path).resolve())
finally:
    os.chdir(original_cwd)
    for key in os.environ.keys() - saved_environment.keys():
        del os.environ[key]
    os.environ.update(saved_environment)
    sys.path.remove(str(backend))

from fastapi.responses import PlainTextResponse, RedirectResponse

from .saved_media import attach_camera
attach_camera(camera)

from .mobile import allowed_request

PREFIX = "/guided-shoot"


class _RedactGuidedToken(logging.Filter):
    def filter(self, record):
        if isinstance(record.args, tuple):
            record.args = tuple(
                re.sub(r"([?&]token=)[^&\s]*", r"\1[redacted]", arg)
                if isinstance(arg, str) and PREFIX + "/" in arg else arg
                for arg in record.args
            )
        return True


for logger_name in ("uvicorn.access", "uvicorn.error"):
    logging.getLogger(logger_name).addFilter(_RedactGuidedToken())


editor_lifespan = editor.router.lifespan_context


@asynccontextmanager
async def lifespan(app):
    async with editor_lifespan(app), camera.router.lifespan_context(camera):
        yield


editor.router.lifespan_context = lifespan


async def app(scope, receive, send):
    if scope["type"] not in ("http", "websocket"):
        await editor(scope, receive, send)
        return
    path = scope["path"]
    if path != PREFIX and not path.startswith(PREFIX + "/"):
        await editor(scope, receive, send)
        return

    headers = dict(scope.get("headers", []))
    host = headers.get(b"host", b"")
    origin = headers.get(b"origin")
    peer = scope.get("client")
    local = peer and peer[0] in ("127.0.0.1", "::1") and host in (b"localhost:8000", b"127.0.0.1:8000")
    if not allowed_request(scope):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            await PlainTextResponse("Guided shooting is available on this laptop.", 403)(scope, receive, send)
        return
    if path == PREFIX and scope["type"] == "http":
        await RedirectResponse(PREFIX + "/")(scope, receive, send)
        return

    child = dict(scope, path=path[len(PREFIX):])
    if "raw_path" in child:
        child["raw_path"] = child["raw_path"][len(PREFIX):]

    async def reply(message):
        if message["type"] == "http.response.start":
            message = dict(message, headers=[*message["headers"], (b"referrer-policy", b"no-referrer")])
        await send(message)

    await camera(child, receive, reply)
