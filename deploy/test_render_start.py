"""Local deployment checks; synthetic credentials, no provider calls."""
import importlib.util
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("start_render", ROOT / "deploy/start_render.py")
start = importlib.util.module_from_spec(spec)
spec.loader.exec_module(start)
sys.path.insert(0, str(ROOT))


def test_configure_rejects_insecure_or_mismatched_origins(monkeypatch, tmp_path):
    import pytest
    monkeypatch.setenv("REELFORGE_DATA", str(tmp_path))
    for value in ("http://example.com", "https://user:pass@example.com", "https://example.com/path"):
        monkeypatch.setenv("REELFORGE_PUBLIC_URL", value)
        with pytest.raises(RuntimeError):
            start.configure()
    monkeypatch.setenv("REELFORGE_PUBLIC_URL", "https://example.com")
    monkeypatch.setenv("REELFORGE_MOBILE_ORIGIN", "https://other.example.com")
    with pytest.raises(RuntimeError):
        start.configure()


def test_bootstrap_never_resets_accounts(monkeypatch, tmp_path):
    import pytest
    monkeypatch.setenv("REELFORGE_ADMIN_EMAIL", "admin@example.test")
    monkeypatch.setenv("REELFORGE_FREE_CREDITS", "10")
    start.bootstrap_admin(tmp_path, "example-test-password-only")
    db = sqlite3.connect(tmp_path / "reelforge.db")
    before = db.execute("SELECT id,pw_hash,salt FROM users").fetchall()
    start.bootstrap_admin(tmp_path, "different-example-test-password")
    assert before == db.execute("SELECT id,pw_hash,salt FROM users").fetchall()
    monkeypatch.setenv("REELFORGE_ADMIN_EMAIL", "another@example.test")
    with pytest.raises(RuntimeError, match="already contains accounts"):
        start.bootstrap_admin(tmp_path, "different-example-test-password")
    assert db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1
    db.close()


def test_combined_service_fresh_login_storage_and_camera(monkeypatch, tmp_path):
    monkeypatch.setenv("REELFORGE_ADMIN_EMAIL", "admin@example.test")
    monkeypatch.setenv("REELFORGE_DATA", str(tmp_path))
    monkeypatch.setenv("RENDER_EXTERNAL_URL", "https://editglow-test.onrender.com")
    monkeypatch.delenv("REELFORGE_PUBLIC_URL", raising=False)
    monkeypatch.delenv("REELFORGE_MOBILE_ORIGIN", raising=False)
    monkeypatch.setenv("CLAUDE_MOCK", "true")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-not-a-real-key")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-not-a-real-key")
    monkeypatch.setenv("SPEECHIFY_API_KEY", "test-speechify-not-a-real-key")
    start.configure()
    # Package import may have happened in the bootstrap test. Recapture only
    # these synthetic values, exactly as a new server process does on import.
    from reelforge import config
    config.capture()
    start.bootstrap_admin(tmp_path, "example-test-password-only")
    from reelforge.guided_server import app
    from app.config import settings
    assert settings.anthropic_api_key == "test-anthropic-not-a-real-key"
    assert settings.groq_api_key == "test-groq-not-a-real-key"
    assert settings.speechify_api_key == "test-speechify-not-a-real-key"
    assert not any(os.environ.get(k) for k in ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "SPEECHIFY_API_KEY"))
    from fastapi.testclient import TestClient
    origin = os.environ["REELFORGE_PUBLIC_URL"]
    with TestClient(app, base_url=origin) as client:
        assert client.get("/healthz").status_code == 200
        status = client.get("/api/mobile/status").json()
        assert status["origin"] == origin and status["protocol"] == 1
        assert client.get("/api/saved-shoots").status_code == 401
        login = client.post("/api/login", json={"email": "admin@example.test", "password": "example-test-password-only"}, headers={"origin": origin})
        assert login.status_code == 200, login.text
        assert client.get("/api/me").status_code == 200
        assert client.get("/api/saved-shoots").json() == []
        assert client.get("/guided-shoot/api/client-config").status_code == 200
        made = client.post("/guided-shoot/api/session", json={"topic": "deployment test"}, headers={"origin": origin})
        assert made.status_code == 200, made.text
        sid = made.json()["session_id"]
        with client.websocket_connect(origin.replace("https://", "wss://") + "/guided-shoot/ws/session/" + sid, headers={"origin": origin}) as ws:
            assert ws.receive_json()["type"] == "connected"
            ws.send_json({"type": "ping"})
            assert ws.receive_json()["type"] == "pong"
        clip = tmp_path / "synthetic.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=160x240:r=15",
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000", "-t", "0.6",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(clip)], check=True)
        uploaded = client.post("/guided-shoot/api/session/" + sid + "/clips",
                               data={"step_index": "0", "step_title": "Deployment test"},
                               files={"file": ("synthetic.mp4", clip.read_bytes(), "video/mp4")}, headers={"origin": origin})
        assert uploaded.status_code == 200, uploaded.text
        filename = uploaded.json()["filename"]
        saved = client.get("/guided-shoot/api/session/" + sid + "/clips/" + filename)
        assert saved.status_code == 200 and saved.content == clip.read_bytes()
        assert client.get("/download/android/info").json()["ready"] is True
        part = client.get("/download/android/EditGlow.apk", headers={"range": "bytes=0-31"})
        assert part.status_code == 206 and len(part.content) == 32
        assert client.get("/download/android/qr.svg").status_code == 200
        assert (tmp_path / "guided-sessions").is_dir()
