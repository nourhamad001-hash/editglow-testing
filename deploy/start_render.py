"""Render entrypoint: fresh persistent storage, private first admin, combined app.

Never deletes or resets existing data. Provider keys are configured in Render,
not included in this deployment package.
"""
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


def configure():
    defaults = json.loads((ROOT / "deploy/runtime-defaults.json").read_text())
    for key, value in defaults.items():
        os.environ.setdefault(key, str(value))
    origin = (os.environ.get("REELFORGE_PUBLIC_URL")
              or os.environ.get("RENDER_EXTERNAL_URL", "")).strip().rstrip("/")
    parsed = urlsplit(origin)
    try:
        port = parsed.port
    except ValueError:
        raise RuntimeError("Invalid public HTTPS address.") from None
    if (parsed.scheme != "https" or not parsed.netloc or parsed.username
            or parsed.password or parsed.path or parsed.query or parsed.fragment):
        raise RuntimeError("Set REELFORGE_PUBLIC_URL to the Render HTTPS origin, without a path.")
    if os.environ.get("REELFORGE_MOBILE_ORIGIN", origin).rstrip("/") != origin:
        raise RuntimeError("REELFORGE_MOBILE_ORIGIN must match REELFORGE_PUBLIC_URL.")
    os.environ["REELFORGE_PUBLIC_URL"] = origin
    os.environ["REELFORGE_MOBILE_ORIGIN"] = origin
    data = Path(os.environ.setdefault("REELFORGE_DATA", "/data")).resolve()
    data.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SESSIONS_DIR", str(data / "guided-sessions"))
    os.environ.setdefault("HF_HOME", str(data / "model-cache"))
    os.environ.setdefault("REELFORGE_FILMING_ROOT", str(ROOT / "filming-assistant"))
    # One process owns the SQLite connection, session manager and upload state.
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    return data


def bootstrap_admin(data, password):
    from reelforge.accounts import Store
    email = os.environ["REELFORGE_ADMIN_EMAIL"].strip().lower()
    if not email or "," in email:
        raise RuntimeError("Choose one REELFORGE_ADMIN_EMAIL for this new deployment.")
    store = Store(str(data / "reelforge.db"))
    try:
        existing = store.q("SELECT id, is_admin, email_verified FROM users WHERE email=?", (email,))
        if existing:
            if not all(existing[0][1:]):
                raise RuntimeError("Existing account is not a verified admin. No account was changed.")
            print("Existing admin retained; password and videos were not changed.", flush=True)
            return
        if store.q("SELECT COUNT(*) FROM users")[0][0]:
            raise RuntimeError("Storage already contains accounts. Refusing to create a replacement admin.")
        if not password or len(password) < 12:
            raise RuntimeError("Set EDITGLOW_BOOTSTRAP_PASSWORD in Render to a private password of at least 12 characters.")
        uid = store.create_user(email, password, verified=True, admin=True)
        credits = int(os.environ.get("REELFORGE_FREE_CREDITS", "10"))
        if credits:
            store.add_credits(uid, credits, "initial pilot admin credits", "render-bootstrap-admin")
        print("Created the first admin in new storage. No old reels or accounts were imported.", flush=True)
    finally:
        store.db.close()


def drop_root(data):
    # A newly mounted disk can be root-owned even if /data was chowned
    # when building the image. Fix only the mount directory, then relinquish
    # root before imports, credential loading and request handling.
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        os.chown(data, 10001, 10001)
        os.setgroups([])
        os.setgid(10001)
        os.setuid(10001)
        os.environ["HOME"] = "/home/editglow"
    os.umask(0o077)


def main():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    data = configure()
    drop_root(data)
    password = os.environ.pop("EDITGLOW_BOOTSTRAP_PASSWORD", "")
    bootstrap_admin(data, password)
    del password
    import uvicorn
    from reelforge.guided_server import app
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "10000")),
                proxy_headers=True, forwarded_allow_ips="*", workers=1,
                server_header=False)


if __name__ == "__main__":
    main()
