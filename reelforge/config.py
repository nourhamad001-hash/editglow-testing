"""Secrets: read once, then removed from the process environment.

The service starts other programs for the heavy work (ffmpeg and ffprobe for video, yt-dlp for reference
links, tesseract for reading text). A child program inherits its parent's environment, so if the API keys
stayed there, every one of those programs would carry them and a flaw in any of them could expose them.
capture() moves the secrets into this module at start-up; secret() hands them only to the code that needs them.

Preferred place for secrets on the server: deploy/secrets.env, mounted read-only at /run/secrets/editglow.env
(REELFORGE_SECRETS_FILE). Secrets kept there never become environment variables at all, so they are not in the
container settings, not in /proc/1/environ, and not in programs started with `docker compose exec`.
Secrets in deploy/.env still work (older setups); the file wins when both have a value.
"""
import os

NAMES = ("SPEECHIFY_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "HF_API_KEY_ID", "HF_API_KEY_SECRET", "HF_KEY", "HF_TOKEN", "PADDLE_WEBHOOK_SECRET",
         "SMTP_PASSWORD", "GOOGLE_CLIENT_SECRET", "MICROSOFT_CLIENT_SECRET", "REELFORGE_ACCESS_CODE", "REELFORGE_SIGNUP_CODE")
_SECRETS = {}

def _load_file(path):
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = (x.strip() for x in line.split("=", 1))
                if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
                    v = v[1:-1]
                if k in NAMES and v:
                    _SECRETS[k] = v
    except (OSError, UnicodeDecodeError):
        pass

def capture():
    for n in NAMES:
        if n in os.environ:
            _SECRETS[n] = os.environ.pop(n)
    _load_file(os.environ.get("REELFORGE_SECRETS_FILE", "/run/secrets/editglow.env"))

def secret(name, default=None):
    if name in os.environ:                       # set after start-up (a test, the command line): take it and hide it too
        _SECRETS[name] = os.environ.pop(name)
    return _SECRETS.get(name, default)

def has(name):
    return bool(secret(name))
