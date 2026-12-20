"""Outgoing email (verification and password reset links). SMTP settings come from the environment.
With REELFORGE_MAIL_FILE set, messages are appended to that file instead (used by the tests)."""
import json, os, smtplib, ssl, time
from email.message import EmailMessage

def configured():
    return bool(os.environ.get("SMTP_HOST") or os.environ.get("REELFORGE_MAIL_FILE"))

def send(to, subject, body):
    f = os.environ.get("REELFORGE_MAIL_FILE")
    if f:
        with open(f, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"to": to, "subject": subject, "body": body, "at": time.time()}) + "\n")
        return
    host = os.environ.get("SMTP_HOST")
    if not host:
        raise RuntimeError("email is not configured")
    msg = EmailMessage()
    msg["From"] = os.environ.get("SMTP_FROM") or os.environ.get("SMTP_USER", "")
    msg["To"], msg["Subject"] = to, subject
    msg.set_content(body)
    port = int(os.environ.get("SMTP_PORT", "587"))
    s = None
    try:
        if port == 465:
            s = smtplib.SMTP_SSL(host, port, timeout=20, context=ssl.create_default_context())
        else:
            s = smtplib.SMTP(host, port, timeout=20)
            if os.environ.get("SMTP_STARTTLS", "1") != "0":
                s.starttls(context=ssl.create_default_context())
        if os.environ.get("SMTP_USER"):
            from . import config
            s.login(os.environ["SMTP_USER"], config.secret("SMTP_PASSWORD", "").replace(" ", ""), initial_response_ok=False)
        s.send_message(msg)
    finally:
        if s is not None:
            try:
                s.quit()
            except Exception:
                pass
