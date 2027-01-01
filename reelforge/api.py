"""AI Director web service: accounts, credits, payments and the editor.

Sign-in: email + password (address verified by an emailed link), or Google / Microsoft.
Credits: the price of an edit follows its length, language, style matching and generated seconds
(pricing.py). The quote is reserved when the edit starts; afterwards the actual amount is charged and
any difference returned. A failed edit returns everything.
Money: Paddle checkout confirmed by a signed webhook (one-time packs and monthly plans), or a manual
top-up by an admin. Single worker and local disk: a pilot, not yet built for scale."""
import base64, io, json, logging, math, os, re, secrets, shutil, subprocess, threading, time, uuid
import qrcode
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from . import accounts, carousel as carousellib, clone, config, cuts, director, directives, fetch, filming, legal, llm, mail, media, oauth, pipeline, planner, pricing, render, splitscreen as splitscreenlib, style as stylelib
from . import assist, autovis, brand as brandlib, cloud_asr, hooks, transcribe

from .readiness import check_text_support
check_text_support()

E = os.environ.get
DATA = E("REELFORGE_DATA", os.path.join(os.getcwd(), "jobs"))
MAX_MB = int(E("REELFORGE_MAX_MB", "500"))
MAX_MINUTES = int(E("REELFORGE_MAX_MINUTES", "10"))
ACCESS = config.secret("REELFORGE_ACCESS_CODE", "")        # optional extra gate for a private pilot
ADMIN_EMAIL = E("REELFORGE_ADMIN_EMAIL", "").strip().lower()   # one address, or several separated by commas
ADMINS = {a.strip() for a in ADMIN_EMAIL.split(",") if a.strip()}
FREE_CREDITS = int(E("REELFORGE_FREE_CREDITS", "10"))
SIGNUP_CODE = config.secret("REELFORGE_SIGNUP_CODE", "")   # if set, sign-up needs this invite code
ALLOW_UNVERIFIED = E("REELFORGE_ALLOW_UNVERIFIED", "0") == "1"   # development only
COOKIE_SECURE = E("REELFORGE_COOKIE_SECURE", "1") != "0"
PUBLIC_URL = E("REELFORGE_PUBLIC_URL", "").rstrip("/")     # https://your-domain, used in emails and sign-in redirects
PADDLE = {"token": E("PADDLE_CLIENT_TOKEN", ""), "env": E("PADDLE_ENV", "sandbox"),
          "secret": config.secret("PADDLE_WEBHOOK_SECRET", ""), "tolerance": int(E("PADDLE_TOLERANCE_SECONDS", "5"))}
try:   # {"pri_...": {"name": "Creator", "credits": 200, "label": "19 USD / month", "kind": "subscription" | "pack"}}
    PRICES = json.loads(E("PADDLE_PRICES", "{}"))
except ValueError:
    PRICES = {}
KEEP_DAYS = int(E("REELFORGE_KEEP_DAYS", "30"))            # reels, uploads and library items are deleted after this many days (0: never)
REFUND_DAYS = int(E("REELFORGE_REFUND_DAYS", "14"))        # change-of-mind window written in the refund policy
LEGAL = {"company": E("REELFORGE_COMPANY", "").strip(), "address": E("REELFORGE_COMPANY_ADDRESS", "").strip(),
         "email": E("REELFORGE_SUPPORT_EMAIL", "").strip(), "law": E("REELFORGE_LAW", "Lebanon").strip(),
         "updated": E("REELFORGE_LEGAL_DATE", "").strip(), "mail_provider": E("REELFORGE_MAIL_PROVIDER", "").strip()}

app = FastAPI(title="AI Director", docs_url=None, redoc_url=None, openapi_url=None)   # no public API explorer

class _RedactPairingTokens(logging.Filter):
    """The phone-pairing QR code is, deliberately, a bearer credential in a URL (/film/{token} and the two
    /api/pair/{token}/... routes it talks to) -- that's what makes it scannable. uvicorn's own access log
    would otherwise print that token, in clear, to stdout/whatever log aggregator is watching it, on every
    request -- a wider-reach leak than the database (which only ever holds its SHA-256 hash). This filter
    rewrites the token out of the request line before uvicorn's access logger formats it, the same way the
    hash-only storage keeps the raw token out of the database."""
    _PAT = re.compile(r"(/(?:film|api/pair)/)[^/?\s]+")

    def filter(self, record):
        if record.args and len(record.args) >= 3 and isinstance(record.args[2], str):
            args = list(record.args)
            args[2] = self._PAT.sub(r"\1[redacted]", args[2])
            record.args = tuple(args)
        return True

logging.getLogger("uvicorn.access").addFilter(_RedactPairingTokens())

os.makedirs(DATA, exist_ok=True)
store = accounts.Store(os.path.join(DATA, "reelforge.db"))
store.interrupt_unfinished()
LIVE, LOCK, POOL = {}, threading.Lock(), ThreadPoolExecutor(max_workers=1)

def _drafts_interrupted():
    """A restart stops any draft that was being prepared; say so instead of leaving it 'working' for ever."""
    root = os.path.join(DATA, "drafts")
    for u in (os.listdir(root) if os.path.isdir(root) else []):
        for did in (os.listdir(os.path.join(root, u)) if os.path.isdir(os.path.join(root, u)) else []):
            p = os.path.join(root, u, did, "draft.json")
            try:
                with open(p, encoding="utf-8") as f:
                    m = json.load(f)
                if m.get("status") == "working":
                    m.update(status="failed", error="The service restarted while the AI was listening. Edit as usual, or draft again.")
                    with open(p, "w", encoding="utf-8") as f:
                        json.dump(m, f)
            except (OSError, ValueError):
                pass

_drafts_interrupted()
EXPORT_LOCK = threading.Lock()
COOKIE, _MAIL_AT = "rf_session", {}
OPEN_PATHS = ("/healthz", "/api/billing/paddle/webhook", "/terms", "/privacy", "/refunds")   # policy pages stay public

@app.middleware("http")
async def guard(request: Request, call_next):
    path = request.url.path
    if ACCESS and path not in OPEN_PATHS and not path.startswith(("/auth/", "/fonts/")):
        import base64
        h = request.headers.get("authorization", "")
        try:
            given = base64.b64decode(h.split(" ", 1)[1]).decode().split(":", 1)[1] if h.lower().startswith("basic ") else ""
        except Exception:
            given = ""
        if not secrets.compare_digest(given.encode(), ACCESS.encode()):
            return Response("Access code required", 401, {"WWW-Authenticate": 'Basic realm="AI Director"'})
    # Cookie-authenticated writes must come from our own pages (cross-site request forgery guard).
    if request.method not in ("GET", "HEAD", "OPTIONS") and path != "/api/billing/paddle/webhook":
        origin = request.headers.get("origin") or request.headers.get("referer")
        if origin and urlparse(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "cross-site request refused"}, 403)
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")      # reset links must not leak through the Referer header
    if path.startswith(("/film/", "/api/pair/")):          # the phone-pairing token lives in this URL; never cache it
        resp.headers["Cache-Control"] = "no-store"
    if COOKIE_SECURE:                                                  # the live site is HTTPS only; browsers remember that
        resp.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
    return resp

def base_url(request):
    return PUBLIC_URL or f"{request.url.scheme}://{request.headers.get('host')}"

def current_user(request: Request):
    u = store.user_for(request.cookies.get(COOKIE))
    if not u:
        raise HTTPException(401, "Please log in.")
    if not u["is_admin"] and u["verified"] and u["email"] in ADMINS:   # admin address set or changed after sign-up
        store.set_admin(u["id"])
        u["is_admin"] = True
    return u

def admin_user(user=Depends(current_user)):
    if not user["is_admin"]:
        raise HTTPException(403, "Admins only.")
    return user

def _plan(uid):
    s = store.sub_for(uid)
    if not s:
        return None
    return {"name": PRICES.get(s["price_id"], {}).get("name", "Monthly plan"), "status": s["status"]}

def _me(u):
    return {"email": u["email"], "is_admin": u["is_admin"], "verified": u["verified"], "credits": store.balance(u["id"]),
            "plan": _plan(u["id"]), "pricing": pricing.table(),
            "auto_broll": bool(llm.available() and E("REELFORGE_PROVIDER", "")), "screens": True, "keep_days": KEEP_DAYS,
            "multilingual": transcribe.multilingual_available() or cloud_asr.available(), "ai": llm.available(),
            "cutout": _cutout_ok()}

def _cutout_ok():
    try:
        from . import fx
        return fx.cutout_available()
    except Exception:
        return False

def _set_session(resp, uid):
    resp.set_cookie(COOKIE, store.new_session(uid), max_age=accounts.SESSION_DAYS * 86400, httponly=True,
                    samesite="lax", secure=COOKIE_SECURE, path="/")
    return resp

def _send_link(request, uid, email, kind):
    """Email a one-time link. Returns False if mail is off, this address was mailed in the last minute, or delivery failed."""
    if not mail.configured() or time.time() - _MAIL_AT.get((email, kind), 0) < 60:
        return False
    if kind == "verify":
        link = f"{base_url(request)}/api/verify?token={store.make_token(uid, 'verify', 48 * 3600)}"
        subject = "Confirm your AI Director email"
        body = (f"Welcome to EditGlow.\n\nConfirm your email address to start editing:\n{link}"
                f"\n\nThe link works for 48 hours. If you did not sign up, ignore this message.")
    else:
        link = f"{base_url(request)}/?reset={store.make_token(uid, 'reset', 3600)}"
        subject = "Reset your AI Director password"
        body = (f"Use this link to choose a new password:\n{link}"
                f"\n\nThe link works for 1 hour and only once. If you did not ask for it, ignore this message.")
    try:
        mail.send(email, subject, body)
    except Exception as exc:
        print(f"email send failed ({kind} -> {email}): {type(exc).__name__}: {exc}", flush=True)
        return False
    _MAIL_AT[(email, kind)] = time.time()
    return True

# ---------- accounts ----------
@app.get("/api/auth/config")
def auth_config():
    return {"providers": oauth.enabled(), "password_signup": mail.configured() or ALLOW_UNVERIFIED,
            "invite_required": bool(SIGNUP_CODE), "password_recovery": mail.configured()}

@app.post("/api/signup")
def signup(request: Request, email: str = Body(...), password: str = Body(...), invite: str = Body("")):
    if SIGNUP_CODE and not secrets.compare_digest((invite or "").encode(), SIGNUP_CODE.encode()):
        raise HTTPException(403, "Sign-up needs a valid invite code.")
    if not (mail.configured() or ALLOW_UNVERIFIED):
        raise HTTPException(503, "Email sign-up is not switched on. Use Google or Microsoft to sign in.")
    email_norm = (email or "").strip().lower()
    uid = None
    try:
        uid = store.create_user(email, password)
    except ValueError as e:
        if "already exists" not in str(e):
            raise HTTPException(400, str(e))
        # The account exists. This can happen when a previous sign-up succeeded but the
        # verification email failed and the user is retrying. Confirm ownership via the
        # supplied credentials before allowing the session to continue.
        try:
            uid = store.check_login(email, password, request.client.host if request.client else "")
        except (ValueError, PermissionError):
            raise HTTPException(400, str(e))
        u = store.user(uid)
        if u["verified"]:
            raise HTTPException(400, str(e))          # already verified: a true duplicate sign-up
    if not mail.configured():                          # development / ALLOW_UNVERIFIED mode
        store.mark_verified(uid, FREE_CREDITS, email_norm in ADMINS)
        return _set_session(JSONResponse(_me(store.user(uid))), uid)
    sent = _send_link(request, uid, email_norm, "verify")
    resp = _me(store.user(uid))
    if not sent:
        # The account was created (or already existed) but we could not send the email right
        # now — either delivery failed or it was recently rate-limited. The user is signed in
        # and can request a resend from their account page.
        resp["email_error"] = ("We couldn't send the confirmation email. "
                               "Use 'Resend verification' from your account to try again.")
    return _set_session(JSONResponse(resp), uid)

@app.get("/api/verify")
def verify(token: str = ""):
    uid = store.use_token(token, "verify")
    if not uid:
        return RedirectResponse("/?verified=0", 303)
    u = store.user(uid)
    if not u["verified"]:
        store.mark_verified(uid, FREE_CREDITS, u["email"] in ADMINS)
    return RedirectResponse("/?verified=1", 303)

@app.post("/api/resend-verification")
def resend(request: Request, user=Depends(current_user)):
    if user["verified"]:
        return {"sent": False, "detail": "This email is already confirmed."}
    last = _MAIL_AT.get((user["email"], "verify"), 0)
    if mail.configured() and time.time() - last < 60:
        return {"sent": False, "detail": "A verification email was just sent. Please wait a minute before trying again."}
    sent = _send_link(request, user["id"], user["email"], "verify")
    if not sent:
        return {"sent": False, "detail": "Could not send the verification email. Please try again shortly."}
    return {"sent": True, "detail": None}

@app.post("/api/login")
def login(request: Request, email: str = Body(...), password: str = Body(...)):
    try:
        uid = store.check_login(email, password, request.client.host if request.client else "")
    except PermissionError as e:
        raise HTTPException(429, str(e))
    except ValueError as e:
        raise HTTPException(401, str(e))
    return _set_session(JSONResponse(_me(store.user(uid))), uid)

@app.post("/api/password/forgot")
def forgot(request: Request, email: str = Body(..., embed=True)):
    if not mail.configured():
        raise HTTPException(503, "Password reset email is not configured. Contact the administrator.")
    uid = store.user_by_email(email)
    try:
        if uid:
            _send_link(request, uid, email.strip().lower(), "reset")
    except Exception as e:
        # Do not reveal account existence or expose SMTP details to the browser.
        print(f"password reset email failed: {type(e).__name__}", flush=True)
    return {"ok": True}

@app.post("/api/password/reset")
def reset(token: str = Body(...), password: str = Body(...)):
    if len(password or "") < 10:
        raise HTTPException(400, "Use a password of at least 10 characters.")
    uid = store.use_token(token, "reset")
    if not uid:
        raise HTTPException(400, "This reset link is no longer valid. Ask for a new one.")
    store.set_password(uid, password)
    u = store.user(uid)
    if not u["verified"]:                                  # the link arrived in their inbox: that proves the address
        store.mark_verified(uid, FREE_CREDITS, u["email"] in ADMINS)
    return _set_session(JSONResponse(_me(store.user(uid))), uid)

@app.post("/api/logout")
def logout(request: Request):
    store.end_session(request.cookies.get(COOKIE))
    r = JSONResponse({"ok": True})
    r.delete_cookie(COOKIE, path="/")
    return r

@app.get("/auth/{provider}/start")
def oauth_start(provider: str, request: Request):
    if not oauth.conf(provider):
        raise HTTPException(404, "That sign-in method is not switched on.")
    url, state, nonce, verifier = oauth.begin(provider, f"{base_url(request)}/auth/{provider}/callback")
    store.oauth_state_new(provider, state, nonce, verifier)
    return RedirectResponse(url, 303)

@app.get("/auth/{provider}/callback")
def oauth_callback(provider: str, request: Request, code: str = "", state: str = "", error: str = ""):
    saved = store.oauth_state_take(provider, state) if oauth.conf(provider) else None
    if error or not code or not saved:
        return RedirectResponse("/?signin=failed", 303)
    try:
        who = oauth.finish(provider, code, f"{base_url(request)}/auth/{provider}/callback", saved[0], saved[1])
        uid = store.oauth_login(provider, who["sub"], who["email"], who["email_verified"], FREE_CREDITS, ADMIN_EMAIL)
    except ValueError:
        return RedirectResponse("/?signin=failed", 303)
    return _set_session(RedirectResponse("/", 303), uid)

@app.get("/api/me")
def me(user=Depends(current_user)):
    return {**_me(user), "history": store.history(user["id"]), "reels": store.jobs_for(user["id"])}

def _check_language(language):
    if language not in ("en", "ar", "fr", "auto"):
        raise HTTPException(400, "language must be en, ar, fr or auto")
    if language != "en" and not (transcribe.multilingual_available() or cloud_asr.available()):
        raise HTTPException(400, "Arabic, French and automatic language detection are not installed on this service.")

# ---------- pricing ----------
def _quote(duration, language, style_match, instructions, auto="", hook=False, cutout=False):
    specs, _ = directives.parse(instructions or "")
    images, vsec = pricing.planned_generation(specs)
    ai, av = planner.quote_generation(auto)
    images, vsec = images + ai, vsec + av
    return pricing.cost(duration, language, style_match, images, vsec, hook=hook, cutout=cutout)

@app.post("/api/quote")
def quote(duration: float = Body(...), language: str = Body("en"), style_match: bool = Body(False),
          instructions: str = Body(""), auto_broll: str = Body(""), hook: bool = Body(False), cutout: bool = Body(False),
          user=Depends(current_user)):
    q = _quote(min(max(duration, 0), MAX_MINUTES * 60), language, style_match, instructions[:4000], auto_broll, hook,
               bool(cutout))
    return {**q, "credits": store.balance(user["id"])}

# ---------- billing ----------
@app.get("/api/billing/config")
def billing_config(user=Depends(current_user)):
    on = bool(PADDLE["token"] and PADDLE["secret"] and PRICES)
    items = [{"price_id": k, "kind": v.get("kind", "pack"), **{x: v[x] for x in ("name", "credits", "label") if x in v}}
             for k, v in PRICES.items()] if on else []
    return {"provider": "paddle" if on else None, "token": PADDLE["token"] if on else None, "env": PADDLE["env"],
            "user_id": user["id"], "email": user["email"], "plans": [i for i in items if i["kind"] == "subscription"],
            "packs": [i for i in items if i["kind"] != "subscription"]}

@app.post("/api/billing/paddle/webhook")
async def paddle_webhook(request: Request):
    raw = await request.body()
    if not PADDLE["secret"] or not accounts.paddle_signature_ok(request.headers.get("paddle-signature"), raw,
                                                                 PADDLE["secret"], PADDLE["tolerance"]):
        raise HTTPException(401, "bad signature")
    ev = json.loads(raw)
    kind, d = ev.get("event_type") or "", ev.get("data") or {}
    known = lambda uid: uid if uid and store.q("SELECT 1 FROM users WHERE id=?", (uid,)) else None
    if kind.startswith("subscription."):                   # created / updated / canceled / paused / past_due ...
        uid = known((d.get("custom_data") or {}).get("user_id")) or store.sub_user(d.get("id"))
        if not uid:
            return JSONResponse({"detail": "subscription has no known user"}, 202)
        price = ((d.get("items") or [{}])[0].get("price") or {}).get("id")
        store.sub_set(d["id"], int(uid), price, d.get("status") or kind.split(".", 1)[1])
        return {"subscription": d["id"], "status": d.get("status")}
    if kind.startswith("adjustment."):                     # created / updated: a refund or chargeback
        return _paddle_adjustment(d)
    if kind != "transaction.completed":
        return {"ignored": kind}
    # First payment carries our user id; monthly renewals are matched through the subscription they belong to.
    uid = known((d.get("custom_data") or {}).get("user_id")) or store.sub_user(d.get("subscription_id"))
    if not uid:
        return JSONResponse({"detail": "payment has no known user: credit it by hand", "transaction": d.get("id")}, 202)
    credits, sub_price = 0, None
    for it in d.get("items") or []:
        pid = (it.get("price") or {}).get("id")
        credits += int(PRICES.get(pid, {}).get("credits", 0)) * int(it.get("quantity", 1))
        if PRICES.get(pid, {}).get("kind") == "subscription":
            sub_price = pid
    if credits <= 0:
        return JSONResponse({"detail": "no plan or pack matches this price", "transaction": d.get("id")}, 202)
    if d.get("subscription_id") and sub_price:
        store.sub_set(d["subscription_id"], int(uid), sub_price, "active")
    label = "monthly plan credits" if sub_price else "credit pack"
    tot = (d.get("details") or {}).get("totals") or {}
    try:
        total = int(tot.get("total"))
    except (TypeError, ValueError):
        total = None
    store.payment_record(d.get("id"), int(uid), credits, total, tot.get("currency_code") or d.get("currency_code"))
    new = store.add_credits(int(uid), credits, f"{label} ({d.get('id')})", f"paddle:{d.get('id')}")
    return {"credited": credits if new else 0, "duplicate": not new}

def _paddle_adjustment(d):
    """An approved refund or chargeback takes back the credits that payment gave, in proportion for a part refund
    (rounded up). The balance may go below zero; then no new edit starts until it is topped up."""
    act, status = d.get("action"), d.get("status")
    if act not in ("refund", "chargeback", "chargeback_reverse") or status != "approved":
        return {"ignored": f"{act} {status}"}
    pay = store.payment_get(d.get("transaction_id"))
    if not pay:
        return JSONResponse({"detail": "no credited payment matches this refund", "adjustment": d.get("id")}, 202)
    items = d.get("items") or []
    try:
        part = int((d.get("totals") or {}).get("total")) / pay["total"] if pay["total"] else None
    except (TypeError, ValueError):
        part = None
    if part is None and items and all(it.get("type") == "full" for it in items):
        part = 1.0
    if part is None:
        return JSONResponse({"detail": "part refund on an older payment: adjust the credits by hand", "adjustment": d.get("id")}, 202)
    n = math.ceil(pay["credits"] * min(max(part, 0.0), 1.0) - 1e-9)
    sign = 1 if act == "chargeback_reverse" else -1
    why = {"refund": "refund of payment", "chargeback": "chargeback on payment", "chargeback_reverse": "chargeback reversed for payment"}[act]
    new = store.add_credits(pay["user_id"], sign * n, f"{why} {d.get('transaction_id')}", f"paddle-adj:{d.get('id')}")
    return {"credits": sign * n if new else 0, "duplicate": not new}

# ---------- admin ----------
@app.get("/api/admin/users")
def admin_users(user=Depends(admin_user)):
    return [{"email": e, "verified": bool(v), "credits": store.balance(i), "created": c, "reels": n,
             "plan": (_plan(i) or {}).get("name")} for i, e, c, v, n in store.q(
        "SELECT u.id, u.email, u.created, u.email_verified, (SELECT COUNT(*) FROM jobs j WHERE j.user_id=u.id) "
        "FROM users u WHERE u.deleted IS NULL ORDER BY u.created DESC")]

@app.get("/api/admin/costs")
def admin_costs(user=Depends(admin_user)):
    """What generation actually cost (USD, from the provider's estimates) against credits charged."""
    rows = [json.loads(r[0]) for r in store.q("SELECT report FROM jobs WHERE status IN ('done','expired','deleted') AND report IS NOT NULL")]
    g = [r.get("generation") or {} for r in rows]
    return {"reels": len(rows), "credits_charged": sum(r.get("credits_charged", 0) for r in rows),
            "generated_pictures": sum(x.get("images", 0) for x in g), "generated_video_seconds": sum(x.get("video_seconds", 0) for x in g),
            "generation_usd": round(sum(x.get("usd", 0) for x in g), 3), "usd_complete": all(x.get("usd_known", True) for x in g)}

@app.post("/api/admin/grant")
def admin_grant(email: str = Body(...), credits: int = Body(...), note: str = Body(""), user=Depends(admin_user)):
    uid = store.user_by_email(email)
    if not uid:
        raise HTTPException(404, "No account with that email.")
    if not -100000 <= credits <= 100000 or credits == 0:
        raise HTTPException(400, "Credits must be a non-zero number up to 100000.")
    store.add_credits(uid, credits, f"manual top-up by {user['email']}: {note[:120]}", f"manual:{uuid.uuid4().hex}")
    return {"email": email, "credits": store.balance(uid)}

@app.post("/api/admin/delete-user")
def admin_delete(email: str = Body(..., embed=True), user=Depends(admin_user)):
    uid = store.user_by_email(email)
    if not uid:
        raise HTTPException(404, "No account with that email.")
    if uid == user["id"]:
        raise HTTPException(400, "Delete your own account from the Credits tab instead.")
    return {"deleted": email.strip().lower(), "reels": _erase(uid)}

@app.post("/api/admin/cleanup")
def admin_cleanup(user=Depends(admin_user)):
    return cleanup()

# ---------- my brand ----------
def _brand_out(uid):
    b = store.brand_get(uid) or {"data": {}, "logo": None}
    return {"brand": brandlib.clean(b["data"]) if b["data"] else {}, "has_logo": bool(b.get("logo") and os.path.exists(b["logo"]))}

@app.get("/api/brand")
def brand_get(user=Depends(current_user)):
    return _brand_out(user["id"])

@app.post("/api/brand")
def brand_save(body: dict = Body(...), user=Depends(current_user)):
    store.brand_set(user["id"], brandlib.clean(body))
    return _brand_out(user["id"])

@app.post("/api/brand/logo")
def brand_logo(logo: UploadFile = File(...), user=Depends(current_user)):
    d = os.path.join(DATA, "brand", str(user["id"]))
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f"upload-{uuid.uuid4().hex[:8]}")
    try:
        _save(logo, tmp)
        if os.path.getsize(tmp) > 8 << 20:
            raise HTTPException(400, "Use a logo file under 8 MB.")
        if not media.is_picture(tmp):
            raise HTTPException(400, "The logo must be a PNG, JPG or WebP picture.")
        try:
            brandlib.logo_clean(tmp, os.path.join(d, "logo.png"))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception:
            raise HTTPException(400, "That picture could not be read. Try saving it again as PNG.")
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    store.brand_set(user["id"], logo=os.path.join(d, "logo.png"))
    return _brand_out(user["id"])

@app.delete("/api/brand/logo")
def brand_logo_delete(user=Depends(current_user)):
    _rm(os.path.join(DATA, "brand", str(user["id"]), "logo.png"))
    store.brand_set(user["id"], logo=None)
    return _brand_out(user["id"])

@app.get("/api/brand/logo")
def brand_logo_file(user=Depends(current_user)):
    b = store.brand_get(user["id"])
    if not b or not b.get("logo") or not os.path.exists(b["logo"]):
        raise HTTPException(404, "no logo")
    return FileResponse(b["logo"], media_type="image/png", headers={"Cache-Control": "no-store"})

@app.get("/api/brand/preview")
def brand_preview(user=Depends(current_user)):
    """The closing card exactly as reels will get it."""
    b = store.brand_get(user["id"])
    if not b:
        raise HTTPException(404, "Save your brand first.")
    d = os.path.join(DATA, "brand", str(user["id"]))
    os.makedirs(d, exist_ok=True)
    out = brandlib.end_card_image(brandlib.clean(b["data"]), b["logo"] if b.get("logo") and os.path.exists(b["logo"]) else None,
                                  540, 960, os.path.join(d, "preview.png"))
    return FileResponse(out, media_type="image/png", headers={"Cache-Control": "no-store"})

# ---------- Filming Assistant: B-roll Bank and Framing Check ----------
def _bank_dir(uid, *parts):
    d = os.path.join(DATA, "bank", str(uid), *parts)
    os.makedirs(d, exist_ok=True)
    return d

def _loc_out(loc):
    return {"id": loc["id"], "name": loc["name"], "plan": loc["plan"], "created": loc["created"], "updated": loc["updated"]}

def _shot_out(s, plan=None, replacement_feedback=None):
    """replacement_feedback: set only when a replacement upload was just rejected but an existing
    accepted clip was kept in place (see _bank_upload) -- carries the *new* upload's own report,
    separately from `report`, which stays the kept clip's own (still-accepted) report."""
    instructions = ((plan or {}).get(s["stage"]) or {}).get(s["framing"])
    out = {"id": s["id"], "location_id": s["location_id"], "location_name": s.get("location_name"),
           "stage": s["stage"], "framing": s["framing"], "status": s["status"],
           "has_clip": bool(s["path"]), "report": s["report"], "updated": s["updated"],
           "stage_label": filming.STAGE_LABEL[s["stage"]], "framing_label": filming.FRAMING_LABEL[s["framing"]],
           "instructions": instructions}
    if replacement_feedback is not None:
        out["replacement_feedback"] = replacement_feedback
    return out

@app.get("/api/bank/locations")
def bank_locations(user=Depends(current_user)):
    out = []
    for loc in store.bank_locations_for(user["id"]):
        shots = store.bank_shots_for(user["id"], location_id=loc["id"])
        out.append({**_loc_out(loc), "shots": [_shot_out(s, loc["plan"]) for s in shots],
                   "filled": sum(1 for s in shots if s["status"] == "accepted")})
    return out

@app.post("/api/bank/locations")
def bank_location_create(name: str = Body(...), custom: bool = Body(False), user=Depends(current_user)):
    name = (name or "").strip()
    if not name:
        raise HTTPException(400, "Give this place a name.")
    plan = filming.plan_for(name, custom=custom)
    loc_id = uuid.uuid4().hex[:12]
    store.bank_location_create(user["id"], loc_id, name, plan, filming.all_shot_pairs())
    loc = store.bank_location_get(user["id"], loc_id)
    shots = store.bank_shots_for(user["id"], location_id=loc_id)
    return {**_loc_out(loc), "shots": [_shot_out(s, loc["plan"]) for s in shots]}

@app.get("/api/bank/locations/{loc_id}")
def bank_location_get(loc_id: str, user=Depends(current_user)):
    loc = store.bank_location_get(user["id"], loc_id)
    if not loc:
        raise HTTPException(404, "No such place.")
    shots = store.bank_shots_for(user["id"], location_id=loc_id)
    return {**_loc_out(loc), "shots": [_shot_out(s, loc["plan"]) for s in shots]}

@app.post("/api/bank/locations/{loc_id}/rename")
def bank_location_rename(loc_id: str, name: str = Body(..., embed=True), user=Depends(current_user)):
    if not store.bank_location_get(user["id"], loc_id):
        raise HTTPException(404, "No such place.")
    name = (name or "").strip()
    if not name:
        raise HTTPException(400, "Give this place a name.")
    store.bank_location_rename(user["id"], loc_id, name)
    return {"ok": True}

@app.delete("/api/bank/locations/{loc_id}")
def bank_location_delete(loc_id: str, user=Depends(current_user)):
    if not store.bank_location_get(user["id"], loc_id):
        raise HTTPException(404, "No such place.")
    shots = store.bank_location_delete(user["id"], loc_id)
    for s in shots:
        if s["path"]:
            _rm(s["path"])
    return {"ok": True}

@app.get("/api/bank/shots")
def bank_shots(location_id: str = "", stage: str = "", framing: str = "", status: str = "", user=Depends(current_user)):
    shots = store.bank_shots_for(user["id"], location_id=location_id or None, stage=stage or None,
                                 framing=framing or None, status=status or None)
    plans = {}
    out = []
    for s in shots:
        if s["location_id"] not in plans:
            loc = store.bank_location_get(user["id"], s["location_id"])
            plans[s["location_id"]] = loc["plan"] if loc else None
        out.append(_shot_out(s, plans[s["location_id"]]))
    return out

def _own_shot(uid, sid):
    s = store.bank_shot_get(uid, sid)
    if not s:
        raise HTTPException(404, "No such shot.")
    return s

def _bank_check(uid, sid, clip):
    """Saves an uploaded clip to a fresh temp file under this shot's location and runs the Framing Check
    on it, without touching the shot's stored state at all. Shared by the immediate single-clip upload
    and the multi-clip batch stage step, so both go through the exact same container/decoding checks.
    Returns (shot, tmp_path, report, orig_filename). Raises HTTPException on a bad/unreadable file; the
    temp file is always cleaned up before raising."""
    s = store.bank_shot_get(uid, sid)
    if not s:
        raise HTTPException(404, "No such shot.")
    d = _bank_dir(uid, s["location_id"])
    tmp = os.path.join(d, f"upload-{uuid.uuid4().hex[:8]}")
    try:
        _save(clip, tmp)
        if not media.is_video_container(tmp):
            raise HTTPException(400, "That doesn't look like a video file. Upload an mp4 or mov.")
        report = filming.check_clip(tmp, "broll")
    except HTTPException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise HTTPException(400, "Could not read that clip. Try a different export of the file.")
    return s, tmp, report, (clip.filename or "")

def _bank_apply(uid, sid, tmp, report, orig_filename, allow_replace_accepted=True):
    """Applies an already-checked clip (`report`, from _bank_check) to a shot, exactly once, and always
    removes `tmp` from disk before returning -- it is never left behind, win or lose. This is the single
    place that owns the preserve-on-failure and confirm-before-replace rules, so the immediate single-clip
    upload and the multi-clip batch commit step can never drift apart:
    - report accepted, and either allow_replace_accepted is True or the shot isn't currently a good accepted
      clip: the new clip becomes the shot's clip (the previous file, if different, is removed).
    - report accepted, but the shot IS currently a good accepted clip and allow_replace_accepted is False
      (the batch commit step uses this when the caller never confirmed the overwrite): the attempt is
      dropped entirely -- clip discarded, shot untouched, nothing recorded. applied=False.
    - report not accepted, and the shot IS currently a good accepted clip: that clip, its status and its
      own report are kept exactly as they were; the new (failed) report is returned separately as
      replacement_feedback rather than overwriting the shot's state.
    - report not accepted, and the shot was not already a good accepted clip: the shot's status/report are
      updated to reflect this attempt (rejected/needs review), same as always.
    Returns (applied: bool, shot_or_None, replacement_feedback_or_None)."""
    s = store.bank_shot_get(uid, sid)
    if not s:
        if os.path.exists(tmp):
            os.remove(tmp)
        return False, None, None
    already_good = s["status"] == "accepted" and s["path"] and os.path.exists(s["path"])
    if report["result"] == "accepted":
        if already_good and not allow_replace_accepted:
            os.remove(tmp)
            return False, s, None
        d = _bank_dir(uid, s["location_id"])
        final = os.path.join(d, f"{s['stage']}-{s['framing']}{os.path.splitext(orig_filename or '')[1] or '.mp4'}")
        if s["path"] and os.path.exists(s["path"]) and s["path"] != final:
            _rm(s["path"])
        os.replace(tmp, final)
        store.bank_shot_set(uid, sid, "accepted", path=final, report=report)
        return True, store.bank_shot_get(uid, sid), None
    # The replacement didn't pass. If this shot already had a good, accepted clip, keep it exactly as
    # it was -- status, file, and its own report -- rather than overwriting a working slot with a
    # failed attempt. The failed attempt's own feedback is still reported back, just as a separate
    # field, not as the shot's new state (so the Editor/Split Screen pickers keep seeing this shot as
    # accepted and keep using the clip that's still actually on disk).
    os.remove(tmp)
    if already_good:
        return True, s, report
    store.bank_shot_set(uid, sid, "rejected" if report["result"] == "needs_retake" else "review", report=report)
    return True, store.bank_shot_get(uid, sid), None

def _bank_upload(uid, sid, clip):
    """Shared by the signed-in Bank upload route and the phone-pairing route: same checks, same storage,
    just the account id arrives differently (session cookie vs. a verified pairing token). A single
    upload is always allowed to replace an already-accepted clip immediately -- there's only one clip in
    flight, so there's nothing to review before committing it (see _bank_batch_commit for the multi-clip
    flow, which does require that confirmation)."""
    s, tmp, report, filename = _bank_check(uid, sid, clip)
    applied, shot, replacement_feedback = _bank_apply(uid, sid, tmp, report, filename, allow_replace_accepted=True)
    return _shot_out(shot, replacement_feedback=replacement_feedback)

@app.post("/api/bank/shots/{sid}/upload")
def bank_shot_upload(sid: str, clip: UploadFile = File(...), user=Depends(current_user)):
    return _bank_upload(user["id"], sid, clip)

# ---- Multi-clip B-roll upload: stage several clips against several shot slots, review and explicitly
# confirm which would replace an already-accepted clip, then commit the whole batch at once. Staged
# items live only in memory (never persisted) and are cheap to stage, so an abandoned batch is left for
# the TTL sweep below rather than needing its own cleanup route for correctness. ----
BATCH_TTL = 3600
_BATCHES = {}            # (uid, batch_id) -> {"created": float, "items": {item_id: {...}}}
_BATCH_LOCK = threading.Lock()

def _batch_gc():
    cutoff = time.time() - BATCH_TTL
    with _BATCH_LOCK:
        stale = [k for k, b in _BATCHES.items() if b["created"] < cutoff]
        batches = [_BATCHES.pop(k) for k in stale]
    for b in batches:
        for it in b["items"].values():
            if it.get("tmp") and os.path.exists(it["tmp"]):
                os.remove(it["tmp"])

def _batch_item_out(uid, item_id, it):
    cur = store.bank_shot_get(uid, it["sid"])
    loc = store.bank_location_get(uid, cur["location_id"]) if cur else None
    report = it["report"]
    already_good = bool(cur) and cur["status"] == "accepted" and cur["path"] and os.path.exists(cur["path"])
    needs_confirmation = report["result"] == "accepted" and already_good
    return {"item_id": item_id, "sid": it["sid"], "filename": it["filename"], "result": report["result"],
            "report": report, "needs_confirmation": needs_confirmation,
            "destination": {"location_name": loc["name"] if loc else None, "stage": cur["stage"] if cur else None,
                             "framing": cur["framing"] if cur else None,
                             "stage_label": filming.STAGE_LABEL.get(cur["stage"]) if cur else None,
                             "framing_label": filming.FRAMING_LABEL.get(cur["framing"]) if cur else None,
                             "currently_accepted": already_good} if cur else None}

@app.post("/api/bank/batch/{batch_id}/stage")
def bank_batch_stage(batch_id: str, sid: str = Form(...), clip: UploadFile = File(...), user=Depends(current_user)):
    """Checks one clip against one destination shot and holds the result in memory for review; does not
    touch the shot yet. Call this once per selected clip (the frontend loops over its file picker's
    selection), so progress and each clip's own result can be shown as soon as that one clip finishes,
    without waiting for the rest of the batch."""
    _batch_gc()
    uid = user["id"]
    s, tmp, report, filename = _bank_check(uid, sid, clip)
    item_id = uuid.uuid4().hex[:12]
    key = (uid, batch_id)
    with _BATCH_LOCK:
        b = _BATCHES.setdefault(key, {"created": time.time(), "items": {}})
        b["items"][item_id] = {"sid": sid, "tmp": tmp, "report": report, "filename": filename}
    return _batch_item_out(uid, item_id, {"sid": sid, "report": report, "filename": filename})

@app.get("/api/bank/batch/{batch_id}")
def bank_batch_get(batch_id: str, user=Depends(current_user)):
    """The batch's staged items so far, e.g. after a page reload mid-review."""
    _batch_gc()
    uid = user["id"]
    with _BATCH_LOCK:
        b = _BATCHES.get((uid, batch_id))
        items = dict(b["items"]) if b else {}
    return [_batch_item_out(uid, iid, it) for iid, it in items.items()]

@app.delete("/api/bank/batch/{batch_id}")
def bank_batch_abandon(batch_id: str, user=Depends(current_user)):
    """Discards every staged clip in this batch without applying any of them -- every destination shot is
    left exactly as it was."""
    uid = user["id"]
    with _BATCH_LOCK:
        b = _BATCHES.pop((uid, batch_id), None)
    if b:
        for it in b["items"].values():
            if it.get("tmp") and os.path.exists(it["tmp"]):
                os.remove(it["tmp"])
    return {"ok": True}

@app.post("/api/bank/batch/{batch_id}/commit")
def bank_batch_commit(batch_id: str, confirm: list = Body(default=[], embed=True), user=Depends(current_user)):
    """Applies every staged clip in the batch:
    - a clip that passed the Framing Check and would replace an already-accepted shot is only applied if
      its item_id is in `confirm` -- otherwise it is dropped and that shot is left exactly as it was;
    - every other staged clip (a pass into an empty/rejected/review slot, or a failed check of any kind)
      is applied the same way a single upload always is, including the preserve-the-good-clip behaviour
      when a failed replacement targets an already-accepted shot.
    One clip failing, being dropped, or its destination shot having vanished never affects any other
    clip in the same batch -- each is applied independently, so successful uploads are never discarded
    because of a sibling's problem. The batch is removed once this call returns."""
    uid = user["id"]
    confirm = set(confirm or [])
    with _BATCH_LOCK:
        b = _BATCHES.pop((uid, batch_id), None)
    if not b:
        return []
    out = []
    for item_id, it in b["items"].items():
        allow = (item_id in confirm) or it["report"]["result"] != "accepted"
        applied, shot, replacement_feedback = _bank_apply(uid, it["sid"], it["tmp"], it["report"], it["filename"],
                                                          allow_replace_accepted=allow)
        out.append({"item_id": item_id, "sid": it["sid"], "filename": it["filename"], "applied": applied,
                    "shot": _shot_out(shot, replacement_feedback=replacement_feedback) if shot else None})
    return out

@app.post("/api/bank/shots/{sid}/retry")
def bank_shot_retry(sid: str, user=Depends(current_user)):
    """Re-runs the check on the clip already saved for this shot, without a new upload."""
    s = _own_shot(user["id"], sid)
    if not s["path"] or not os.path.exists(s["path"]):
        raise HTTPException(400, "Nothing is saved for this shot yet. Upload a clip first.")
    report = filming.check_clip(s["path"], "broll")
    status = "accepted" if report["result"] == "accepted" else ("rejected" if report["result"] == "needs_retake" else "review")
    store.bank_shot_set(user["id"], sid, status, report=report)
    return _shot_out(store.bank_shot_get(user["id"], sid))

@app.delete("/api/bank/shots/{sid}")
def bank_shot_remove(sid: str, user=Depends(current_user)):
    s = _own_shot(user["id"], sid)
    if s["path"]:
        _rm(s["path"])
    store.bank_shot_clear(user["id"], sid)
    return {"ok": True}

@app.get("/api/bank/shots/{sid}/file")
def bank_shot_file(sid: str, user=Depends(current_user)):
    s = _own_shot(user["id"], sid)
    if not s["path"] or not os.path.exists(s["path"]):
        raise HTTPException(404, "No clip saved for this shot.")
    return FileResponse(s["path"], headers={"Cache-Control": "no-store"})

# ---------- Carousel Bank: named photo collections, and the carousels built from them ----------
def _carousel_dir(uid, *parts):
    d = os.path.join(DATA, "carousel", str(uid), *parts)
    os.makedirs(d, exist_ok=True)
    return d

def _own_collection(uid, cid):
    c = store.carousel_collection_get(uid, cid)
    if not c:
        raise HTTPException(404, "No such collection.")
    return c

def _coll_out(c):
    return {"id": c["id"], "name": c["name"], "photo_count": c.get("photo_count", 0), "created": c["created"], "updated": c["updated"]}

def _photo_out(p):
    return {"id": p["id"], "ord": p["ord"], "created": p["created"], "url": f"/api/carousel/photos/{p['id']}/file"}

@app.get("/api/carousel/collections")
def carousel_collections(user=Depends(current_user)):
    return [_coll_out(c) for c in store.carousel_collections_for(user["id"])]

@app.post("/api/carousel/collections")
def carousel_collection_create(name: str = Body(..., embed=True), user=Depends(current_user)):
    name = re.sub(r"\s+", " ", name or "").strip()[:60]
    if not name:
        raise HTTPException(400, "Give the collection a name.")
    cid = uuid.uuid4().hex[:16]
    c = store.carousel_collection_create(user["id"], cid, name)
    return {**_coll_out(c), "photos": []}

@app.get("/api/carousel/collections/{cid}")
def carousel_collection_get(cid: str, user=Depends(current_user)):
    c = _own_collection(user["id"], cid)
    photos = store.carousel_photos_for(user["id"], cid)
    return {**_coll_out({**c, "photo_count": len(photos)}), "photos": [_photo_out(p) for p in photos]}

@app.post("/api/carousel/collections/{cid}/rename")
def carousel_collection_rename(cid: str, name: str = Body(..., embed=True), user=Depends(current_user)):
    _own_collection(user["id"], cid)
    name = re.sub(r"\s+", " ", name or "").strip()[:60]
    if not name:
        raise HTTPException(400, "Give the collection a name.")
    store.carousel_collection_rename(user["id"], cid, name)
    return _coll_out(_own_collection(user["id"], cid))

@app.delete("/api/carousel/collections/{cid}")
def carousel_collection_delete(cid: str, user=Depends(current_user)):
    _own_collection(user["id"], cid)
    for p in store.carousel_collection_delete(user["id"], cid):
        if p:
            _rm(p)
    return {"ok": True}

@app.post("/api/carousel/collections/{cid}/photos")
def carousel_photo_upload(cid: str, photo: UploadFile = File(...), user=Depends(current_user)):
    _own_collection(user["id"], cid)
    d = _carousel_dir(user["id"], cid)
    ext = os.path.splitext(photo.filename or "")[1].lower() or ".jpg"
    tmp = os.path.join(d, f"upload-{uuid.uuid4().hex[:10]}{ext}")
    try:
        _save(photo, tmp)
        if not media.is_picture(tmp):
            raise HTTPException(400, "That doesn't look like a picture. Upload a PNG, JPG or WebP file.")
    except HTTPException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise HTTPException(400, "Could not read that picture. Try a different export of the file.")
    pid = uuid.uuid4().hex[:16]
    final = os.path.join(d, f"{pid}{ext}")
    os.replace(tmp, final)
    store.carousel_photo_add(user["id"], cid, pid, final)
    return _photo_out(store.carousel_photo_get(user["id"], pid))

@app.delete("/api/carousel/photos/{pid}")
def carousel_photo_remove(pid: str, user=Depends(current_user)):
    path = store.carousel_photo_remove(user["id"], pid)
    if path is None:
        raise HTTPException(404, "No such photo.")
    if path:
        _rm(path)
    return {"ok": True}

@app.get("/api/carousel/photos/{pid}/file")
def carousel_photo_file(pid: str, user=Depends(current_user)):
    p = store.carousel_photo_get(user["id"], pid)
    if not p or not p["path"] or not os.path.exists(p["path"]):
        raise HTTPException(404, "No such photo.")
    return FileResponse(p["path"], headers={"Cache-Control": "no-store"})

@app.post("/api/carousel/collections/{cid}/reorder")
def carousel_photo_reorder(cid: str, order: list = Body(..., embed=True), user=Depends(current_user)):
    _own_collection(user["id"], cid)
    ids = [x for x in order if isinstance(x, str)][:200] if isinstance(order, list) else []
    store.carousel_photo_reorder(user["id"], cid, ids)
    return {"photos": [_photo_out(p) for p in store.carousel_photos_for(user["id"], cid)]}

# ---------- Carousel creation: Single Photo / Split Photo slides, built in the Editor ----------
def _carousel_out(c):
    return {"id": c["id"], "name": c["name"], "slides": c["slides"], "created": c["created"], "updated": c["updated"]}

@app.get("/api/carousels")
def carousels_list(user=Depends(current_user)):
    return store.carousels_for(user["id"])

@app.post("/api/carousels")
def carousels_create(name: str = Body("Untitled carousel", embed=True), user=Depends(current_user)):
    name = re.sub(r"\s+", " ", name or "").strip()[:60] or "Untitled carousel"
    cid = uuid.uuid4().hex[:16]
    return _carousel_out(store.carousel_create(user["id"], cid, name))

def _own_carousel(uid, cid):
    c = store.carousel_get(uid, cid)
    if not c:
        raise HTTPException(404, "No such carousel.")
    return c

@app.get("/api/carousels/{cid}")
def carousels_get(cid: str, user=Depends(current_user)):
    return _carousel_out(_own_carousel(user["id"], cid))

@app.put("/api/carousels/{cid}")
def carousels_save(cid: str, body: dict = Body(default={}), user=Depends(current_user)):
    """Either or both of name/slides may be sent; whichever is left out is kept as it was
    (so renaming doesn't wipe the slides, and saving slides doesn't touch the name)."""
    _own_carousel(user["id"], cid)
    slides = None
    if isinstance(body.get("slides"), list):
        owned = {pid for (pid,) in store.q("SELECT id FROM carousel_photos WHERE user_id=?", (user["id"],))}
        try:
            slides = [s for s in (carousellib.clean_slide(r, owned) for r in body["slides"][:40]) if s]
        except ValueError as e:
            raise HTTPException(400, str(e))
    name = body.get("name")
    name = re.sub(r"\s+", " ", name).strip()[:60] if isinstance(name, str) and name.strip() else None
    return _carousel_out(store.carousel_save(user["id"], cid, name=name, slides=slides))

@app.put("/api/carousels/{cid}/slides/{index}")
def carousels_slide_edit(cid: str, index: int, slide: dict = Body(..., embed=True), user=Depends(current_user)):
    """Editing an existing slide's text and photo selection (and crop/typography) in place, by
    position, rather than requiring the caller to resend the entire slides list just to change one --
    the whole-list PUT above still works too, for reordering or bulk changes."""
    c = _own_carousel(user["id"], cid)
    slides = list(c["slides"])
    if not (0 <= index < len(slides)):
        raise HTTPException(404, "No slide at that position.")
    owned = {pid for (pid,) in store.q("SELECT id FROM carousel_photos WHERE user_id=?", (user["id"],))}
    try:
        cleaned = carousellib.clean_slide(slide, owned)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not cleaned:
        raise HTTPException(400, "That slide has nothing in it: pick a photo or add some text.")
    slides[index] = cleaned
    return _carousel_out(store.carousel_save(user["id"], cid, slides=slides))

@app.post("/api/carousels/{cid}/slides/{index}/duplicate")
def carousels_slide_duplicate(cid: str, index: int, user=Depends(current_user)):
    """Duplicating a slide: inserts an exact copy right after the original, so the two can then be
    edited independently (a quick way to make a near-identical variant of a slide that's almost right)."""
    c = _own_carousel(user["id"], cid)
    slides = list(c["slides"])
    if not (0 <= index < len(slides)):
        raise HTTPException(404, "No slide at that position.")
    if len(slides) >= 40:
        raise HTTPException(400, "A carousel can hold at most 40 slides.")
    slides.insert(index + 1, json.loads(json.dumps(slides[index])))     # a real copy, not a shared reference
    return _carousel_out(store.carousel_save(user["id"], cid, slides=slides))

@app.delete("/api/carousels/{cid}")
def carousels_delete(cid: str, user=Depends(current_user)):
    _own_carousel(user["id"], cid)
    out = os.path.join(_carousel_dir(user["id"], "_export"), f"{cid}.zip")
    if os.path.exists(out):
        _rm(out)
    store.carousel_delete(user["id"], cid)
    return {"ok": True}

@app.post("/api/carousels/{cid}/preview")
def carousels_preview(cid: str, body: dict = Body(default={}), user=Depends(current_user)):
    """Renders one slide, as drawn right now (not necessarily saved yet), to a JPEG. Used for a live preview
    while arranging slides in the editor, before anyone spends an export on it."""
    _own_carousel(user["id"], cid)
    owned = {pid for (pid,) in store.q("SELECT id FROM carousel_photos WHERE user_id=?", (user["id"],))}
    try:
        slide = carousellib.clean_slide(body.get("slide"), owned)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not slide:
        raise HTTPException(400, "Nothing to preview yet: add a photo or some text.")
    kit = (store.brand_get(user["id"]) or {}).get("data") or {}
    accent, fg = kit.get("primary") or "#111111", brandlib.text_on(kit.get("primary") or "#111111")

    def lookup(pid):
        p = store.carousel_photo_get(user["id"], pid)
        return p["path"] if p and p["path"] and os.path.exists(p["path"]) else None
    img = carousellib.render_slide(slide, [lookup(p) for p in slide["photos"]], accent, fg)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

@app.get("/api/carousels/{cid}/export")
def carousels_export(cid: str, user=Depends(current_user)):
    c = _own_carousel(user["id"], cid)
    if not c["slides"]:
        raise HTTPException(400, "Add at least one slide before exporting.")
    kit = (store.brand_get(user["id"]) or {}).get("data") or {}
    accent, fg = kit.get("primary") or "#111111", brandlib.text_on(kit.get("primary") or "#111111")
    out = os.path.join(_carousel_dir(user["id"], "_export"), f"{cid}.zip")

    def lookup(pid):
        p = store.carousel_photo_get(user["id"], pid)
        return p["path"] if p and p["path"] and os.path.exists(p["path"]) else None
    carousellib.export_zip(c["slides"], lookup, accent, fg, out)
    return FileResponse(out, filename=re.sub(r'[^\w\- ]+', '', c["name"])[:60].strip() + ".zip" if c["name"] else "carousel.zip",
                        media_type="application/zip")

# ---------- Split Screen: two clips, text, music, rendered to one MP4 ----------
# Its own two-clip format -- separate from the per-visual "split" layout already used inside a hand-edited
# reel (one visual over the top half of the base recording). Nothing here touches that code path.
SPLIT_MAX_SECONDS = 30

def _split_dir(uid):
    d = os.path.join(DATA, "splitscreen", str(uid))
    os.makedirs(d, exist_ok=True)
    return d

def _own_splitscreen(uid, sid):
    s = store.splitscreen_get(uid, sid)
    if not s:
        raise HTTPException(404, "No such Split Screen project.")
    return s

def _split_music_snapshot(uid, sid, music):
    """Same private-copy trick as _job_music_snapshot above (reel jobs), applied here: a project's
    music file is otherwise one single shared path under _split_dir(uid) that every save/upload/removal
    mutates in place, with no per-render version of its own the way a reel job gets. That's exactly what
    let an upload or removal which passed its own "not currently rendering" status check still replace
    or delete the file a *just-queued* render (status flipped to 'queued' by the same atomic
    splitscreen_try_queue() that already makes the status transition itself race-safe) goes on to read
    for the next several seconds of real ffmpeg encoding -- the status check alone never made the file
    on disk immutable, only the project's *state*. So the instant a render wins that race and is about
    to actually start working, it is handed a hard-linked (falling back to a real copy) private copy of
    whatever track its state names right then, under a render-attempt-specific name -- untouched by
    anything a later upload or removal does to the shared file afterward. The copy is deleted once this
    render attempt finishes, successfully or not (see _split_render_work/_split_render_pairs_work's
    `finally` below); nothing else ever reads it."""
    music = dict(music or {})
    p = music.get("path")
    if p and os.path.exists(p):
        dst = os.path.join(_split_dir(uid), f"{sid}-render-{uuid.uuid4().hex[:8]}" + (os.path.splitext(p)[1] or ".mp3"))
        try:
            os.link(p, dst)
        except OSError:
            shutil.copy(p, dst)
        music["path"] = dst
    return music

def _split_out(s):
    """Never hand the server's own filesystem path for the music track back to the client -- same
    principle as the reel Editor's music_track flag. Everything else in state is fine to echo back."""
    s = dict(s)
    music = dict(s["state"].get("music") or {})
    music["has_track"] = bool(music.get("path") and os.path.exists(music["path"]))
    music.pop("path", None)
    state = dict(s["state"])
    state["music"] = music
    s["state"] = state
    return s

def _split_clip_path(uid, ref):
    """A clip reference is either an accepted B-roll Bank shot or a finished Studio video (which includes
    anything uploaded through /api/studio/upload) -- the same two sources the Editor's visual picker offers."""
    if not isinstance(ref, dict):
        return None
    if isinstance(ref.get("asset"), int) and not isinstance(ref.get("asset"), bool):
        a = store.asset_get(ref["asset"])
        if a and a["user_id"] == uid and a["status"] == "done" and a["kind"] == "video" and a["path"] and os.path.exists(a["path"]):
            return a["path"]
    elif isinstance(ref.get("bank_shot"), str) and ref["bank_shot"]:
        s = store.bank_shot_get(uid, ref["bank_shot"])
        if s and s["status"] == "accepted" and s["path"] and os.path.exists(s["path"]):
            return s["path"]
    return None

def _clean_split_ref(raw):
    if isinstance(raw, dict) and ((isinstance(raw.get("asset"), int) and not isinstance(raw.get("asset"), bool))
                                  or (isinstance(raw.get("bank_shot"), str) and raw["bank_shot"])):
        return {"asset": raw["asset"]} if "asset" in raw else {"bank_shot": raw["bank_shot"]}
    return None

def _clean_crop(raw):
    """A per-clip crop is optional; absent/invalid just means "no crop set" (the plain centre crop
    render always used). What's kept is clamped the same way splitscreenlib.clamp_crop clamps it at
    render time, so what a client sees saved is exactly what will be used -- no silent difference
    between what GET returns and what render actually does with it."""
    if raw is None:
        return None
    return splitscreenlib.clamp_crop(raw if isinstance(raw, dict) else {})

def _clean_pair(raw, uid):
    """One pair in a multi-pair Split Screen sequence: its own top/bottom clip refs, swap, duration and
    independent crops -- the same per-field validation splitscreen_save already applies to the original
    single-pair fields, just repeated per pair. Raises HTTPException(400) with a pair-specific message
    on anything invalid, exactly like the single-pair save route does."""
    raw = raw if isinstance(raw, dict) else {}
    pair = {"top": None, "bottom": None, "swap": False, "duration": None, "crop_top": None, "crop_bottom": None}
    for side in ("top", "bottom"):
        if raw.get(side):
            ref = _clean_split_ref(raw.get(side))
            if not ref:
                raise HTTPException(400, f"That pair's {side} clip reference isn't valid.")
            if not _split_clip_path(uid, ref):
                raise HTTPException(400, f"That pair's {side} clip isn't available (check it's an accepted Bank clip or a finished Studio video).")
            pair[side] = ref
    pair["swap"] = bool(raw.get("swap"))
    d = raw.get("duration")
    pair["duration"] = float(d) if isinstance(d, (int, float)) and not isinstance(d, bool) and d > 0 else None
    pair["crop_top"] = _clean_crop(raw.get("crop_top"))
    pair["crop_bottom"] = _clean_crop(raw.get("crop_bottom"))
    return pair

def _clean_music_fields(raw, keep_path=None):
    """Checked through the exact same per-field validators the Editor's style patching uses
    (director.STYLE["music.*"]), so a track behaves identically wherever it's set. keep_path: carried
    over from the project's current state -- never settable from this body, only by the upload endpoint."""
    raw = raw if isinstance(raw, dict) else {}
    out = {"path": keep_path, "bed": False}
    for key in ("bed", "energy", "level_db", "duck", "under_db", "start", "fade_in", "fade_out"):
        if key in raw:
            ok = director.STYLE["music." + key](raw[key])
            if ok is not None:
                out[key] = ok
    return out

@app.get("/api/splitscreen")
def splitscreen_list(user=Depends(current_user)):
    return store.splitscreens_for(user["id"])

@app.post("/api/splitscreen")
def splitscreen_create(name: str = Body("Untitled split screen", embed=True), user=Depends(current_user)):
    name = re.sub(r"\s+", " ", name or "").strip()[:60] or "Untitled split screen"
    sid = uuid.uuid4().hex[:16]
    return _split_out(store.splitscreen_create(user["id"], sid, name))

@app.get("/api/splitscreen/{sid}")
def splitscreen_detail(sid: str, user=Depends(current_user)):
    return _split_out(_own_splitscreen(user["id"], sid))

@app.put("/api/splitscreen/{sid}")
def splitscreen_save(sid: str, body: dict = Body(default={}), user=Depends(current_user)):
    cur = _own_splitscreen(user["id"], sid)
    if cur["status"] in ("queued", "rendering"):
        raise HTTPException(409, "This project is rendering. Wait for it to finish before changing it.")
    state = dict(cur["state"])
    for side in ("top", "bottom"):
        if side in body:
            ref = _clean_split_ref(body.get(side))
            if body.get(side) and not ref:
                raise HTTPException(400, f"That {side} clip reference isn't valid.")
            if ref and not _split_clip_path(user["id"], ref):
                raise HTTPException(400, f"That {side} clip isn't available (check it's an accepted Bank clip or a finished Studio video).")
            state[side] = ref
    if "swap" in body:
        state["swap"] = bool(body["swap"])
    if "text" in body:
        state["text"] = director._text(140)(body.get("text")) or ""
    if "duration" in body:
        d = body["duration"]
        state["duration"] = float(d) if isinstance(d, (int, float)) and not isinstance(d, bool) and d > 0 else None
    if "music" in body:
        state["music"] = _clean_music_fields(body["music"], keep_path=(state.get("music") or {}).get("path"))
    if "pairs" in body:
        raw_pairs = body["pairs"] if isinstance(body["pairs"], list) else []
        if len(raw_pairs) > splitscreenlib.SPLIT_MAX_PAIRS:
            raise HTTPException(400, f"A Split Screen sequence can hold at most {splitscreenlib.SPLIT_MAX_PAIRS} pairs.")
        state["pairs"] = [_clean_pair(p, user["id"]) for p in raw_pairs]
    name = body.get("name")
    name = re.sub(r"\s+", " ", name).strip()[:60] if isinstance(name, str) and name.strip() else None
    return _split_out(store.splitscreen_save(user["id"], sid, name=name, state=state))

@app.post("/api/splitscreen/{sid}/pairs")
def splitscreen_pair_add(sid: str, user=Depends(current_user)):
    """Add Pair: appends one empty pair (no clips chosen yet, same as a brand-new single-pair project)
    to the end of the sequence. Preserves every pair already there."""
    cur = _own_splitscreen(user["id"], sid)
    if cur["status"] in ("queued", "rendering"):
        raise HTTPException(409, "This project is rendering. Wait for it to finish before changing it.")
    pairs = list(cur["state"].get("pairs") or [])
    if len(pairs) >= splitscreenlib.SPLIT_MAX_PAIRS:
        raise HTTPException(400, f"A Split Screen sequence can hold at most {splitscreenlib.SPLIT_MAX_PAIRS} pairs.")
    pairs.append(_clean_pair({}, user["id"]))
    state = dict(cur["state"]); state["pairs"] = pairs
    return _split_out(store.splitscreen_save(user["id"], sid, state=state))

@app.delete("/api/splitscreen/{sid}/pairs/{index}")
def splitscreen_pair_remove(sid: str, index: int, user=Depends(current_user)):
    """Remove Pair: drops the pair at this position (0-based, in the sequence's current order).
    Removing the only remaining pair is fine -- it just leaves an empty sequence, same as a fresh
    project, not an error."""
    cur = _own_splitscreen(user["id"], sid)
    if cur["status"] in ("queued", "rendering"):
        raise HTTPException(409, "This project is rendering. Wait for it to finish before changing it.")
    pairs = list(cur["state"].get("pairs") or [])
    if not (0 <= index < len(pairs)):
        raise HTTPException(404, "No pair at that position.")
    pairs.pop(index)
    state = dict(cur["state"]); state["pairs"] = pairs
    return _split_out(store.splitscreen_save(user["id"], sid, state=state))

@app.post("/api/splitscreen/{sid}/pairs/reorder")
def splitscreen_pair_reorder(sid: str, order: list = Body(..., embed=True), user=Depends(current_user)):
    """Pair reordering: `order` is the current pairs list's indices in their new order, e.g. [2,0,1] to
    move the last pair to the front. Must be a permutation of exactly the current indices -- anything
    else (wrong length, a repeated or out-of-range index) is refused rather than silently dropping or
    duplicating a pair."""
    cur = _own_splitscreen(user["id"], sid)
    if cur["status"] in ("queued", "rendering"):
        raise HTTPException(409, "This project is rendering. Wait for it to finish before changing it.")
    pairs = list(cur["state"].get("pairs") or [])
    valid = isinstance(order, list) and len(order) == len(pairs) and sorted(order) == list(range(len(pairs)))
    if not valid:
        raise HTTPException(400, "That isn't a valid reordering of the current pairs.")
    new_pairs = [pairs[i] for i in order]
    state = dict(cur["state"]); state["pairs"] = new_pairs
    return _split_out(store.splitscreen_save(user["id"], sid, state=state))

@app.delete("/api/splitscreen/{sid}")
def splitscreen_delete(sid: str, user=Depends(current_user)):
    s = _own_splitscreen(user["id"], sid)
    if s["status"] in ("queued", "rendering"):
        raise HTTPException(409, "This project is still rendering. Wait for it to finish before deleting it.")
    out = os.path.join(_split_dir(user["id"]), f"{sid}.mp4")
    if os.path.exists(out):
        _rm(out)
    old_music = (s["state"].get("music") or {}).get("path")
    if old_music and os.path.exists(old_music):
        _rm(old_music)
    store.splitscreen_delete(user["id"], sid)
    return {"ok": True}

@app.post("/api/splitscreen/{sid}/music")
def splitscreen_music_upload(sid: str, track: UploadFile = File(...), start: float = Form(0.0), level_db: float = Form(-24.0),
                             fade_in: float = Form(0.0), fade_out: float = Form(0.8), duck: str = Form("1"),
                             bed: str = Form("0"), energy: str = Form("calm"), user=Depends(current_user)):
    s = _own_splitscreen(user["id"], sid)
    if s["status"] in ("queued", "rendering"):
        raise HTTPException(409, "This project is rendering. Wait for it to finish before changing the music.")
    d = _split_dir(user["id"])
    tmp = os.path.join(d, f"upload-{uuid.uuid4().hex[:8]}")
    try:
        _save(track, tmp)
        try:
            test = media.load_audio(tmp, sr=8000)
        except Exception:
            raise HTTPException(400, "That doesn't look like an audio file we can read. Upload an MP3, WAV, M4A, "
                                     "or a video file with a sound track.")
        if len(test) < 8000 * 0.3:
            raise HTTPException(400, "That file has no usable sound in it.")
    except HTTPException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    # This upload never deletes whatever music file the project's state happens to be using right now:
    # a render that just won splitscreen_try_queue()'s atomic status race (see splitscreen_render) may
    # already be about to read it for the next several seconds of encoding, and this request has no way
    # to see that from here. The only file this request owns outright is the fresh one it creates below;
    # see _split_music_snapshot for what actually makes an in-flight render's track immutable. A track
    # that's genuinely orphaned is reclaimed later by the regular age-based clean-up sweep (same as
    # every other asset type here, including the "splitscreen" sub-directory itself), never guessed safe
    # to delete synchronously by a request that can't see every other in-flight render.
    #
    # The filename itself also used to be deterministic ({sid}-track.ext, the same path every upload to
    # this project ever wrote to), which meant a second upload's os.replace() onto that exact path could
    # still land in between a render capturing "the music path is {sid}-track.ext" and the snapshot
    # helper actually hard-linking the file found there -- the path alone never said which upload's
    # bytes were behind it at any given instant. Each upload now gets its own unique filename, so once a
    # given upload's file is written here, nothing -- no later upload, no removal -- ever writes to that
    # exact path again; a render's snapshot of "whatever path the state named" is therefore safe to take
    # at any time afterward, since that specific file's content cannot change out from under it.
    final = os.path.join(d, f"{sid}-track-{uuid.uuid4().hex[:8]}{os.path.splitext(track.filename or '')[1] or '.mp3'}")
    os.replace(tmp, final)
    state = dict(s["state"])
    state["music"] = {"path": final, "bed": False, "start": max(0.0, start), "level_db": min(max(level_db, -40.0), 6.0),
                      "fade_in": min(max(fade_in, 0.0), 8.0), "fade_out": min(max(fade_out, 0.0), 8.0),
                      "duck": str(duck) not in ("0", "false", "off"),
                      "energy": energy if energy in ("calm", "lively", "max") else "calm"}
    return _split_out(store.splitscreen_save(user["id"], sid, state=state))

@app.get("/api/splitscreen/{sid}/music")
def splitscreen_music_file(sid: str, user=Depends(current_user)):
    s = _own_splitscreen(user["id"], sid)
    p = (s["state"].get("music") or {}).get("path")
    if not p or not os.path.exists(p):
        raise HTTPException(404, "No track is set on this project.")
    return FileResponse(p, headers={"Cache-Control": "no-store"})

@app.delete("/api/splitscreen/{sid}/music")
def splitscreen_music_remove(sid: str, user=Depends(current_user)):
    s = _own_splitscreen(user["id"], sid)
    if s["status"] in ("queued", "rendering"):
        raise HTTPException(409, "This project is rendering. Wait for it to finish before changing the music.")
    # No file is deleted here, for the same reason as the upload route above: the track this project's
    # state currently names may be exactly the file a render that just won the queueing race (see
    # splitscreen_render / _split_music_snapshot) is about to read for several seconds of encoding, and
    # this request can't see that from here. Letting the age-based clean-up sweep reclaim it later is
    # what makes an active render's track genuinely immutable: nothing here ever second-guesses whether
    # a file still in use is "probably" safe to remove right now.
    state = dict(s["state"])
    state["music"] = {"path": None, "bed": False}
    return _split_out(store.splitscreen_save(user["id"], sid, state=state))

#: Renders run in the background, one at a time (bounded, like the reel-edit POOL above and the Studio
#: pool below it): a render is real ffmpeg encoding work, so an unbounded pool could let many requests
#: pile up and starve the machine. The project's own id (sid) doubles as the job id for polling --
#: GET /api/splitscreen/{sid} is the progress-poll endpoint, and its "status"/"error" fields carry
#: progress and failure reporting. Status moves idle -> queued -> rendering -> done|failed.
SPLIT_POOL = ThreadPoolExecutor(max_workers=2)

def _split_render_work(uid, sid, top_path, bottom_path, swap, text, music, duration, out):
    """Renders to a private temp file next to the real output and only renames it into place on
    success (os.replace is atomic on the same filesystem), so a GET .../file racing a render never
    sees a half-written output, and two renders of the same project (which can no longer happen
    concurrently -- see splitscreen_try_queue -- but might from a future bug or manual DB poke)
    can't corrupt each other's bytes by writing to the same path at once.

    `music`'s "music"."path", if set, is always this render's own private snapshot copy (see
    _split_music_snapshot, called by splitscreen_render right after it wins the queueing race) --
    never the shared file a later upload/removal might still be about to touch. That copy exists
    only for this one render attempt, so it's deleted here once the attempt is over, success or not."""
    snapshot_path = ((music or {}).get("music") or {}).get("path")
    store.splitscreen_status(uid, sid, "rendering")
    base, ext = os.path.splitext(out)
    tmp_out = f"{base}.tmp-{uuid.uuid4().hex[:8]}{ext}"     # keep the real extension -- ffmpeg picks its
                                                              # output muxer from the filename, not the content
    try:
        splitscreenlib.render_video(top_path, bottom_path, swap, text, music, duration, tmp_out)
        os.replace(tmp_out, out)
    except Exception as e:
        print(f"splitscreen {sid} failed: {type(e).__name__}: {e}", flush=True)     # full detail for the server log only
        if os.path.exists(tmp_out):
            _rm(tmp_out)
        store.splitscreen_status(uid, sid, "failed", error=f"Could not render that: {str(e)[:250]}")
        return
    finally:
        if snapshot_path and os.path.exists(snapshot_path):
            _rm(snapshot_path)
    store.splitscreen_status(uid, sid, "done")

def _split_render_pairs_work(uid, sid, pairs, text, music, out):
    """Same temp-file-then-atomic-rename pattern as _split_render_work above, for the multi-pair
    sequence renderer (splitscreenlib.render_pairs) instead of the original single-pair one -- and the
    same private-snapshot immutability and clean-up for its music track."""
    snapshot_path = ((music or {}).get("music") or {}).get("path")
    store.splitscreen_status(uid, sid, "rendering")
    base, ext = os.path.splitext(out)
    tmp_out = f"{base}.tmp-{uuid.uuid4().hex[:8]}{ext}"
    try:
        splitscreenlib.render_pairs(pairs, text, music, tmp_out)
        os.replace(tmp_out, out)
    except Exception as e:
        print(f"splitscreen {sid} (pairs) failed: {type(e).__name__}: {e}", flush=True)
        if os.path.exists(tmp_out):
            _rm(tmp_out)
        store.splitscreen_status(uid, sid, "failed", error=f"Could not render that: {str(e)[:250]}")
        return
    finally:
        if snapshot_path and os.path.exists(snapshot_path):
            _rm(snapshot_path)
    store.splitscreen_status(uid, sid, "done")

@app.post("/api/splitscreen/{sid}/render")
def splitscreen_render(sid: str, user=Depends(current_user)):
    """Queues a render in the background and returns right away with status=queued. Poll
    GET /api/splitscreen/{sid} (status moves to rendering, then done or failed) to see how it's going.

    Exactly one render can be in flight per project: store.splitscreen_try_queue() is a single guarded
    SQL UPDATE (idle/done/failed -> queued, matched by WHERE status NOT IN (...)), not a read-then-write,
    so two requests that arrive at the same instant can't both see "not rendering" and both proceed --
    only one UPDATE can match before the other observes status='queued' and loses the race honestly. It
    also hands back the project's state exactly as it stood at that same instant (see its own docstring),
    which is what gets snapshotted into an immutable per-render music copy below -- not a separately
    re-read, slightly-later state a racing upload/removal could already have mutated.

    A project with a non-empty "pairs" list renders the whole multi-pair sequence (splitscreenlib.
    render_pairs); one with an empty "pairs" list (the original, still fully supported workflow) renders
    through the original single-pair path (splitscreenlib.render_video), completely unchanged."""
    s = _own_splitscreen(user["id"], sid)
    state = s["state"]
    out = os.path.join(_split_dir(user["id"]), f"{sid}.mp4")
    pairs_in = state.get("pairs") or []
    if pairs_in:
        resolved = []
        for i, pr in enumerate(pairs_in):
            if not pr.get("top") or not pr.get("bottom"):
                raise HTTPException(400, f"Pair {i + 1} needs both a top and a bottom clip.")
            top_path, bottom_path = _split_clip_path(user["id"], pr["top"]), _split_clip_path(user["id"], pr["bottom"])
            if not top_path or not bottom_path:
                raise HTTPException(400, f"One of pair {i + 1}'s clips isn't available any more. Pick another.")
            resolved.append({"top_path": top_path, "bottom_path": bottom_path, "swap": bool(pr.get("swap")),
                            "duration": pr.get("duration"), "crop_top": pr.get("crop_top"), "crop_bottom": pr.get("crop_bottom")})
        won, fresh_state = store.splitscreen_try_queue(user["id"], sid)
        if not won:
            raise HTTPException(409, "This project is already rendering. Wait for it to finish.")
        # fresh_state is captured by splitscreen_try_queue itself, inside the same lock-held critical
        # section as the UPDATE that won the queueing race -- not a separate read afterward a racing
        # upload/removal could land in between. Snapshot its music immediately into a private copy --
        # see _split_music_snapshot -- so nothing racing afterward can touch it either.
        fresh_music = (fresh_state or {}).get("music") or {}
        music_snapshot = _split_music_snapshot(user["id"], sid, fresh_music)
        try:
            SPLIT_POOL.submit(_split_render_pairs_work, user["id"], sid, resolved, state.get("text") or "",
                              {"music": music_snapshot}, out)
        except Exception as e:
            store.splitscreen_status(user["id"], sid, "failed", error=f"Could not start the render: {str(e)[:200]}")
            raise HTTPException(503, "Could not start the render right now. Try again in a moment.")
        return _split_out(_own_splitscreen(user["id"], sid))

    if not state.get("top") or not state.get("bottom"):
        raise HTTPException(400, "Pick a top and a bottom clip first.")
    top_path, bottom_path = _split_clip_path(user["id"], state["top"]), _split_clip_path(user["id"], state["bottom"])
    if not top_path or not bottom_path:
        raise HTTPException(400, "One of the chosen clips isn't available any more. Pick another.")
    duration = min(float(state.get("duration") or SPLIT_MAX_SECONDS), SPLIT_MAX_SECONDS)
    won, fresh_state = store.splitscreen_try_queue(user["id"], sid)
    if not won:
        raise HTTPException(409, "This project is already rendering. Wait for it to finish.")
    # Same atomically-captured-state-then-snapshot as the multi-pair branch above: use whatever music
    # was actually current at the exact instant this render won the race, and make it immutable here.
    fresh_music = (fresh_state or {}).get("music") or {}
    music_snapshot = _split_music_snapshot(user["id"], sid, fresh_music)
    try:
        SPLIT_POOL.submit(_split_render_work, user["id"], sid, top_path, bottom_path, bool(state.get("swap")),
                          state.get("text") or "", {"music": music_snapshot}, duration, out)
    except Exception as e:
        # Pool rejected the job (e.g. shutting down) -- don't leave the project stuck reading "queued"
        # forever with no job actually working on it.
        store.splitscreen_status(user["id"], sid, "failed", error=f"Could not start the render: {str(e)[:200]}")
        raise HTTPException(503, "Could not start the render right now. Try again in a moment.")
    return _split_out(_own_splitscreen(user["id"], sid))

@app.get("/api/splitscreen/{sid}/file")
def splitscreen_file(sid: str, user=Depends(current_user)):
    s = _own_splitscreen(user["id"], sid)
    if s["status"] != "done":
        raise HTTPException(400, "This project hasn't finished rendering yet." if s["status"] in ("queued", "rendering")
                                 else "This project hasn't been rendered yet.")
    out = os.path.join(_split_dir(user["id"]), f"{sid}.mp4")
    if not os.path.exists(out):
        raise HTTPException(404, "The rendered file is missing; render it again.")
    fname = re.sub(r"[^\w\- ]+", "", s["name"])[:60].strip() + ".mp4" if s["name"] else "split-screen.mp4"
    return FileResponse(out, filename=fname, media_type="video/mp4")

# ---------- Framing Check: a single talking-head test clip, not saved to the Bank ----------
@app.post("/api/framing/check")
def framing_check(clip: UploadFile = File(...), user=Depends(current_user)):
    d = _bank_dir(user["id"], "_framing")
    for old in os.listdir(d):                              # one test clip kept at a time, per account
        _rm(os.path.join(d, old))
    cid = uuid.uuid4().hex[:12]
    path = os.path.join(d, f"{cid}{os.path.splitext(clip.filename or '')[1] or '.mp4'}")
    try:
        _save(clip, path)
        if not media.is_video_container(path):
            raise HTTPException(400, "That doesn't look like a video file. Upload an mp4 or mov.")
        report = filming.check_clip(path, "talking")
    except HTTPException:
        _rm(path)
        raise
    except Exception:
        _rm(path)
        raise HTTPException(400, "Could not read that clip. Try a different export of the file.")
    return {"id": cid, **report}

@app.get("/api/framing/{cid}/file")
def framing_file(cid: str, user=Depends(current_user)):
    d = _bank_dir(user["id"], "_framing")
    for name in os.listdir(d):
        if name.startswith(cid):
            return FileResponse(os.path.join(d, name), headers={"Cache-Control": "no-store"})
    raise HTTPException(404, "That test clip is gone; upload another.")

# ---------- Connect Phone: pair a phone by QR code to film straight into the Bank ----------
# No Claude Desktop, no local app and no API key ever reaches the phone: the QR code is a web link to a
# short-lived, one-account-scoped pairing token (its hash, never the token itself, is what's stored), and the
# mobile page it opens only talks to the two token-scoped routes below -- nothing that needs a sign-in.
PAIR_TTL = 20 * 60                                          # 20 minutes: one filming session, not a standing credential

@app.post("/api/pair/create")
def pair_create(request: Request, user=Depends(current_user)):
    token, expires = store.pairing_create(user["id"], PAIR_TTL)
    url = f"{base_url(request)}/film/{token}"
    img = qrcode.make(url, box_size=8, border=2)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return {"url": url, "expires_in": int(expires - time.time()), "qr_png_base64": base64.b64encode(buf.getvalue()).decode()}

@app.get("/api/pair/status")
def pair_status(user=Depends(current_user)):
    exp = store.pairing_active(user["id"])
    return {"active": bool(exp), "expires_in": max(0, int(exp - time.time())) if exp else 0}

@app.post("/api/pair/revoke")
def pair_revoke(user=Depends(current_user)):
    store.pairing_revoke(user["id"])
    return {"ok": True}

def _pair_uid(token):
    uid = store.pairing_user(token)
    if not uid:
        raise HTTPException(404, "This filming link has expired. Go back to your computer and get a new QR code.")
    return uid

@app.get("/api/pair/{token}/bank")
def pair_bank(token: str):
    """What the phone sees: the same locations and shots as the Bank page, read-only except for uploads."""
    uid = _pair_uid(token)
    out = []
    for loc in store.bank_locations_for(uid):
        shots = store.bank_shots_for(uid, location_id=loc["id"])
        out.append({**_loc_out(loc), "shots": [_shot_out(s, loc["plan"]) for s in shots],
                   "filled": sum(1 for s in shots if s["status"] == "accepted")})
    return out

@app.post("/api/pair/{token}/shots/{sid}/upload")
def pair_shot_upload(token: str, sid: str, clip: UploadFile = File(...)):
    uid = _pair_uid(token)
    if not store.bank_shot_get(uid, sid):
        raise HTTPException(404, "No such shot.")
    return _bank_upload(uid, sid, clip)

@app.get("/film/{token}", response_class=HTMLResponse)
def film_page(token: str):
    """The mobile filming page itself. Always served, whatever the token's state -- the page's own script
    checks it against /api/pair/{token}/bank and shows 'this link has expired' if that comes back 404,
    rather than failing to load at all (a stale bookmark should give a clear message, not a blank page)."""
    token = re.sub(r"[^A-Za-z0-9_\-]", "", token)[:64]
    with open(os.path.join(os.path.dirname(__file__), "web", "film.html"), encoding="utf-8") as f:
        return f.read().replace("__TOKEN__", token)

# ---------- your data: download it, delete it ----------
def _rm(path):
    """Removes a file or folder, but only inside the data folder."""
    root, p = os.path.realpath(DATA), os.path.realpath(path)
    if p.startswith(root + os.sep) and os.path.lexists(p):
        if os.path.isdir(p) and not os.path.islink(p):
            shutil.rmtree(p, ignore_errors=True)
        else:
            try:
                os.remove(p)
            except OSError:
                pass

RUNNING = "status NOT IN ('done','failed','reference_blocked','interrupted','expired','deleted')"

def _erase(uid):
    """Deletes an account: the rows lose everything personal, then the files go. Refused while its work runs
    or while a monthly plan is still billing (that has to be cancelled with Paddle first)."""
    s = store.sub_for(uid)
    if s and s["status"] in ("active", "trialing", "past_due", "paused"):
        raise HTTPException(409, "This account still has a monthly plan. Cancel it first (the link is in the Paddle "
                                 "receipt email), and delete the account once the plan has ended.")
    with CLEAN_LOCK:
        if store.q(f"SELECT COUNT(*) FROM jobs WHERE user_id=? AND {RUNNING}", (uid,))[0][0] or \
           store.q("SELECT COUNT(*) FROM assets WHERE user_id=? AND status='working'", (uid,))[0][0] or \
           store.q("SELECT COUNT(*) FROM splitscreens WHERE user_id=? AND status IN ('queued','rendering')", (uid,))[0][0]:
            raise HTTPException(409, "An edit or a generation is still running. Try again when it finishes.")
        jobs = store.delete_user(uid)
        if jobs is None:
            raise HTTPException(404, "No such account.")
        for jid in jobs:
            _rm(_rdir(jid))
            LIVE.pop(jid, None)
        for sub in ("assets", "studio", "brand", "drafts", "bank", "music", "carousel", "splitscreen", "saved-shoots"):
            _rm(os.path.join(DATA, sub, str(uid)))
    return len(jobs)

@app.get("/api/account/data")
def account_data(user=Depends(current_user)):
    """Everything kept about this account, as one JSON file (reels and pictures themselves download from the site)."""
    uid = user["id"]
    created = store.q("SELECT created FROM users WHERE id=?", (uid,))[0][0]
    reels = []
    for j in store.jobs_for(uid, 100000):
        rep = (store.job_get(j["id"]) or {}).get("report") or {}
        reels.append({**j, "transcript": rep.get("transcript"), "credits_charged": rep.get("credits_charged")})
    data = {"email": user["email"], "created": created, "email_confirmed": user["verified"],
            "sign_in_with": [p for (p,) in store.q("SELECT provider FROM identities WHERE user_id=?", (uid,))],
            "credits": store.balance(uid), "plan": _plan(uid), "credit_history": store.history(uid, 100000),
            "reels": reels, "library": store.assets_for(uid, 100000),
            "brand_profile": (store.brand_get(uid) or {}).get("data"),
            "filming_assistant_locations": [l["name"] for l in store.bank_locations_for(uid)],
            "carousel_collections": [c["name"] for c in store.carousel_collections_for(uid)],
            "note": (f"Reels, uploads, library items and Filming Assistant clips are deleted {KEEP_DAYS} days "
                     f"after they are made." if KEEP_DAYS else "")}
    return Response(json.dumps(data, ensure_ascii=False, indent=1), media_type="application/json",
                    headers={"Content-Disposition": 'attachment; filename="editglow-my-data.json"'})

@app.post("/api/account/delete")
def account_delete(confirm: str = Body(..., embed=True), user=Depends(current_user)):
    if (confirm or "").strip().lower() != user["email"]:
        raise HTTPException(400, "Type your email address exactly as shown to confirm.")
    _erase(user["id"])
    resp = JSONResponse({"deleted": True})
    resp.delete_cookie(COOKIE, path="/")
    return resp

# ---------- clean-up: old reels and files are removed after KEEP_DAYS ----------
CLEAN_LOCK = threading.Lock()

def cleanup(now=None):
    _draft_sweep()                                         # unused AI drafts: one day, whatever KEEP_DAYS says
    if KEEP_DAYS <= 0:
        return {"off": True}
    cutoff = (now or time.time()) - KEEP_DAYS * 86400
    with CLEAN_LOCK:
        if store.busy():
            return {"skipped": "an edit or a generation is running; it runs again later"}
        jobs, files = store.expire_before(cutoff)
        for jid in jobs:
            _rm(_rdir(jid))
            LIVE.pop(jid, None)
        for f in files:
            _rm(f)
        swept, rd = 0, os.path.join(DATA, "reels")
        for name in (os.listdir(rd) if os.path.isdir(rd) else []):
            j, p = store.job_get(name), os.path.join(rd, name)
            if (j and j["status"] in ("expired", "deleted")) or (not j and os.path.getmtime(p) < cutoff):
                _rm(p); swept += 1                        # left over: a failed upload, or a delete that was interrupted
        for sub in ("assets", "studio", "bank", "music", "carousel", "splitscreen", "saved-shoots"):     # cached generations, reference pictures, Bank clips, tracks, carousel photos, split-screen renders
            for dp, _, fn in os.walk(os.path.join(DATA, sub)):
                for f in fn:
                    fp = os.path.join(dp, f)
                    try:
                        if os.path.getmtime(fp) < cutoff:
                            os.remove(fp); swept += 1
                    except OSError:
                        pass
        for sid, uid2, path in store.q("SELECT id, user_id, path FROM bank_shots WHERE status='accepted' AND path IS NOT NULL"):
            if not os.path.exists(path):                    # the file above was just swept away by age
                store.bank_shot_clear(uid2, sid)
        for pid, uid2, path in store.q("SELECT id, user_id, path FROM carousel_photos"):
            if not os.path.exists(path):
                store.q("DELETE FROM carousel_photos WHERE id=?", (pid,))
        store.q("DELETE FROM pairings WHERE expires<?", (time.time(),))
        for sid, uid2 in store.q("SELECT id, user_id FROM splitscreens WHERE status='done'"):
            if not os.path.exists(os.path.join(DATA, "splitscreen", str(uid2), f"{sid}.mp4")):
                store.splitscreen_status(uid2, sid, "idle")      # the file above was just swept away by age
    return {"reels": len(jobs), "library": len(files), "other_files": swept}

def _cleanup_loop():
    time.sleep(120)
    while True:
        try:
            r = cleanup()
            if r.get("reels") or r.get("library") or r.get("other_files"):
                print("clean-up:", r, flush=True)
        except Exception as e:
            print("clean-up failed:", type(e).__name__, e, flush=True)
        time.sleep(6 * 3600)

if KEEP_DAYS > 0 and E("REELFORGE_CLEANUP", "1") == "1":
    threading.Thread(target=_cleanup_loop, daemon=True, name="cleanup").start()

# ---------- editor ----------
def _live(jid, **kw):
    with LOCK:
        LIVE.setdefault(jid, {"log": [], "clone": None}).update(kw)

def _save(up, path):
    size = 0
    with open(path, "wb") as f:
        while chunk := up.file.read(1 << 20):
            size += len(chunk)
            if size > MAX_MB << 20:
                raise HTTPException(413, f"file is larger than {MAX_MB} MB")
            f.write(chunk)

def _rdir(jid):
    return os.path.join(DATA, "reels", jid)

def _state_load(jid):
    with open(os.path.join(_rdir(jid), "project.json"), encoding="utf-8") as f:
        return json.load(f)

def _state_save(jid, state):
    with open(os.path.join(_rdir(jid), "project.json"), "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)

def build_style(state):
    """A project's state (preset, language, cloned look, the user's changes, visuals) -> the engine's style."""
    st = stylelib.merge(stylelib.load(state["preset"]), brandlib.style_over(state.get("brand")))
    st = stylelib.merge(st, state.get("cloned") or {})
    st = stylelib.merge(st, {"banner": {"enabled": True, "text": state["banner"]}} if state.get("banner") else {})
    if state["language"] == "auto":                       # found from the speech; fonts are set once it is known
        st = stylelib.merge(st, {"asr": {"backend": "whisper", "language": "auto"}})
    else:
        st = stylelib.for_language(st, state["language"])
    st = stylelib.merge(st, opts_style(state.get("opts") or {}, state.get("brand") or {}))
    st = stylelib.merge(st, state.get("over") or {})
    kit = state.get("brand") or {}                         # drawn screens: brand colour and initials on the sign-off
    name = str(kit.get("name") or "").strip()
    cl = state.get("cloned") or {}
    st["screens"] = {"initials": "".join(p[0] for p in name.split()[:2]).upper() if name else "",
                     "doc_lang": state.get("doc_lang") or None,
                     "accent": kit.get("accent") or kit.get("primary") or (cl.get("full_cards") or {}).get("bg")
                               or (cl.get("palette") or [None])[0]}
    return st

OPTIONS = {   # the choices on the Create page, and their defaults (the house style: Calm, cut retakes)
    "timing": ("cut", "keep"), "energy": ("calm", "lively", "max"), "colour": ("natural", "none"),
    "voice": ("clean", "strong", "none"), "loudness": ("-14", "-16"), "music": ("none", "bed"),
}

def clean_opts(timing="cut", orders="", energy="calm", colour="natural", voice="clean", loudness="-14", music="none",
               looks="1", intro_name="", intro_tag="", cutout=""):
    """The Create page options, checked. Anything outside the lists falls back to the default."""
    vals = {"timing": timing, "energy": energy, "colour": colour, "voice": voice, "loudness": loudness, "music": music}
    o = {k: (v if v in OPTIONS[k] else OPTIONS[k][0]) for k, v in vals.items()}
    o["orders"] = str(orders) in ("1", "true", "on")
    o["looks"] = str(looks) not in ("0", "false", "off")
    o["intro_name"] = re.sub(r"\s+", " ", str(intro_name or "")).strip()[:40]
    o["intro_tag"] = re.sub(r"\s+", " ", str(intro_tag or "")).strip()[:60]
    o["cutout"] = str(cutout) in ("1", "true", "on")
    return o

def opts_style(o, kit=None):
    """Create page options -> the engine's style."""
    if not o:
        return {}
    kit = kit or {}
    name = o.get("intro_name") or str(kit.get("name") or "").strip()
    tag = o.get("intro_tag") or (("@" + kit["handle"]) if kit.get("handle") else "")
    return {"timing": o.get("timing", "cut"), "energy": o.get("energy", "calm"), "colour": o.get("colour", "natural"),
            "orders": {"enabled": bool(o.get("orders"))}, "voice": {"clean": o.get("voice", "clean")},
            "audio": {"target_lufs": float(o.get("loudness", "-14"))}, "music": {"bed": o.get("music") == "bed"},
            "intro": {"enabled": bool(o.get("looks", True)), "name": name, "tagline": tag},
            "cta": {"enabled": bool(o.get("looks", True))}, "cutout": {"enabled": bool(o.get("cutout"))}}

def _resolve_assets(specs, uid):
    """Visuals that point at the user's own library, or an accepted B-roll Bank clip, get that file;
    anything else stays a prompt."""
    out = []
    for sp in specs:
        sp = dict(sp)
        if "asset" in sp:
            a = store.asset_get(sp["asset"])
            if a and a["user_id"] == uid and a["status"] == "done" and a["path"] and os.path.exists(a["path"]):
                sp["src"], sp["type"] = a["path"], a["kind"]
                sp.pop("prompt", None)
            else:
                sp["missing"] = True                       # kept in place so visual numbers stay aligned; not drawn
        elif "bank_shot" in sp:
            s = store.bank_shot_get(uid, sp["bank_shot"])
            if s and s["status"] == "accepted" and s["path"] and os.path.exists(s["path"]):
                sp["src"], sp["type"] = s["path"], "video"
                sp.pop("prompt", None)
            else:
                sp["missing"] = True
        out.append(sp)
    return out

def _new_generation(specs, before=()):
    """Pictures and seconds of video that prompted visuals would generate, ignoring ones already in the project."""
    had = {(v.get("type"), v.get("prompt")) for v in before}
    return pricing.planned_generation([v for v in specs if "asset" not in v and "bank_shot" not in v
                                       and (v.get("type"), v.get("prompt")) not in had])

def _end_card(jid, state, st):
    """The brand's closing card for this reel, if the profile asks for one. A failure here never stops the edit."""
    kit = state.get("brand") or {}
    if not kit.get("end_card"):
        return None
    try:
        logo = os.path.join(_rdir(jid), "brand_logo.png")
        out = brandlib.end_card_image(kit, logo if os.path.exists(logo) else None, st["canvas"]["width"], st["canvas"]["height"],
                                      os.path.join(_rdir(jid), "end_card.png"))
        st["end_card"] = {"image": out, "dur": brandlib.END_CARD_SECONDS}
    except Exception as e:
        print(f"end card for {jid} failed: {type(e).__name__}: {e}", flush=True)
        return "the closing card could not be made this time, so the reel ends without it"
    return None

def _brand_snapshot(uid, d, use=True):
    """The profile as it is now, copied into the reel, so later changes to the profile never alter this reel."""
    b = store.brand_get(uid) if use else None
    if not b or brandlib.is_empty(b["data"]):
        return None
    if b.get("logo") and os.path.exists(b["logo"]):
        shutil.copy(b["logo"], os.path.join(d, "brand_logo.png"))
    return b["data"]

def _work(jid, uid, state, reserved, duration, ref_path=None, ref_url="", reuse=None, revision=False, hook_version=False):
    d = _rdir(jid)
    def log(m):
        update = {"log": LIVE[jid]["log"] + [m]}
        stages = {"Reading speech": "Reading speech", "Writing suggestions": "Planning the edit", "Creating video": "Creating video"}
        stages.update({name: name for name in ("Preparing visuals", "Preparing captions", "Preparing audio")})
        if m in stages:
            update["progress"] = stages[m]
            try:
                with open("/sys/fs/cgroup/memory.current") as handle:
                    used_mb = int(handle.read().strip()) // (1024 * 1024)
                print(f"edit {jid} stage={m} memory_mb={used_mb}", flush=True)
            except (OSError, ValueError):
                print(f"edit {jid} stage={m}", flush=True)
        _live(jid, **update)
    give_back = lambda why: store.add_credits(uid, reserved, f"refund: {why}", f"refund:{jid}")
    try:
        if ref_url and not ref_path:
            store.job_set(jid, "fetching reference")
            try:
                ref_path = fetch.fetch(ref_url, os.path.join(d, "ref"))
            except fetch.FetchBlocked as e:
                give_back("reference link refused")
                return store.job_set(jid, "reference_blocked", str(e))
        if ref_path:
            store.job_set(jid, "analysing reference")
            res = clone.clone(ref_path, os.path.join(d, "cloned_style.json"), os.path.join(d, "ref"))
            state["cloned"] = res["style"]
            _state_save(jid, state)
            _live(jid, clone=res["summary"])
        st = build_style(state)
        st["visuals"] = _resolve_assets(state["visuals"], uid)
        card_note = _end_card(jid, state, st)
        store.job_set(jid, "editing")
        rep = pipeline.edit(os.path.join(d, "input.mp4"), os.path.join(d, "reel.mp4"), st, os.path.join(d, "work"), log, qa_later=True,
                            assets_dir=os.path.join(DATA, "assets", str(uid)), reuse=reuse,
                            auto_broll=state.get("auto") or False, brief=state.get("brief") or "",
                            extra_cuts=state.get("cuts"), caption_fixes=state.get("fixes"),
                            word_edits=state.get("word_edits"), restores=state.get("restores"), hook=state.get("hook"),
                            brand=brandlib.context(state.get("brand")))
        if card_note:
            rep["warnings"] = rep.get("warnings", []) + [card_note]
        rep.pop("words", None)
        if state["language"] == "auto" and rep.get("language"):   # from now on this reel is in the language that was heard
            state["language"] = rep["language"]
            _state_save(jid, state)
        h = rep.get("hook")
        if h:                                              # keep the candidates: later versions and edits never ask the model again
            state["hook"] = {k: h.get(k) for k in ("pick", "candidates", "warmup", "by", "extras")}
            state["hook"]["types"] = h.get("types_requested", "auto")
            _state_save(jid, state)
        if state.get("auto"):                              # planned once: later changes keep these visuals, never re-plan
            state["visuals"] = state["visuals"] + [{k: v for k, v in sp.items() if k != "src"} for sp in rep.get("auto_visuals") or []]
            state["auto"] = ""
            _state_save(jid, state)
        g = rep.get("generation") or {}
        # Charge what was actually done: generation that failed, was switched off, or came from this user's cache is not billed.
        hook_used = bool(h and h.get("used"))
        final = pricing.cost(duration, state["language"], bool(state.get("cloned")) and not revision,
                             int(g.get("images", 0)), int(g.get("video_seconds", 0)), revision=revision and not hook_version,
                             hook=hook_used and (hook_version or not revision), hook_version=hook_version,
                             cutout=bool(rep.get("cutout_used")) and not revision)     # only when a cut-out was really made
        charge = min(final["total"], reserved)
        if reserved > charge:
            store.add_credits(uid, reserved - charge, f"unused part of the quote for reel {jid}", f"settle:{jid}")
        rep["credits_charged"], rep["credits_quoted"], rep["charge_lines"] = charge, reserved, final["lines"]
        rep["director"] = state.get("last_change")
        if h and h.get("used"):
            rep["hook_made"] = dict(state.get("hook_made") or {}, **{str(h.get("pick")): jid})
        rep["visuals_now"] = [{k: v for k, v in sp.items() if k in ("type", "when", "at", "dur", "layout", "prompt", "text", "asset",
                                                                    "bank_shot", "screen", "title")}
                              for sp in state["visuals"]]
        store.job_set(jid, "done", report=rep)
    except Exception as e:
        give_back("edit failed")
        print(f"edit {jid} failed: {type(e).__name__}: {e}", flush=True)     # full detail for the server log only
        store.job_set(jid, "failed", str(e) if isinstance(e, ValueError) and str(e) and "/" not in str(e) else
                      "Something went wrong while editing this reel. Please try again, and contact us if it happens again.")
        return
    try:                                                   # the reel is already shown; the checks follow a moment later
        rep["qa"] = pipeline.finish_qa(os.path.join(d, "reel.mp4"), os.path.join(d, "work"))
    except Exception as e:
        print(f"checks for {jid} failed: {type(e).__name__}: {e}", flush=True)
        rep["qa"] = {"verdict": "skipped", "checks": [{"check": "quality checks", "status": "warn",
                                                       "detail": "the checks could not run this time; the reel itself is fine"}]}
    if (store.job_get(jid) or {}).get("status") == "done":
        store.job_set(jid, "done", report=rep)

# ai-director-caption-choice-v1
def _initial_caption_over(value):
    # Missing field keeps legacy API callers' preset behaviour.
    if value == "":
        return {}
    if value not in ("0", "1"):
        raise HTTPException(400, "captions must be 0 or 1")
    return {"captions": {"enabled": value == "1"}}

@app.post("/api/jobs")
def create_job(video: UploadFile | None = File(None), preset: str = Form("clean"), banner: str = Form(""),
               reference_url: str = Form(""), reference: UploadFile | None = File(None),
               instructions: str = Form(""), language: str = Form("en"), auto_broll: str = Form(""),
               hook: str = Form("auto"), hook_types: str = Form(""), use_brand: str = Form("1"), draft: str = Form(""),
               doc_lang: str = Form(""), timing: str = Form("cut"), orders: str = Form(""), energy: str = Form("calm"),
               colour: str = Form("natural"), voice: str = Form("clean"), loudness: str = Form("-14"), music: str = Form("none"),
               looks: str = Form("1"), intro_name: str = Form(""), intro_tag: str = Form(""), cutout: str = Form(""),
               bank_visuals: str = Form("[]"), captions: str = Form(""), user=Depends(current_user)):
    initial_caption_over = _initial_caption_over(captions)
    if auto_broll and not planner.limits(auto_broll):
        raise HTTPException(400, "auto_broll must be empty, screens, light or rich")
    if hook not in ("auto", "pick", "off"):                 # an empty field arrives as the default, so "off" says off
        raise HTTPException(400, "hook must be auto, pick or off")
    hook = "" if hook == "off" else hook
    picked = [t.strip() for t in hook_types.split(",") if t.strip()]
    if hook == "pick" and (not picked or any(t not in hooks.TYPES for t in picked)):
        raise HTTPException(400, "Choose at least one hook: verbal, title, interrupt or rehook.")
    if auto_broll in ("light", "rich") and not (llm.available() and E("REELFORGE_PROVIDER", "")):
        raise HTTPException(400, "AI pictures are not switched on for this service. Choose Screens instead.")
    if not user["verified"]:
        raise HTTPException(403, "Confirm your email address first. Check your inbox for the link.")
    opts = clean_opts(timing, orders, energy, colour, voice, loudness, music, looks, intro_name, intro_tag, cutout)
    if opts["cutout"] and not _cutout_ok():
        raise HTTPException(400, "Cut-out effects are not installed on this service right now. Turn them off and try again.")
    _check_language(language)
    if preset not in stylelib.PRESETS:
        raise HTTPException(400, "unknown preset")
    if reference_url and not fetch.is_url(reference_url):
        raise HTTPException(400, "Use a link from Instagram, TikTok, YouTube or Facebook, or upload the reel file.")
    if store.balance(user["id"]) < pricing.table()["minimum"]:
        raise HTTPException(402, "You are out of credits. Add credits to edit another reel.")
    dm, reuse = None, None
    if draft:                                              # the take was already uploaded for an AI draft
        if not re.fullmatch(r"[0-9a-f]{16}", draft):
            raise HTTPException(400, "unknown draft")
        dm = _draft_meta(user["id"], draft)
        if not dm or not os.path.exists(os.path.join(_ddir(user["id"], draft), "input.mp4")):
            raise HTTPException(410, "That upload is no longer available. Choose the video again.")
        if dm.get("status") == "working":
            raise HTTPException(409, "The AI is still listening to this video. Wait a moment, then press Edit.")
    elif video is None or not video.filename:
        raise HTTPException(400, "Choose a video to edit.")
    jid = uuid.uuid4().hex[:16]
    d = _rdir(jid)
    os.makedirs(d)
    try:
        if dm:
            dd = _ddir(user["id"], draft)
            os.replace(os.path.join(dd, "input.mp4"), os.path.join(d, "input.mp4"))
            asr = os.path.join(dd, "work", "asr.json")
            heard = dm.get("language") if dm.get("status") == "done" else None
            if heard and os.path.exists(asr) and language in ("auto", heard):
                os.makedirs(os.path.join(d, "draft"), exist_ok=True)
                reuse = os.path.join(d, "draft", "asr.json")
                shutil.copyfile(asr, reuse)
                language = heard                           # known now, so the quote is exact
            _rm(dd)
        else:
            _save(video, os.path.join(d, "input.mp4"))
        if not media.is_video_container(os.path.join(d, "input.mp4")):
            raise HTTPException(400, "That file is not a video we can read. Upload an MP4, MOV or WebM file.")
        ref_path = None
        if reference is not None and reference.filename:
            ref_path = os.path.join(d, "reference_upload.mp4")
            _save(reference, ref_path)
            if not media.is_video_container(ref_path):
                raise HTTPException(400, "The reference reel is not a video we can read. Upload an MP4, MOV or WebM file.")
        try:
            duration = media.probe(os.path.join(d, "input.mp4"))["duration"]
        except Exception:
            raise HTTPException(400, "That file could not be read as a video.")
        if duration > MAX_MINUTES * 60:
            raise HTTPException(400, f"Recordings can be up to {MAX_MINUTES} minutes long.")
        specs, notes = directives.parse(instructions[:4000])
        from .saved_media import bank_visuals as selected_bank_visuals
        specs += selected_bank_visuals(bank_visuals, user["id"], duration)
        images, vsec = _new_generation(specs)
        ai, av = planner.quote_generation(auto_broll)
        q = pricing.cost(duration, language, bool(ref_path or reference_url), images + ai, vsec + av, hook=bool(hook),
                         cutout=opts["cutout"])
        if not store.spend(user["id"], q["total"], f"reel {jid} (quote)", f"job:{jid}"):
            raise HTTPException(402, f"This edit needs {q['total']} credits and you have {store.balance(user['id'])}.")
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    kit = _brand_snapshot(user["id"], d, use_brand != "0")
    state = {"preset": preset, "language": language, "banner": banner.strip()[:120], "cloned": None, "over": initial_caption_over, "brand": kit,
             "visuals": specs, "auto": auto_broll, "brief": instructions[:500] if auto_broll else "",
             "doc_lang": doc_lang if doc_lang in ("en", "ar", "fr") else None,
             "hook": None if not hook else {"pick": 0, "types": "auto" if hook == "auto" else [t for t in hooks.TYPES if t in picked]},
             "cuts": [], "fixes": [], "duration": duration, "root": jid, "opts": opts,
             "last_change": {"notes": notes} if notes else None}
    _state_save(jid, state)
    store.job_new(jid, user["id"])
    _live(jid)
    POOL.submit(_work, jid, user["id"], state, q["total"], duration, ref_path, reference_url.strip(), reuse)
    return {"id": jid, "quote": q, "credits": store.balance(user["id"])}

def _own(jid, user):
    j = store.job_get(jid)
    if not j or (j["user_id"] != user["id"] and not user["is_admin"]):
        raise HTTPException(404, "no such reel")                 # same answer whether it exists or not
    return j

def _alive(j):
    if j["status"] in ("expired", "deleted"):
        raise HTTPException(410, f"This reel has been removed. Reels are kept for {KEEP_DAYS} days." if KEEP_DAYS
                            else "This reel has been removed.")

@app.post("/api/jobs/{jid}/revise")
def revise(jid: str, prompt: str = Body(..., embed=True), user=Depends(current_user)):
    """Change a finished reel by describing the change. The transcript is reused, so this is quick and cheap."""
    j = _own(jid, user)
    _alive(j)
    if j["status"] != "done" or j["user_id"] != user["id"]:
        raise HTTPException(400, "Only a finished reel of your own can be changed.")
    if not (prompt or "").strip():
        raise HTTPException(400, "Describe the change you want.")
    state = _state_load(jid)
    work = os.path.join(_rdir(jid), "work")
    with open(os.path.join(work, "asr.json"), encoding="utf-8") as f:
        source_words = json.load(f)["words"]
    with open(os.path.join(work, "report.json"), encoding="utf-8") as f:
        out_words = json.load(f)["words"]
    lines = [f"[{p[0]['s']:.1f}s] " + " ".join(w["w"] for w in p) for p in render.build_phrases(out_words, 9, 70)]
    st_now = build_style(state)
    now = {k: st_now[k.split(".")[0]].get(k.split(".")[1]) for k in director.STYLE}
    plan = director.plan(prompt, lines, state["visuals"], now)
    if not plan["ops"]:
        return JSONResponse({"changed": False, "reply": plan["reply"] or "I could not turn that into a change to this reel.",
                             "notes": plan["notes"]}, 200)
    new_state, done = director.apply(state, plan["ops"], source_words)
    nid, q = _launch_change(jid, user, state, new_state, {"prompt": prompt.strip()[:2000], "done": done, "notes": plan["notes"],
                                                          "reply": plan["reply"], "by": plan["by"]})
    return {"changed": True, "id": nid, "done": done, "notes": plan["notes"], "reply": plan["reply"], "by": plan["by"],
            "quote": q, "credits": store.balance(user["id"])}

def _job_music_snapshot(nid, music):
    """Returns a copy of `music` (the reel's over.music dict) whose "path", if set, points at a private
    copy hard-linked (falling back to a real copy) into this job's own render directory -- exactly the
    same trick already used for input.mp4 and brand_logo.png just above. This makes the track this job
    will render with immutable from the moment the job is created: a later upload or removal of the
    account's current music track only ever touches the shared staging file under _music_dir(uid), or a
    *different*, earlier job's own private copy -- never this job's. Without this, every job that didn't
    itself touch music inherited the exact same shared path its predecessor used, so a still-queued or
    still-rendering job could have its music file deleted out from under it by an unrelated, later
    upload/removal request that was only trying to change a *different* job's current track."""
    music = dict(music or {})
    p = music.get("path")
    if p and os.path.exists(p):
        dst = os.path.join(_rdir(nid), "music_track" + (os.path.splitext(p)[1] or ".mp3"))
        try:
            os.link(p, dst)
        except OSError:
            shutil.copy(p, dst)
        music["path"] = dst
    return music

def _launch_change(jid, user, state, new_state, change, hook_version=False):
    """Charge for and start a new version of reel jid with new_state. The earlier version is kept."""
    images, vsec = _new_generation(new_state["visuals"], state["visuals"])
    q = pricing.cost(state["duration"], state["language"], False, images, vsec, revision=not hook_version,
                     hook=hook_version, hook_version=hook_version)
    nid = uuid.uuid4().hex[:16]
    with CLEAN_LOCK:
        if (store.job_get(jid) or {}).get("status") != "done":
            raise HTTPException(410, "This reel has been removed.")
        if not store.spend(user["id"], q["total"], f"change to reel {jid} -> {nid} (quote)", f"job:{nid}"):
            raise HTTPException(402, f"This change needs {q['total']} credits and you have {store.balance(user['id'])}.")
        os.makedirs(_rdir(nid))
        for name in ("input.mp4", "brand_logo.png"):
            src, dst = os.path.join(_rdir(jid), name), os.path.join(_rdir(nid), name)
            if not os.path.exists(src):
                continue
            try:
                os.link(src, dst)                          # same file, no second copy on disk
            except OSError:
                shutil.copy(src, dst)
        new_state.pop("suggestions", None)                 # ideas and captions belong to the version they were made for
        new_state.pop("captions", None)
        new_state["last_change"] = dict(change, **{"from": jid})
        over = dict(new_state.get("over") or {})
        if (over.get("music") or {}).get("path"):
            over["music"] = _job_music_snapshot(nid, over["music"])
            new_state["over"] = over
        _state_save(nid, new_state)
        store.job_new(nid, user["id"])
    _live(nid)
    POOL.submit(_work, nid, user["id"], new_state, q["total"], state["duration"], None, "",
                os.path.join(_rdir(jid), "work", "asr.json"), True, hook_version)
    return nid, q

@app.post("/api/jobs/{jid}/hook")
def hook_version(jid: str, body: dict = Body(default={}), user=Depends(current_user)):
    """Another opening for a finished reel: one of the saved hook candidates, or a first hook for a reel made
    without one. Costs the hook price; saved candidates are reused, so the model is asked at most once per reel."""
    j = _own(jid, user)
    _alive(j)
    if j["status"] != "done" or j["user_id"] != user["id"]:
        raise HTTPException(400, "Only a finished reel of your own can get another opening.")
    state = _state_load(jid)
    new = json.loads(json.dumps(state))
    h = state.get("hook")
    if h and h.get("candidates") is not None:
        pick = body.get("pick")
        if not isinstance(pick, int) or isinstance(pick, bool) or not 0 <= pick < len(h["candidates"]):
            raise HTTPException(400, "Choose one of the suggested openings.")
        if pick == h.get("pick"):
            raise HTTPException(400, "This reel already uses that opening.")
        made = dict(state.get("hook_made") or {}, **{str(h.get("pick")): jid})
        if str(pick) in made and (store.job_get(made[str(pick)]) or {}).get("status") == "done":
            return {"id": made[str(pick)], "existing": True, "credits": store.balance(user["id"])}   # never charge twice
        new["hook"] = dict(h, pick=pick)
        new["hook_made"] = made
        label = f'opening: "{h["candidates"][pick]["text"][:70]}"'
    else:
        new["hook"] = {"pick": 0, "types": "auto"}
        label = "hooks added"
    nid, q = _launch_change(jid, user, state, new, {"prompt": "", "done": [label], "notes": [], "reply": "", "by": "hook"},
                            hook_version=True)
    return {"id": nid, "quote": q, "credits": store.balance(user["id"])}

# ---------- AI draft before the edit: upload once, the AI listens and proposes the directions ----------
DRAFTS_PER_DAY = int(E("REELFORGE_DRAFTS_PER_DAY", "10"))
DRAFT_HOURS = 24

def _ddir(uid, did):
    return os.path.join(DATA, "drafts", str(uid), did)

def _draft_meta(uid, did):
    try:
        with open(os.path.join(_ddir(uid, did), "draft.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None

def _draft_put(uid, did, meta):
    path = os.path.join(_ddir(uid, did), "draft.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    os.replace(tmp, path)

def _draft_sweep(uid=None, hours=DRAFT_HOURS):
    """Drafts not turned into an edit are deleted after a day."""
    root = os.path.join(DATA, "drafts")
    cutoff, n = time.time() - hours * 3600, 0
    for u in ([str(uid)] if uid is not None else (os.listdir(root) if os.path.isdir(root) else [])):
        ud = os.path.join(root, u)
        for did in (os.listdir(ud) if os.path.isdir(ud) else []):
            p = os.path.join(ud, did)
            if os.path.getmtime(p) < cutoff and (_draft_meta(u, did) or {}).get("status") != "working":
                _rm(p); n += 1
    return n

def _draft_work(uid, did, language, kit):
    d = _ddir(uid, did)
    meta = _draft_meta(uid, did) or {}
    def progress(stage, message):
        meta.update(stage=stage, progress=message)
        _draft_put(uid, did, meta)
    try:
        progress("transcribing", "Reading speech. Arabic and French may take longer.")
        st = stylelib.load("clean")
        st = stylelib.merge(st, {"asr": {"backend": "whisper", "language": "auto"}}) if language == "auto" else stylelib.for_language(st, language)
        saved = pipeline.transcribe_source(os.path.join(d, "input.mp4"), st, os.path.join(d, "work"), log=lambda m: None)
        words = saved["words"]
        if not words:
            raise ValueError("no speech")
        phrases = [(p[0]["s"], p[-1]["e"], " ".join(w["w"] for w in p)) for p in render.build_phrases(words, 9, 70)]
        progress("drafting", "Writing and checking editing suggestions.")
        r = assist.draft(words, phrases, brandlib.context(kit))
        if r.get("by") != "model":
            meta.update(status="failed", stage="failed", progress="AI request failed.",
                        error=r.get("error") or "AI request failed. Please try again.")
        else:
            meta.update(status="done", stage="done", progress="Draft ready.", language=saved["language"],
                        banner=r["banner"], lines=r["lines"], tips=r["tips"], warnings=r.get("warnings", []), words=len(words))
    except cloud_asr.CloudASRError:
        print(f"draft {did} failed: CloudASRError (local speech fallback disabled)", flush=True)
        meta.update(status="failed", stage="failed", progress="Speech service unavailable.",
                    error="Cloud transcription is unavailable. Check the Groq key, quota and service availability, then retry. Your video is kept; no local model was loaded.")
    except Exception as e:
        print(f"draft {did} failed: {type(e).__name__}", flush=True)
        meta.update(status="failed", stage="failed", progress="Draft failed.",
                    error="The video could not be read or no speech was found. Try a video with clear speech.")
    _draft_put(uid, did, meta)

@app.post("/api/drafts")
def draft_create(video: UploadFile = File(...), language: str = Form("auto"), user=Depends(current_user)):
    """Upload the take once; the AI transcribes it and drafts the directions. The edit then reuses both."""
    if not user["verified"]:
        raise HTTPException(403, "Confirm your email address first.")
    if not llm.available():
        raise HTTPException(400, "The AI helper is not switched on for this service.")
    _check_language(language)
    if store.balance(user["id"]) < pricing.table()["minimum"]:
        raise HTTPException(402, "Add credits first: the draft is free, but it is the first step of an edit.")
    _draft_sweep(user["id"])
    root = os.path.join(DATA, "drafts", str(user["id"]))
    mine = [_draft_meta(user["id"], x) or {} for x in (os.listdir(root) if os.path.isdir(root) else [])]
    if any(m.get("status") == "working" for m in mine):
        raise HTTPException(429, "One draft is already being prepared. Wait for it to finish.")
    if sum(1 for m in mine if m.get("created", 0) > time.time() - 86400) >= DRAFTS_PER_DAY:
        raise HTTPException(429, "You have drafted a lot today. Edit as usual, or try the AI draft again tomorrow.")
    _ai_quota(user["id"], "draft", DRAFTS_PER_DAY)
    did = uuid.uuid4().hex[:16]
    d = _ddir(user["id"], did)
    os.makedirs(d)
    try:
        _save(video, os.path.join(d, "input.mp4"))
        if not media.is_video_container(os.path.join(d, "input.mp4")):
            raise HTTPException(400, "That file is not a video we can read. Upload an MP4, MOV or WebM file.")
        try:
            duration = media.probe(os.path.join(d, "input.mp4"))["duration"]
        except Exception:
            raise HTTPException(400, "That file could not be read as a video.")
        if duration > MAX_MINUTES * 60:
            raise HTTPException(400, f"Recordings can be up to {MAX_MINUTES} minutes long.")
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    kit = (store.brand_get(user["id"]) or {}).get("data")
    _draft_put(user["id"], did, {"status": "working", "created": time.time(), "duration": duration, "asked": language,
                                 "file": (video.filename or "")[:120]})
    POOL.submit(_draft_work, user["id"], did, language, kit)
    return {"id": did, "duration": duration}

@app.get("/api/drafts/{did}")
def draft_get(did: str, user=Depends(current_user)):
    if not re.fullmatch(r"[0-9a-f]{16}", did or ""):
        raise HTTPException(404, "no such draft")
    m = _draft_meta(user["id"], did)
    if not m:
        raise HTTPException(404, "This draft is no longer available.")
    return {k: m.get(k) for k in ("status", "stage", "progress", "language", "banner", "lines", "tips", "warnings", "error", "duration")}

# ---------- AI helpers on a finished reel: post caption and suggested changes ----------
AI_PER_DAY = int(E("REELFORGE_AI_PER_DAY", "60"))         # free helper calls per account per day (each one costs us a model call)
_AI_USE = {}

def _ai_quota(uid, kind="ai", cap=None):
    day = time.strftime("%Y-%m-%d")
    k = (uid, kind, day)
    with LOCK:
        for old in [x for x in _AI_USE if x[2] != day]:
            _AI_USE.pop(old, None)
        if _AI_USE.get(k, 0) >= (cap or AI_PER_DAY):
            raise HTTPException(429, "You have used the AI helper a lot today. It is available again tomorrow.")
        _AI_USE[k] = _AI_USE.get(k, 0) + 1

def _reel_text(jid):
    with open(os.path.join(_rdir(jid), "work", "report.json"), encoding="utf-8") as f:
        out_words = json.load(f)["words"]
    return out_words, [f"[{p[0]['s']:.1f}s] " + " ".join(w["w"] for w in p) for p in render.build_phrases(out_words, 9, 70)]

@app.post("/api/jobs/{jid}/caption")
def post_caption(jid: str, goal: str = Body("", embed=True), user=Depends(current_user)):
    """The caption to post under this reel. Free; rewritten each time it is asked for."""
    j = _own(jid, user)
    _alive(j)
    if j["status"] != "done" or j["user_id"] != user["id"]:
        raise HTTPException(400, "Only a finished reel of your own gets a caption.")
    _ai_quota(user["id"])
    state = _state_load(jid)
    kit = state.get("brand") or {}
    out_words, _ = _reel_text(jid)
    h = state.get("hook") or {}
    cands, pick = h.get("candidates") or [], h.get("pick") or 0
    hook_text = cands[pick]["text"] if isinstance(pick, int) and 0 <= pick < len(cands) else ""
    r = assist.caption(" ".join(w["w"] for w in out_words), state["language"], hook_text,
                       goal if goal in assist.GOALS else kit.get("goal") or "trust", brandlib.context(kit),
                       kit.get("hashtags") or [], kit.get("cta") or "")
    state["captions"] = ([r["caption"]] + [c for c in state.get("captions") or [] if c != r["caption"]])[:5]
    _state_save(jid, state)
    return r

def _suggestion_cost(ops, state):
    new_specs = [o["spec"] for o in ops if o["op"] == "add_visual"]
    images, vsec = _new_generation(new_specs, state["visuals"])
    return pricing.cost(state["duration"], state["language"], False, images, vsec, revision=True)["total"]

@app.post("/api/jobs/{jid}/suggest")
def suggest(jid: str, question: str = Body("", embed=True), user=Depends(current_user)):
    """A few changes the AI would make to this reel, each ready to apply with one click. Asking is free."""
    state, _, _ = _done_reel(jid, user)
    if not llm.available():
        raise HTTPException(400, "The AI helper is not switched on for this service.")
    _ai_quota(user["id"])
    _, lines = _reel_text(jid)
    st_now = build_style(state)
    now = {k: st_now[k.split(".")[0]].get(k.split(".")[1]) for k in director.STYLE}
    r = assist.suggest(lines, state["visuals"], now, brandlib.context(state.get("brand")), (question or "").strip()[:500])
    state["suggestions"] = r["suggestions"]
    _state_save(jid, state)
    return {"reply": r["reply"], "by": r["by"],
            "suggestions": [{"n": i, "title": sg["title"], "why": sg["why"], "credits": _suggestion_cost(sg["ops"], state)}
                            for i, sg in enumerate(r["suggestions"])]}

@app.post("/api/jobs/{jid}/suggestions/{n}/apply")
def suggestion_apply(jid: str, n: int, user=Depends(current_user)):
    """Apply one saved suggestion. The operations were checked when they were suggested and are checked again here."""
    state, asr, _ = _done_reel(jid, user)
    sg = (state.get("suggestions") or [])
    if not 0 <= n < len(sg):
        raise HTTPException(404, "That suggestion is no longer available. Ask for new ideas.")
    ops, notes = director.validate(sg[n]["ops"], len(state["visuals"]))
    if not ops:
        raise HTTPException(400, "That suggestion cannot be applied to this version.")
    clean = {k: v for k, v in state.items() if k != "suggestions"}
    new_state, done = director.apply(clean, ops, asr["words"])
    nid, q = _launch_change(jid, user, clean, new_state, {"prompt": "AI suggestion: " + sg[n]["title"], "done": done,
                                                          "notes": notes, "reply": "", "by": "suggestion"})
    return {"changed": True, "id": nid, "done": done, "quote": q, "credits": store.balance(user["id"])}

# ---------- hand editor ----------
def _done_reel(jid, user):
    j = _own(jid, user)
    _alive(j)
    if j["status"] != "done" or j["user_id"] != user["id"]:
        raise HTTPException(400, "Only a finished reel of your own can be edited.")
    work = os.path.join(_rdir(jid), "work")
    with open(os.path.join(work, "asr.json"), encoding="utf-8") as f:
        asr = json.load(f)
    with open(os.path.join(work, "report.json"), encoding="utf-8") as f:
        rep = json.load(f)
    return _state_load(jid), asr, rep

def _keeps_frames(rep, fps):
    return [(round(a * fps), round(b * fps)) for a, b in rep["keeps_source_seconds"]]

@app.get("/api/jobs/{jid}/editor")
def editor_get(jid: str, user=Depends(current_user)):
    """Everything the hand editor needs: the source transcript with what was removed and why, the visuals
    placed on the source timeline, and the current style values."""
    state, asr, rep = _done_reel(jid, user)
    st = build_style(state)
    fps = st["canvas"]["fps"]
    keeps = _keeps_frames(rep, fps)
    edits = {int(k): v for k, v in (state.get("word_edits") or {}).items()}
    one_word = {f.lower(): r for f, r in (state.get("fixes") or []) if " " not in f.strip()}
    words = []
    for i, w in enumerate(asr["words"]):
        txt = edits.get(i, one_word.get(w["w"].lower().strip(".,!?"), w["w"]))
        words.append({"i": i, "w": txt, "o": w["w"], "s": round(w["s"], 3), "e": round(w["e"], 3)})
    removed = [{"from": r["from"], "to": r["to"], "reason": r["reason"], "by": "you" if r["reason"] == "removed on your request" else "ai"}
               for r in rep.get("removed", [])]
    plan_specs = rep.get("visual_plan") or []
    tz = rep.get("teaser_source_seconds")
    offset = (tz[1] - tz[0]) if tz else 0.0
    vis = []
    for i, v in enumerate(state["visuals"]):
        p = plan_specs[i] if i < len(plan_specs) else {}
        t0 = p.get("_t0")
        t0 = None if t0 is None else max(0.0, t0 - offset)
        vis.append({"type": p.get("type", v.get("type")), "layout": v.get("layout", "full"), "dur": float(v.get("dur", 2.5)),
                    "prompt": v.get("prompt"), "text": v.get("text"), "asset": v.get("asset"), "bank_shot": v.get("bank_shot"),
                    "screen": v.get("screen") or p.get("screen"), "title": v.get("title") or p.get("title"),
                    "fields": v.get("fields") or p.get("fields"),
                    "src_at": v.get("src_at", None if t0 is None else round(cuts.out_to_src(t0, keeps, fps), 3)),
                    "placed": t0 is not None, "has_file": bool(p.get("src")) and os.path.exists(p.get("src", "")),
                    "url": f"/api/jobs/{jid}/visual/{i}" if p.get("src") else None})
    return {"id": jid, "fps": fps, "source_url": f"/api/jobs/{jid}/source", "source_duration": rep["source"]["duration"],
            "output_duration": rep["output"]["duration"], "keeps": rep["keeps_source_seconds"], "words": words,
            "removed": removed, "restores": state.get("restores") or [], "visuals": vis,
            "style": {k: st[k.split(".")[0]].get(k.split(".")[1]) for k in director.STYLE},
            "language": state["language"], "pricing": pricing.table(), "teaser": tz,
            "face_zone": rep.get("face_zone"), "end_card": bool((state.get("brand") or {}).get("end_card")),
            # whether an uploaded track is set (never the path itself, which stays server-side)
            "music_track": bool(((state.get("over") or {}).get("music") or {}).get("path"))}

@app.get("/api/jobs/{jid}/source")
def source_video(jid: str, user=Depends(current_user)):
    _own(jid, user)
    p = os.path.join(_rdir(jid), "input.mp4")
    if not os.path.exists(p):
        raise HTTPException(404, "not found")
    return FileResponse(p, media_type="video/mp4")

@app.get("/api/jobs/{jid}/visual/{i}")
def visual_file(jid: str, i: int, user=Depends(current_user)):
    _own(jid, user)
    with open(os.path.join(_rdir(jid), "work", "report.json"), encoding="utf-8") as f:
        plan_specs = json.load(f).get("visual_plan") or []
    p = plan_specs[i].get("src") if 0 <= i < len(plan_specs) else None
    root = os.path.realpath(DATA)
    if not p or not os.path.realpath(p).startswith(root + os.sep) or not os.path.exists(p):
        raise HTTPException(404, "no file for this visual")       # only files inside our own data folder
    return FileResponse(p)

def _spans(v, lo, hi, n=300):
    out = []
    for x in (v if isinstance(v, list) else [])[:n]:
        if isinstance(x, (list, tuple)) and len(x) >= 2 and all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in x[:2]):
            a, b = max(lo, float(x[0])), min(hi, float(x[1]))
            if b - a >= 0.02:
                out.append([round(a, 3), round(b, 3)])
    return out

@app.post("/api/jobs/{jid}/editor")
def editor_save(jid: str, body: dict = Body(...), user=Depends(current_user)):
    """Render the reel again with the hand edits. Everything sent is checked; nothing is executed."""
    state, asr, rep = _done_reel(jid, user)
    words, sdur = asr["words"], float(rep["source"]["duration"])
    new = json.loads(json.dumps(state))
    # cuts: the user's own removals, as SOURCE spans; the words they cover are kept as a label
    user_cuts = []
    for a, b in _spans(body.get("cuts"), 0.0, sdur):
        label = " ".join(w["w"] for w in words if w["s"] < b and w["e"] > a)[:120]
        user_cuts.append([a, b, label or "part removed in the editor"])
    new["cuts"] = user_cuts
    new["restores"] = _spans(body.get("restores"), 0.0, sdur)
    we = {}
    for k, v in (body.get("word_edits") or {}).items() if isinstance(body.get("word_edits"), dict) else []:
        if str(k).isdigit() and int(k) < len(words) and isinstance(v, str) and v.strip() and v.strip() != words[int(k)]["w"]:
            we[str(int(k))] = v.strip()[:40]
    new["word_edits"] = we
    vis = []
    for v in (body.get("visuals") if isinstance(body.get("visuals"), list) else [])[:30]:
        if not isinstance(v, dict) or v.get("type") not in ("image", "video", "card", "screen"):
            continue
        at = v.get("src_at")
        if not isinstance(at, (int, float)) or isinstance(at, bool):
            continue
        sp = {"type": v["type"], "src_at": round(min(max(float(at), 0.0), sdur), 3),
              "dur": round(min(max(float(v.get("dur", 2.5)) if isinstance(v.get("dur"), (int, float)) else 2.5, 0.8), 8.0), 2)}
        if v["type"] == "card":
            t = director._text(60)(v.get("text"))
            if not t:
                continue
            sp["text"] = t
        elif v["type"] == "screen":
            from .screens import TEMPLATES
            if v.get("screen") not in TEMPLATES:
                continue
            sp.update(screen=v["screen"], title=director._text(60)(v.get("title")) or "",
                      fields=autovis._clean_fields(v.get("fields")),
                      layout=v.get("layout") if v.get("layout") in ("full", "split") else "full")
        else:
            sp["layout"] = v.get("layout") if v.get("layout") in ("full", "split") else "full"
            if isinstance(v.get("asset"), int) and not isinstance(v.get("asset"), bool):
                sp["asset"] = v["asset"]
            elif v["type"] == "video" and isinstance(v.get("bank_shot"), str) and v["bank_shot"]:
                bs = store.bank_shot_get(user["id"], v["bank_shot"])
                if bs and bs["status"] == "accepted" and bs["path"] and os.path.exists(bs["path"]):
                    sp["bank_shot"] = v["bank_shot"]
            p = director._text(300)(v.get("prompt"))
            if p and "bank_shot" not in sp:
                sp["prompt"] = p
            if "asset" not in sp and "bank_shot" not in sp and "prompt" not in sp:
                continue
        vis.append(sp)
    new["visuals"] = vis
    changed_style = []
    for path, val in (body.get("style") or {}).items() if isinstance(body.get("style"), dict) else []:
        if path in director.STYLE:
            ok = director.STYLE[path](val)
            if ok is not None or (path == "captions.box" and val is None):
                sec, key = path.split(".")
                new["over"].setdefault(sec, {})[key] = ok
                changed_style.append(path)
    if new["over"].get("banner", {}).get("text"):
        new["over"]["banner"]["enabled"] = new["over"]["banner"].get("enabled", True)
    done = []
    if user_cuts != state.get("cuts"): done.append(f"{len(user_cuts)} part(s) cut by hand")
    if new["restores"] != (state.get("restores") or []): done.append(f"{len(new['restores'])} removed part(s) put back")
    if we != (state.get("word_edits") or {}): done.append(f"{len(we)} caption word(s) corrected")
    if vis != state["visuals"]: done.append(f"visuals updated ({len(vis)} in the reel)")
    if changed_style: done.append("caption and style settings updated")
    if not done:
        return JSONResponse({"changed": False, "reply": "Nothing changed since the last render."}, 200)
    nid, q = _launch_change(jid, user, state, new, {"prompt": "", "done": done, "notes": [], "reply": "", "by": "editor"})
    return {"changed": True, "id": nid, "done": done, "quote": q, "credits": store.balance(user["id"])}

# ---------- music: your own track, independent of the voice ----------
# Kept per account (like the brand kit), not inside one job's folder: a later edit of a reel re-uses the same
# uploaded track, and the track must still be there even after the reel that first used it expires and is removed.
def _music_dir(uid):
    d = os.path.join(DATA, "music", str(uid))
    os.makedirs(d, exist_ok=True)
    return d

@app.post("/api/jobs/{jid}/music")
def job_music_upload(jid: str, track: UploadFile = File(...), start: float = Form(0.0), level_db: float = Form(-24.0),
                     fade_in: float = Form(0.0), fade_out: float = Form(0.8), duck: str = Form("1"),
                     user=Depends(current_user)):
    """Uploads your own track, replacing any music already on this reel, and renders a new version with it."""
    state, asr, rep = _done_reel(jid, user)
    d = _music_dir(user["id"])
    tmp = os.path.join(d, f"upload-{uuid.uuid4().hex[:8]}")
    try:
        _save(track, tmp)
        try:
            test = media.load_audio(tmp, sr=8000)
        except Exception:
            raise HTTPException(400, "That doesn't look like an audio file we can read. Upload an MP3, WAV, M4A, "
                                     "or a video file with a sound track.")
        if len(test) < 8000 * 0.3:
            raise HTTPException(400, "That file has no usable sound in it.")
    except HTTPException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    # This upload never deletes whatever music file the reel's state (or anyone else's, e.g. a sibling
    # edit queued/rendering concurrently from the same base reel that hasn't made its own copy yet -- see
    # _job_music_snapshot) happens to be using right now: the only file this request itself owns outright
    # is the fresh one it just created below. An old track that's genuinely no longer referenced by anyone
    # is reclaimed later by the regular age-based clean-up sweep (same as every other asset type here),
    # never guessed safe to delete synchronously by a request that can't see every other in-flight job.
    final = os.path.join(d, f"track-{uuid.uuid4().hex[:8]}{os.path.splitext(track.filename or '')[1] or '.mp3'}")
    os.replace(tmp, final)
    new = json.loads(json.dumps(state))
    new["over"].setdefault("music", {})
    new["over"]["music"].update(path=final, bed=False, start=max(0.0, start),
                                level_db=min(max(level_db, -40.0), 6.0),
                                fade_in=min(max(fade_in, 0.0), 8.0), fade_out=min(max(fade_out, 0.0), 8.0),
                                duck=str(duck) not in ("0", "false", "off"))
    nid, q = _launch_change(jid, user, state, new, {"prompt": "", "done": ["music track replaced"], "notes": [], "reply": "", "by": "editor"})
    return {"changed": True, "id": nid, "quote": q, "credits": store.balance(user["id"])}

@app.get("/api/jobs/{jid}/music")
def job_music_file(jid: str, user=Depends(current_user)):
    """Streams the track currently on this reel back, so it can be previewed before or after rendering."""
    state, _, _ = _done_reel(jid, user)
    p = ((state.get("over") or {}).get("music") or {}).get("path")
    if not p or not os.path.exists(p):
        raise HTTPException(404, "No track is set on this reel.")
    return FileResponse(p, headers={"Cache-Control": "no-store"})

@app.delete("/api/jobs/{jid}/music")
def job_music_remove(jid: str, user=Depends(current_user)):
    """Removes whatever music is on this reel (your track, or the soft bed) and renders a new, silent-of-music version."""
    state, _, _ = _done_reel(jid, user)
    new = json.loads(json.dumps(state))
    new["over"]["music"] = {"path": None, "bed": False}
    # No file is deleted here, for the same reason as the upload route above: the track this reel's state
    # currently names may also be the exact file a sibling edit -- queued, rendering, or about to launch
    # concurrently from this same base reel -- is using or about to make its own private copy of (see
    # _job_music_snapshot), and this request has no way to know that. Letting the age-based clean-up sweep
    # reclaim it later is what makes an active render's track genuinely immutable: nothing here ever
    # second-guesses whether a file still in use is "probably" safe to remove right now.
    nid, q = _launch_change(jid, user, state, new, {"prompt": "", "done": ["music removed"], "notes": [], "reply": "", "by": "editor"})
    return {"changed": True, "id": nid, "quote": q, "credits": store.balance(user["id"])}

# ---------- export for CapCut, Premiere and other editors ----------
def _srt_time(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

def _build_export(jid, rep, state):
    d = _rdir(jid)
    out = os.path.join(d, "export.zip")
    if os.path.exists(out):
        return out
    tmp = os.path.join(d, "export_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    keeps = ([rep["teaser_source_seconds"]] if rep.get("teaser_source_seconds") else []) + rep["keeps_source_seconds"]
    vf = "".join(f"[0:v]trim=start={a}:end={b},setpts=PTS-STARTPTS[v{i}];[0:a]atrim=start={a}:end={b},asetpts=PTS-STARTPTS[a{i}];"
                 for i, (a, b) in enumerate(keeps))
    vf += "".join(f"[v{i}][a{i}]" for i in range(len(keeps))) + f"concat=n={len(keeps)}:v=1:a=1[v][a]"
    with open(os.path.join(tmp, "filter.txt"), "w") as f:
        f.write(vf)
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(d, "input.mp4"), "-filter_complex_script",
                        os.path.join(tmp, "filter.txt"), "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", render.PRESET,
                        "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
                        os.path.join(tmp, "clean_cut.mp4")], capture_output=True, text=True)
    if r.returncode != 0:
        raise HTTPException(500, "Could not prepare the clean cut video.")
    with open(os.path.join(d, "work", "report.json"), encoding="utf-8") as f:
        words = json.load(f)["words"]
    lines = []
    for n, p in enumerate(render.build_phrases(words, 6, 42), 1):
        lines.append(f"{n}\n{_srt_time(p[0]['s'])} --> {_srt_time(p[-1]['e'])}\n{' '.join(w['w'] for w in p)}\n")
    with open(os.path.join(tmp, "captions.srt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(os.path.join(tmp, "transcript.txt"), "w", encoding="utf-8") as f:
        f.write(" ".join(w["w"] for w in words) + "\n")
    rows = ["number,type,layout,start_seconds,end_seconds,description,file"]
    os.makedirs(os.path.join(tmp, "visuals"))
    for i, sp in enumerate(rep.get("visual_plan") or [], 1):
        if sp.get("_t0") is None:
            continue
        fname = ""
        if sp.get("src") and os.path.exists(sp["src"]):
            fname = f"visuals/{i:02d}{os.path.splitext(sp['src'])[1]}"
            shutil.copy(sp["src"], os.path.join(tmp, fname))
        desc = (sp.get("prompt") or sp.get("text") or (f"screen: {sp.get('screen')} {sp.get('title') or ''}".strip() if sp.get("screen")
                else "library item " + str(sp.get("asset", "")))).replace('"', "'")
        t0 = float(sp["_t0"])
        rows.append(f'{i},{sp.get("type")},{sp.get("layout", "full")},{t0:.2f},{t0 + float(sp.get("dur", 2.5)):.2f},"{desc}",{fname}')
    with open(os.path.join(tmp, "edit-list.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    with open(os.path.join(tmp, "README.txt"), "w", encoding="utf-8") as f:
        f.write("AI Director export\n\n"
                "reel.mp4        the finished reel, exactly as AI Director made it\n"
                "clean_cut.mp4   the same cuts with no captions, graphics or b-roll, in the original framing;\n"
                "                put it on the main track of your editor\n"
                "captions.srt    the captions, timed to clean_cut.mp4; import it if your editor reads .srt files\n"
                "edit-list.csv   where each picture, clip or card sits (seconds from the start)\n"
                "visuals/        the pictures and clips, numbered as in edit-list.csv\n"
                "transcript.txt  everything that is said\n"
                "EDIT-NOTES.md   what was done to the reel and the checks it passed\n")
    notes_p = os.path.join(d, "work", "EDIT-NOTES.md")
    if os.path.exists(notes_p):
        shutil.copy(notes_p, os.path.join(tmp, "EDIT-NOTES.md"))
    import zipfile
    with zipfile.ZipFile(out + ".part", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(d, "reel.mp4"), "reel.mp4", compress_type=zipfile.ZIP_STORED)
        for root, _, files in os.walk(tmp):
            for fn in files:
                if fn == "filter.txt":
                    continue
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, tmp), compress_type=zipfile.ZIP_STORED if fn.endswith((".mp4", ".webp", ".png", ".jpg")) else zipfile.ZIP_DEFLATED)
    os.replace(out + ".part", out)
    shutil.rmtree(tmp, ignore_errors=True)
    return out

@app.get("/api/jobs/{jid}/export")
def export(jid: str, user=Depends(current_user)):
    """A zip to finish the reel in another editor. Free: it is the customer's own material."""
    state, _, rep = _done_reel(jid, user)
    with EXPORT_LOCK:
        path = _build_export(jid, rep, state)
    return FileResponse(path, media_type="application/zip", filename=f"editglow-{jid[:8]}.zip")

@app.get("/api/jobs/{jid}")
def job(jid: str, user=Depends(current_user)):
    j = _own(jid, user)
    live = LIVE.get(jid, {})
    return {"id": jid, "status": j["status"], "error": j["error"], "report": j["report"],
            "log": live.get("log", []), "progress": live.get("progress"), "clone": live.get("clone"), "credits": store.balance(user["id"])}

@app.get("/api/jobs/{jid}/video")
def video(jid: str, user=Depends(current_user)):
    j = _own(jid, user)
    p = os.path.join(_rdir(jid), "reel.mp4")
    if j["status"] != "done" or not os.path.exists(p):
        raise HTTPException(404, "not ready")
    return FileResponse(p, media_type="video/mp4", filename="reel.mp4")

@app.get("/api/jobs/{jid}/notes")
def edit_notes(jid: str, user=Depends(current_user)):
    """EDIT-NOTES.md: what was done to this reel, the checks it passed, anything that could not be done."""
    j = _own(jid, user)
    p = os.path.join(_rdir(jid), "work", "EDIT-NOTES.md")
    if j["status"] != "done" or not os.path.exists(p):
        raise HTTPException(404, "not ready")
    return FileResponse(p, media_type="text/markdown; charset=utf-8", filename="EDIT-NOTES.md")

# ---------- studio: make or change one picture or clip by prompt ----------
STUDIO = ThreadPoolExecutor(max_workers=2)

def _studio(aid, uid, kind, prompt, seconds, ref, cost):
    d = os.path.join(DATA, "studio", str(uid))
    os.makedirs(d, exist_ok=True)
    try:
        from . import assets as assets_mod
        img_p, vid_p = assets_mod.providers_from_env()
        if img_p is None:
            raise RuntimeError("generation is not switched on for this site yet")
        still = img_p.image(prompt + assets_mod.STYLE_SUFFIX, os.path.join(d, f"{aid}.png"), reference=ref) \
            if (kind == "image" or not ref) else ref
        path = still if kind == "image" else vid_p.video(prompt, os.path.join(d, f"{aid}.mp4"), still, seconds=seconds)
        store.asset_set(aid, "done", path=path)
    except Exception as e:
        store.add_credits(uid, cost, "refund: generation failed", f"refund:asset:{aid}")
        print(f"studio {aid} failed: {type(e).__name__}: {e}", flush=True)       # detail for the server log only
        store.asset_set(aid, "failed", error="This one could not be made. Your credits were returned; try again or change the description.")
    finally:
        if ref and os.path.exists(ref) and kind == "image":
            os.remove(ref)

@app.post("/api/studio")
def studio_create(kind: str = Form(...), prompt: str = Form(...), seconds: int = Form(3),
                  reference: UploadFile | None = File(None), user=Depends(current_user)):
    """kind=image: a new picture, or the uploaded picture changed as the prompt says.
    kind=video: a short clip from the prompt, or the uploaded picture brought to life."""
    if not user["verified"]:
        raise HTTPException(403, "Confirm your email address first.")
    prompt = (prompt or "").strip()[:300]
    if kind not in ("image", "video") or len(prompt) < 4:
        raise HTTPException(400, "Choose picture or video and describe what you want.")
    seconds = min(max(int(seconds), 2), 8)
    t = pricing.table()
    cost = t["image"] if kind == "image" else t["video_per_second"] * seconds
    ref = None
    if reference is not None and reference.filename:
        ext = os.path.splitext(reference.filename)[1].lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp"):
            raise HTTPException(400, "The picture to change must be a PNG, JPG or WebP file.")
        os.makedirs(os.path.join(DATA, "studio", str(user["id"])), exist_ok=True)
        ref = os.path.join(DATA, "studio", str(user["id"]), f"ref-{uuid.uuid4().hex[:10]}{ext}")
        _save(reference, ref)
        if not media.is_picture(ref):
            os.remove(ref)
            raise HTTPException(400, "The picture to change must be a PNG, JPG or WebP file.")
    if not store.spend(user["id"], cost, f"studio {kind}: {prompt[:60]}", None):
        if ref:
            os.remove(ref)
        raise HTTPException(402, f"This needs {cost} credits and you have {store.balance(user['id'])}.")
    aid = store.asset_new(user["id"], kind, prompt, cost)
    STUDIO.submit(_studio, aid, user["id"], kind, prompt, seconds, ref, cost)
    return {"id": aid, "cost": cost, "credits": store.balance(user["id"])}

@app.post("/api/studio/upload")
def studio_upload(file: UploadFile = File(...), user=Depends(current_user)):
    """Bring your own picture or clip straight into the Studio library: no generation, no credits.
    Used by the editor's 'Upload Image/Clip' option, and shows up in the Studio tab too."""
    d = os.path.join(DATA, "studio", str(user["id"])); os.makedirs(d, exist_ok=True)
    ext = os.path.splitext(file.filename or "")[1].lower() or ".bin"
    tmp = os.path.join(d, f"upload-{uuid.uuid4().hex[:10]}{ext}")
    try:
        _save(file, tmp)
        if media.is_picture(tmp):
            kind = "image"
        elif media.is_video_container(tmp):
            kind = "video"
        else:
            raise HTTPException(400, "That doesn't look like a picture or a video file we can use.")
    except HTTPException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise HTTPException(400, "Could not read that file. Try a different export of it.")
    name = re.sub(r"\s+", " ", (file.filename or "upload")).strip()[:80]
    aid = store.asset_new(user["id"], kind, f"Uploaded: {name}" if name else "Uploaded file", 0)
    store.asset_set(aid, "done", path=tmp)
    return {"id": aid, "kind": kind, "credits": store.balance(user["id"])}

@app.get("/api/studio")
def studio_list(user=Depends(current_user)):
    return store.assets_for(user["id"])

@app.get("/api/studio/{aid}/file")
def studio_file(aid: int, user=Depends(current_user)):
    a = store.asset_get(aid)
    if not a or a["user_id"] != user["id"] or a["status"] != "done" or not a["path"] or not os.path.exists(a["path"]):
        raise HTTPException(404, "no such visual")
    return FileResponse(a["path"], filename=os.path.basename(a["path"]))

def _legal_ctx():
    return dict(LEGAL, keep_days=KEEP_DAYS, refund_days=REFUND_DAYS, free_credits=FREE_CREDITS, speech_service=cloud_asr.available(),
                anthropic=llm.available(), generation=E("REELFORGE_PROVIDER", "").strip(),
                paddle=bool(PADDLE["token"]), sign_in=[p["label"] for p in oauth.enabled()], email_on=mail.configured())

@app.get("/terms", response_class=HTMLResponse)
def terms_page():
    return legal.page("terms", _legal_ctx())

@app.get("/privacy", response_class=HTMLResponse)
def privacy_page():
    return legal.page("privacy", _legal_ctx())

@app.get("/refunds", response_class=HTMLResponse)
def refunds_page():
    return legal.page("refunds", _legal_ctx())

@app.get("/healthz")
def healthz():
    return {"ok": True}                                   # public: says it is up, nothing about how it is set up

@app.get("/api/admin/health")
def admin_health(user=Depends(admin_user)):
    return {"ok": True, "provider": E("REELFORGE_PROVIDER", "") or "off", "queued": POOL._work_queue.qsize(),
            "language_model": llm.available(), "speech_service": "groq" if cloud_asr.available() else "local only",
            "payments": "paddle" if (PADDLE["token"] and PADDLE["secret"] and PRICES) else "manual only",
            "email": mail.configured(), "sign_in": [p["id"] for p in oauth.enabled()]}

FONTS = {"bricolage.woff2", "figtree-400.woff2", "figtree-500.woff2", "figtree-600.woff2", "figtree-700.woff2"}

@app.get("/fonts/{name}")
def font(name: str):
    if name == "Cairo-Bold.ttf":
        return FileResponse(os.path.join(os.path.dirname(__file__), "fonts", name), media_type="font/ttf",
                            headers={"Cache-Control": "public, max-age=2592000"})
    if name not in FONTS:
        raise HTTPException(404, "not found")
    return FileResponse(os.path.join(os.path.dirname(__file__), "web", "fonts", name), media_type="font/woff2",
                        headers={"Cache-Control": "public, max-age=2592000"})

@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(os.path.dirname(__file__), "web", "index.html"), encoding="utf-8") as f:
        return f.read()


# Saved media for Create
import sys as _saved_media_sys
from .saved_media import install as _install_saved_media
_install_saved_media(_saved_media_sys.modules[__name__])


# AI Director mobile compatibility v1
from .mobile import install as _install_mobile
import sys as _mobile_sys
_install_mobile(_mobile_sys.modules[__name__])

# AI Director local Android APK v1
from .android_downloads import install as _install_editglow_android_downloads
_install_editglow_android_downloads(app)
