"""Sign in with Google or Microsoft (OpenID Connect, authorization-code flow with PKCE).

The ID token is read from the provider's token endpoint over TLS in a direct server-to-server call,
which OpenID Connect Core (3.1.3.7) accepts in place of checking the token's signature. Issuer,
audience, expiry and nonce are still checked. Accounts are keyed on the provider's stable user id
('sub'), never on the email alone.
Microsoft is limited to personal accounts (Hotmail, Outlook, Live): work-account email claims are
not guaranteed to be verified, so they are not accepted for linking."""
import base64, hashlib, json, os, secrets, time, urllib.parse, urllib.request

MS_CONSUMER_ISS = "https://login.microsoftonline.com/9188040d-6c67-4c5b-b112-36a304b66dad/v2.0"
PROVIDERS = {
    "google": {"label": "Google", "auth": "https://accounts.google.com/o/oauth2/v2/auth",
               "token": "https://oauth2.googleapis.com/token", "iss": ("https://accounts.google.com", "accounts.google.com"),
               "scope": "openid email", "id": "GOOGLE_CLIENT_ID", "secret": "GOOGLE_CLIENT_SECRET"},
    "microsoft": {"label": "Microsoft", "auth": "https://login.microsoftonline.com/consumers/oauth2/v2.0/authorize",
                  "token": "https://login.microsoftonline.com/consumers/oauth2/v2.0/token", "iss": (MS_CONSUMER_ISS,),
                  "scope": "openid email profile", "id": "MICROSOFT_CLIENT_ID", "secret": "MICROSOFT_CLIENT_SECRET"},
}

def conf(name):
    p = PROVIDERS.get(name)
    from . import config
    if not p or not (os.environ.get(p["id"]) and config.secret(p["secret"])):
        return None
    c = dict(p, client_id=os.environ[p["id"]], client_secret=config.secret(p["secret"]))
    up = name.upper()                                     # endpoint overrides exist for the test double only
    c["auth"] = os.environ.get(f"{up}_AUTH_URL", c["auth"]); c["token"] = os.environ.get(f"{up}_TOKEN_URL", c["token"])
    if os.environ.get(f"{up}_ISSUER"):
        c["iss"] = (os.environ[f"{up}_ISSUER"],)
    return c

def enabled():
    return [{"id": n, "label": PROVIDERS[n]["label"]} for n in PROVIDERS if conf(n)]

def begin(name, redirect_uri):
    """Returns (authorize_url, state, nonce, verifier)."""
    c = conf(name)
    state, nonce, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(24), secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    q = {"client_id": c["client_id"], "response_type": "code", "redirect_uri": redirect_uri, "scope": c["scope"],
         "state": state, "nonce": nonce, "code_challenge": challenge, "code_challenge_method": "S256", "prompt": "select_account"}
    return c["auth"] + "?" + urllib.parse.urlencode(q), state, nonce, verifier

def finish(name, code, redirect_uri, nonce, verifier):
    """Exchange the code and return {"sub", "email", "email_verified"}; raises ValueError on any failed check."""
    c = conf(name)
    body = urllib.parse.urlencode({"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri,
                                   "client_id": c["client_id"], "client_secret": c["client_secret"],
                                   "code_verifier": verifier}).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(c["token"], body, {"Content-Type": "application/x-www-form-urlencoded"}),
                                    timeout=20) as r:
            tok = json.load(r)
    except Exception as e:
        raise ValueError(f"sign-in could not be completed with {c['label']}") from e
    try:
        part = tok["id_token"].split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except Exception as e:
        raise ValueError("sign-in response was not understood") from e
    aud = claims.get("aud")
    if claims.get("iss") not in c["iss"] or (aud != c["client_id"] and c["client_id"] not in (aud if isinstance(aud, list) else [])):
        raise ValueError("sign-in response came from an unexpected source")
    if float(claims.get("exp", 0)) < time.time() or claims.get("nonce") != nonce:
        raise ValueError("sign-in response expired or did not match this browser")
    email = (claims.get("email") or "").strip().lower()
    # Google states email_verified. Microsoft personal accounts own their address; work accounts are excluded by issuer.
    verified = bool(claims.get("email_verified")) if name == "google" else True
    if not claims.get("sub") or "@" not in email:
        raise ValueError(f"{c['label']} did not share an email address")
    return {"sub": str(claims["sub"]), "email": email, "email_verified": verified}
