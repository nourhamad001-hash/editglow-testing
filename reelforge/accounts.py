"""Accounts, sessions and the credit ledger (SQLite, standard library only).

Money never lives here: a payment provider collects it and tells us through a signed webhook, and
we add credits. The ledger is append-only; a user's balance is the sum of their rows, and every
payment row carries the provider's transaction id so the same payment can never be credited twice."""
import hashlib, hmac, json, os, re, secrets, sqlite3, threading, time

_LOCK = threading.Lock()
_EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$")
SESSION_DAYS = 30

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, salt BLOB NOT NULL,
  pw_hash BLOB NOT NULL, is_admin INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL,
  email_verified INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS sessions(token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS ledger(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, delta INTEGER NOT NULL,
  reason TEXT NOT NULL, ref TEXT UNIQUE, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, user_id INTEGER NOT NULL, status TEXT NOT NULL, created REAL NOT NULL,
  error TEXT, report TEXT);
CREATE TABLE IF NOT EXISTS identities(provider TEXT NOT NULL, sub TEXT NOT NULL, user_id INTEGER NOT NULL, PRIMARY KEY(provider, sub));
CREATE TABLE IF NOT EXISTS tokens(token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL, kind TEXT NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS oauth_states(state TEXT PRIMARY KEY, provider TEXT NOT NULL, nonce TEXT NOT NULL, verifier TEXT NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS subscriptions(sub_id TEXT PRIMARY KEY, user_id INTEGER NOT NULL, price_id TEXT, status TEXT NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS assets(id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, kind TEXT NOT NULL, prompt TEXT NOT NULL,
  path TEXT, status TEXT NOT NULL, error TEXT, credits INTEGER NOT NULL DEFAULT 0, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS deleted_emails(hash TEXT PRIMARY KEY, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS payments(txn TEXT PRIMARY KEY, user_id INTEGER NOT NULL, credits INTEGER NOT NULL, total INTEGER,
  currency TEXT, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS brands(user_id INTEGER PRIMARY KEY, data TEXT NOT NULL, logo TEXT, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS bank_locations(id TEXT PRIMARY KEY, user_id INTEGER NOT NULL, name TEXT NOT NULL,
  plan TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS bank_shots(id TEXT PRIMARY KEY, location_id TEXT NOT NULL, user_id INTEGER NOT NULL,
  stage TEXT NOT NULL, framing TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'empty', path TEXT, report TEXT,
  updated REAL NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS bank_shots_loc_sf ON bank_shots(location_id, stage, framing);
CREATE INDEX IF NOT EXISTS bank_locations_user ON bank_locations(user_id);
CREATE INDEX IF NOT EXISTS bank_shots_user ON bank_shots(user_id);
CREATE INDEX IF NOT EXISTS ledger_user ON ledger(user_id);
CREATE INDEX IF NOT EXISTS jobs_user ON jobs(user_id);
CREATE TABLE IF NOT EXISTS carousel_collections(id TEXT PRIMARY KEY, user_id INTEGER NOT NULL, name TEXT NOT NULL,
  created REAL NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS carousel_photos(id TEXT PRIMARY KEY, collection_id TEXT NOT NULL, user_id INTEGER NOT NULL,
  path TEXT NOT NULL, ord INTEGER NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS carousels(id TEXT PRIMARY KEY, user_id INTEGER NOT NULL, name TEXT NOT NULL,
  slides TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS carousel_collections_user ON carousel_collections(user_id);
CREATE INDEX IF NOT EXISTS carousel_photos_user ON carousel_photos(user_id);
CREATE INDEX IF NOT EXISTS carousel_photos_coll ON carousel_photos(collection_id, ord);
CREATE INDEX IF NOT EXISTS carousels_user ON carousels(user_id);
CREATE TABLE IF NOT EXISTS pairings(token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires REAL NOT NULL, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS pairings_user ON pairings(user_id);
CREATE TABLE IF NOT EXISTS splitscreens(id TEXT PRIMARY KEY, user_id INTEGER NOT NULL, name TEXT NOT NULL,
  state TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'idle', error TEXT, created REAL NOT NULL, updated REAL NOT NULL);
CREATE INDEX IF NOT EXISTS splitscreens_user ON splitscreens(user_id);
"""

class Store:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(users)")}
        if "deleted" not in cols:                         # databases made before account deletion existed
            self.db.execute("ALTER TABLE users ADD COLUMN deleted REAL")
        self._fails = {}                                  # login throttling, in memory

    def q(self, sql, args=()):
        with _LOCK:
            return self.db.execute(sql, args).fetchall()

    # ---- users ----
    @staticmethod
    def _hash(password, salt):
        return hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)

    def create_user(self, email, password, verified=False, admin=False):
        """password=None makes an account that can only sign in through Google/Microsoft (or after a reset)."""
        email = (email or "").strip().lower()
        if not _EMAIL.match(email):
            raise ValueError("That does not look like an email address.")
        if password is not None and len(password) < 10:
            raise ValueError("Use a password of at least 10 characters.")
        salt = secrets.token_bytes(16)
        pw = self._hash(password, salt) if password is not None else b""
        try:
            with _LOCK:
                cur = self.db.execute("INSERT INTO users(email, salt, pw_hash, is_admin, created, email_verified) VALUES(?,?,?,?,?,?)",
                                      (email, salt, pw, int(admin), time.time(), int(verified)))
                return cur.lastrowid
        except sqlite3.IntegrityError:
            raise ValueError("An account with this email already exists.")

    def user(self, uid):
        r = self.q("SELECT id, email, is_admin, email_verified FROM users WHERE id=?", (uid,))
        return {"id": r[0][0], "email": r[0][1], "is_admin": bool(r[0][2]), "verified": bool(r[0][3])} if r else None

    def mark_verified(self, uid, free_credits=0, make_admin=False):
        """Inbox control proven (link clicked or provider vouched). Welcome credits are given once, here."""
        self.q("UPDATE users SET email_verified=1, is_admin=MAX(is_admin, ?) WHERE id=?", (int(make_admin), uid))
        r = self.q("SELECT email FROM users WHERE id=?", (uid,))
        if r and self.q("SELECT 1 FROM deleted_emails WHERE hash=?", (_email_hash(r[0][0]),)):
            free_credits = 0                              # welcome credits once per address, even after deleting an account
        if free_credits:
            self.add_credits(uid, free_credits, "welcome credits", f"welcome:{uid}")

    def set_password(self, uid, password):
        if len(password or "") < 10:
            raise ValueError("Use a password of at least 10 characters.")
        salt = secrets.token_bytes(16)
        self.q("UPDATE users SET salt=?, pw_hash=? WHERE id=?", (salt, self._hash(password, salt), uid))
        self.q("DELETE FROM sessions WHERE user_id=?", (uid,))            # every device signs in again
        self.q("DELETE FROM tokens WHERE user_id=? AND kind='reset'", (uid,))

    def clear_password(self, uid):
        self.q("UPDATE users SET pw_hash=? WHERE id=?", (b"", uid))
        self.q("DELETE FROM sessions WHERE user_id=?", (uid,))

    # ---- one-time links (verify email, reset password) ----
    def make_token(self, uid, kind, ttl):
        self.q("DELETE FROM tokens WHERE user_id=? AND kind=?", (uid, kind))
        t = secrets.token_urlsafe(32)
        self.q("INSERT INTO tokens VALUES(?,?,?,?)", (hashlib.sha256(t.encode()).hexdigest(), uid, kind, time.time() + ttl))
        return t

    def use_token(self, token, kind):
        h = hashlib.sha256((token or "").encode()).hexdigest()
        with _LOCK:
            r = self.db.execute("SELECT user_id FROM tokens WHERE token_hash=? AND kind=? AND expires>?", (h, kind, time.time())).fetchone()
            if r:
                self.db.execute("DELETE FROM tokens WHERE token_hash=?", (h,))
        return r[0] if r else None

    # ---- Connect Phone: a short-lived link that lets a phone upload straight into the Bank, no sign-in ----
    def pairing_create(self, uid, ttl):
        """One pairing link active per account at a time: making a new one retires the last (if a phone is
        mid-upload on the old one, it starts seeing 'this link has expired' -- the desktop side is in sole
        control of which link is live). Only the hash is kept, exactly like a session cookie."""
        self.q("DELETE FROM pairings WHERE user_id=?", (uid,))
        t = secrets.token_urlsafe(24)
        now = time.time()
        self.q("INSERT INTO pairings(token_hash, user_id, expires, created) VALUES(?,?,?,?)",
              (hashlib.sha256(t.encode()).hexdigest(), uid, now + ttl, now))
        return t, now + ttl

    def pairing_active(self, uid):
        r = self.q("SELECT expires FROM pairings WHERE user_id=? AND expires>?", (uid, time.time()))
        return r[0][0] if r else None

    def pairing_user(self, token):
        h = hashlib.sha256((token or "").encode()).hexdigest()
        r = self.q("SELECT user_id, expires FROM pairings WHERE token_hash=?", (h,))
        return r[0][0] if r and r[0][1] > time.time() else None

    def pairing_revoke(self, uid):
        self.q("DELETE FROM pairings WHERE user_id=?", (uid,))

    # ---- Google / Microsoft ----
    def oauth_state_new(self, provider, state, nonce, verifier):
        self.q("DELETE FROM oauth_states WHERE expires<?", (time.time(),))
        self.q("INSERT INTO oauth_states VALUES(?,?,?,?,?)", (state, provider, nonce, verifier, time.time() + 600))

    def oauth_state_take(self, provider, state):
        with _LOCK:
            r = self.db.execute("SELECT nonce, verifier FROM oauth_states WHERE state=? AND provider=? AND expires>?",
                                (state or "", provider, time.time())).fetchone()
            self.db.execute("DELETE FROM oauth_states WHERE state=?", (state or "",))
        return r

    def set_admin(self, uid):
        self.q("UPDATE users SET is_admin=1 WHERE id=? AND deleted IS NULL", (uid,))

    # ---- brand profile: one per account ----
    def brand_get(self, uid):
        r = self.q("SELECT data, logo FROM brands WHERE user_id=?", (uid,))
        if not r:
            return None
        try:
            data = json.loads(r[0][0])
        except ValueError:
            data = {}
        return {"data": data, "logo": r[0][1]}

    def brand_set(self, uid, data=None, logo=False):
        """data: the checked profile fields (None keeps them). logo: a file path, None to remove it, False to keep it."""
        cur = self.brand_get(uid) or {"data": {}, "logo": None}
        new_data = cur["data"] if data is None else data
        new_logo = cur["logo"] if logo is False else logo
        self.q("INSERT INTO brands(user_id, data, logo, updated) VALUES(?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET "
               "data=excluded.data, logo=excluded.logo, updated=excluded.updated",
               (uid, json.dumps(new_data, ensure_ascii=False), new_logo, time.time()))

    # ---- B-roll Bank: locations (places) and their nine shots ----
    def bank_location_create(self, uid, loc_id, name, plan, shots):
        """plan: the validated {stage: {framing: {action, camera, duration, lighting}}} dict.
        shots: the flat list of (stage, framing) pairs the plan covers, each starting out empty."""
        now = time.time()
        with _LOCK:
            self.db.execute("INSERT INTO bank_locations(id, user_id, name, plan, created, updated) VALUES(?,?,?,?,?,?)",
                            (loc_id, uid, name, json.dumps(plan, ensure_ascii=False), now, now))
            for stage, framing in shots:
                sid = f"{loc_id}:{stage}:{framing}"
                self.db.execute("INSERT INTO bank_shots(id, location_id, user_id, stage, framing, status, updated) "
                                "VALUES(?,?,?,?,?, 'empty', ?)", (sid, loc_id, uid, stage, framing, now))

    def bank_location_get(self, uid, loc_id):
        r = self.q("SELECT id, name, plan, created, updated FROM bank_locations WHERE id=? AND user_id=?", (loc_id, uid))
        if not r:
            return None
        return {"id": r[0][0], "name": r[0][1], "plan": json.loads(r[0][2]), "created": r[0][3], "updated": r[0][4]}

    def bank_locations_for(self, uid):
        rows = self.q("SELECT id, name, plan, created, updated FROM bank_locations WHERE user_id=? ORDER BY created", (uid,))
        return [{"id": r[0], "name": r[1], "plan": json.loads(r[2]), "created": r[3], "updated": r[4]} for r in rows]

    def bank_location_rename(self, uid, loc_id, name):
        self.q("UPDATE bank_locations SET name=?, updated=? WHERE id=? AND user_id=?", (name, time.time(), loc_id, uid))

    def bank_location_delete(self, uid, loc_id):
        """Returns the shot rows (with their file paths) deleted, so the caller can remove the files too."""
        rows = self.bank_shots_for(uid, location_id=loc_id)
        with _LOCK:
            self.db.execute("DELETE FROM bank_shots WHERE location_id=? AND user_id=?", (loc_id, uid))
            self.db.execute("DELETE FROM bank_locations WHERE id=? AND user_id=?", (loc_id, uid))
        return rows

    def bank_shot_get(self, uid, sid):
        r = self.q("SELECT id, location_id, stage, framing, status, path, report, updated FROM bank_shots "
                   "WHERE id=? AND user_id=?", (sid, uid))
        if not r:
            return None
        r = r[0]
        return {"id": r[0], "location_id": r[1], "stage": r[2], "framing": r[3], "status": r[4], "path": r[5],
                "report": json.loads(r[6]) if r[6] else None, "updated": r[7]}

    def bank_shot_set(self, uid, sid, status, path=None, report=None):
        self.q("UPDATE bank_shots SET status=?, path=COALESCE(?, path), report=?, updated=? WHERE id=? AND user_id=?",
              (status, path, json.dumps(report, ensure_ascii=False) if report is not None else None, time.time(), sid, uid))
        self.q("UPDATE bank_locations SET updated=? WHERE id=(SELECT location_id FROM bank_shots WHERE id=?)",
              (time.time(), sid))

    def bank_shot_clear(self, uid, sid):
        self.q("UPDATE bank_shots SET status='empty', path=NULL, report=NULL, updated=? WHERE id=? AND user_id=?",
              (time.time(), sid, uid))

    def bank_shots_for(self, uid, location_id=None, stage=None, framing=None, status=None):
        sql = ("SELECT bs.id, bs.location_id, bl.name, bs.stage, bs.framing, bs.status, bs.path, bs.report, bs.updated "
               "FROM bank_shots bs JOIN bank_locations bl ON bl.id = bs.location_id WHERE bs.user_id=?")
        args = [uid]
        for col, val in (("bs.location_id", location_id), ("bs.stage", stage), ("bs.framing", framing), ("bs.status", status)):
            if val:
                sql += f" AND {col}=?"
                args.append(val)
        sql += " ORDER BY bl.created, bs.stage, bs.framing"
        return [{"id": r[0], "location_id": r[1], "location_name": r[2], "stage": r[3], "framing": r[4], "status": r[5],
                "path": r[6], "report": json.loads(r[7]) if r[7] else None, "updated": r[8]} for r in self.q(sql, args)]

    # ---- Carousel Bank: named photo collections, and the carousels built from them ----
    def carousel_collection_create(self, uid, cid, name):
        now = time.time()
        self.q("INSERT INTO carousel_collections(id, user_id, name, created, updated) VALUES(?,?,?,?,?)", (cid, uid, name, now, now))
        return self.carousel_collection_get(uid, cid)

    def carousel_collection_get(self, uid, cid):
        r = self.q("SELECT id, name, created, updated FROM carousel_collections WHERE id=? AND user_id=?", (cid, uid))
        return {"id": r[0][0], "name": r[0][1], "created": r[0][2], "updated": r[0][3]} if r else None

    def carousel_collections_for(self, uid):
        rows = self.q("SELECT cc.id, cc.name, cc.created, cc.updated, "
                      "(SELECT COUNT(*) FROM carousel_photos cp WHERE cp.collection_id = cc.id) "
                      "FROM carousel_collections cc WHERE cc.user_id=? ORDER BY cc.created", (uid,))
        return [{"id": r[0], "name": r[1], "created": r[2], "updated": r[3], "photo_count": r[4]} for r in rows]

    def carousel_collection_rename(self, uid, cid, name):
        self.q("UPDATE carousel_collections SET name=?, updated=? WHERE id=? AND user_id=?", (name, time.time(), cid, uid))

    def carousel_collection_delete(self, uid, cid):
        """Removes the collection and its photo rows, returning the photo file paths for disk cleanup."""
        photos = self.carousel_photos_for(uid, cid)
        with _LOCK:
            self.db.execute("DELETE FROM carousel_photos WHERE collection_id=? AND user_id=?", (cid, uid))
            self.db.execute("DELETE FROM carousel_collections WHERE id=? AND user_id=?", (cid, uid))
        return [p["path"] for p in photos]

    def carousel_photo_add(self, uid, cid, pid, path):
        r = self.q("SELECT COALESCE(MAX(ord), -1) FROM carousel_photos WHERE collection_id=?", (cid,))
        self.q("INSERT INTO carousel_photos(id, collection_id, user_id, path, ord, created) VALUES(?,?,?,?,?,?)",
              (pid, cid, uid, path, r[0][0] + 1, time.time()))
        self.q("UPDATE carousel_collections SET updated=? WHERE id=?", (time.time(), cid))

    def carousel_photo_get(self, uid, pid):
        r = self.q("SELECT id, collection_id, path, ord, created FROM carousel_photos WHERE id=? AND user_id=?", (pid, uid))
        return {"id": r[0][0], "collection_id": r[0][1], "path": r[0][2], "ord": r[0][3], "created": r[0][4]} if r else None

    def carousel_photo_remove(self, uid, pid):
        """Returns the file path to delete from disk, or None if there was no such photo (of this account's)."""
        p = self.carousel_photo_get(uid, pid)
        if not p:
            return None
        self.q("DELETE FROM carousel_photos WHERE id=? AND user_id=?", (pid, uid))
        return p["path"]

    def carousel_photos_for(self, uid, cid):
        rows = self.q("SELECT id, path, ord, created FROM carousel_photos WHERE collection_id=? AND user_id=? ORDER BY ord", (cid, uid))
        return [{"id": r[0], "path": r[1], "ord": r[2], "created": r[3]} for r in rows]

    def carousel_photo_reorder(self, uid, cid, ordered_ids):
        """Only ids that are actually this account's photos in this collection are touched; the rest are ignored."""
        owned = {p["id"] for p in self.carousel_photos_for(uid, cid)}
        with _LOCK:
            for i, pid in enumerate(ordered_ids):
                if pid in owned:
                    self.db.execute("UPDATE carousel_photos SET ord=? WHERE id=? AND user_id=?", (i, pid, uid))

    def carousel_create(self, uid, cid, name):
        now = time.time()
        self.q("INSERT INTO carousels(id, user_id, name, slides, created, updated) VALUES(?,?,?,?,?,?)", (cid, uid, name, "[]", now, now))
        return self.carousel_get(uid, cid)

    def carousel_get(self, uid, cid):
        r = self.q("SELECT id, name, slides, created, updated FROM carousels WHERE id=? AND user_id=?", (cid, uid))
        return {"id": r[0][0], "name": r[0][1], "slides": json.loads(r[0][2]), "created": r[0][3], "updated": r[0][4]} if r else None

    def carousels_for(self, uid):
        rows = self.q("SELECT id, name, slides, created, updated FROM carousels WHERE user_id=? ORDER BY created", (uid,))
        return [{"id": r[0], "name": r[1], "slide_count": len(json.loads(r[2])), "created": r[3], "updated": r[4]} for r in rows]

    def carousel_save(self, uid, cid, name=None, slides=None):
        if name is not None:
            self.q("UPDATE carousels SET name=?, updated=? WHERE id=? AND user_id=?", (name, time.time(), cid, uid))
        if slides is not None:
            self.q("UPDATE carousels SET slides=?, updated=? WHERE id=? AND user_id=?", (json.dumps(slides), time.time(), cid, uid))
        return self.carousel_get(uid, cid)

    def carousel_delete(self, uid, cid):
        self.q("DELETE FROM carousels WHERE id=? AND user_id=?", (cid, uid))

    # ---- Split Screen projects: two clips, text, music; rendered to one MP4 ----
    def splitscreen_create(self, uid, sid, name):
        now = time.time()
        # "pairs": [] is the multi-pair sequence (Add Pair/Remove Pair/reordering); the single top/bottom/
        # swap/duration fields above them are the original single-pair format, kept exactly as they were
        # for backward compatibility -- a project only ever uses one or the other (see api.py's render
        # route), and an empty "pairs" list means "still the original single-pair workflow".
        state = json.dumps({"top": None, "bottom": None, "swap": False, "text": "", "duration": None, "music": {}, "pairs": []})
        self.q("INSERT INTO splitscreens(id, user_id, name, state, status, created, updated) VALUES(?,?,?,?,?,?,?)",
              (sid, uid, name, state, "idle", now, now))
        return self.splitscreen_get(uid, sid)

    def splitscreen_get(self, uid, sid):
        r = self.q("SELECT id, name, state, status, error, created, updated FROM splitscreens WHERE id=? AND user_id=?", (sid, uid))
        if not r:
            return None
        i, name, state, status, error, created, updated = r[0]
        return {"id": i, "name": name, "state": json.loads(state), "status": status, "error": error, "created": created, "updated": updated}

    def splitscreens_for(self, uid):
        rows = self.q("SELECT id, name, status, created, updated FROM splitscreens WHERE user_id=? ORDER BY created", (uid,))
        return [{"id": r[0], "name": r[1], "status": r[2], "created": r[3], "updated": r[4]} for r in rows]

    def splitscreen_save(self, uid, sid, name=None, state=None):
        """Refuses to touch state while a render is queued/rendering (the caller should already have
        checked this and returned 409, but the guard lives here too so no other code path can slip
        past it and silently reset a project mid-render back to idle)."""
        if name is not None:
            self.q("UPDATE splitscreens SET name=?, updated=? WHERE id=? AND user_id=?", (name, time.time(), sid, uid))
        if state is not None:
            self.q("UPDATE splitscreens SET state=?, status='idle', error=NULL, updated=? "
                  "WHERE id=? AND user_id=? AND status NOT IN ('queued','rendering')",
                  (json.dumps(state), time.time(), sid, uid))
        return self.splitscreen_get(uid, sid)

    def splitscreen_status(self, uid, sid, status, error=None):
        self.q("UPDATE splitscreens SET status=?, error=?, updated=? WHERE id=? AND user_id=?", (status, error, time.time(), sid, uid))

    def splitscreen_try_queue(self, uid, sid):
        """Atomically claim the single render slot for this project (idle/done/failed -> queued) AND
        capture the project's state exactly as it stood at that instant -- one lock-held critical
        section, not a win-then-separately-read-state two-step a racing upload/removal could land in
        between. Every other write to this table (splitscreen_save, and so the music upload/removal
        routes) goes through self.q(), which takes this same module-level _LOCK, so nothing else can
        run between the UPDATE below and the SELECT that follows it: the state this returns is
        provably the exact version in effect the instant this call won the race, not a snapshot read a
        few instructions later that a concurrent write could already have mutated out from under it.

        Returns (True, state_dict) if this call won the race and the project is now queued; (False,
        None) if another request had already queued or started a render (the caller should answer 409).
        A single guarded UPDATE, not a read-then-write, so two simultaneous requests can't both win --
        only one UPDATE can match the WHERE clause before the other sees status='queued'."""
        with _LOCK:
            cur = self.db.execute(
                "UPDATE splitscreens SET status='queued', error=NULL, updated=? "
                "WHERE id=? AND user_id=? AND status NOT IN ('queued','rendering')",
                (time.time(), sid, uid))
            if cur.rowcount == 0:
                return False, None
            row = self.db.execute("SELECT state FROM splitscreens WHERE id=? AND user_id=?", (sid, uid)).fetchone()
            return True, (json.loads(row[0]) if row else {})

    def splitscreen_delete(self, uid, sid):
        self.q("DELETE FROM splitscreens WHERE id=? AND user_id=?", (sid, uid))

    def oauth_login(self, provider, sub, email, email_verified, free_credits=0, admin_email=""):
        """Find or create the account for this provider identity. Returns user id.
        admin_email: one address, or several separated by commas."""
        r = self.q("SELECT user_id FROM identities WHERE provider=? AND sub=?", (provider, sub))
        if r:
            return r[0][0]
        if not email_verified:
            raise ValueError("That account's email address is not verified with the provider.")
        is_owner = email in {a.strip().lower() for a in (admin_email or "").split(",") if a.strip()}
        existing = self.q("SELECT id, email_verified FROM users WHERE email=?", (email,))
        if existing:
            uid, was_verified = existing[0]
            if not was_verified:
                # Someone registered this address with a password but never proved they own it.
                # The provider now vouches for the real owner: drop that password and its sessions.
                self.clear_password(uid)
                self.mark_verified(uid, free_credits, is_owner)
        else:
            uid = self.create_user(email, None, verified=False)
            self.mark_verified(uid, free_credits, is_owner)
        self.q("INSERT INTO identities VALUES(?,?,?)", (provider, sub, uid))
        return uid

    # ---- subscriptions ----
    def sub_set(self, sub_id, uid, price_id, status):
        self.q("INSERT INTO subscriptions VALUES(?,?,?,?,?) ON CONFLICT(sub_id) DO UPDATE SET "
               "price_id=COALESCE(excluded.price_id, price_id), status=excluded.status, updated=excluded.updated",
               (sub_id, uid, price_id, status, time.time()))

    # ---- payments (kept so a refund can take back the right number of credits) ----
    def payment_record(self, txn, uid, credits, total, currency):
        self.q("INSERT OR IGNORE INTO payments VALUES(?,?,?,?,?,?)", (txn, uid, int(credits), total, currency, time.time()))

    def payment_get(self, txn):
        r = self.q("SELECT user_id, credits, total, currency FROM payments WHERE txn=?", (txn or "",))
        if r:
            return dict(zip(("user_id", "credits", "total", "currency"), r[0]))
        r = self.q("SELECT user_id, delta FROM ledger WHERE ref=?", (f"paddle:{txn}",))   # paid before this table existed
        return {"user_id": r[0][0], "credits": r[0][1], "total": None, "currency": None} if r else None

    def sub_user(self, sub_id):
        r = self.q("SELECT user_id FROM subscriptions WHERE sub_id=?", (sub_id or "",))
        return r[0][0] if r else None

    def sub_for(self, uid):
        r = self.q("SELECT sub_id, price_id, status FROM subscriptions WHERE user_id=? ORDER BY updated DESC LIMIT 1", (uid,))
        return {"id": r[0][0], "price_id": r[0][1], "status": r[0][2]} if r else None

    def check_login(self, email, password, ip=""):
        email = (email or "").strip().lower()
        key, now = (email, ip), time.time()
        n, until = self._fails.get(key, (0, 0))
        if until > now:
            raise PermissionError("Too many attempts. Try again in a few minutes.")
        row = self.q("SELECT id, salt, pw_hash FROM users WHERE email=?", (email,))
        salt = row[0][1] if row else b"0" * 16            # hash anyway so timing does not reveal who exists
        ok = bool(row and row[0][2]) and hmac.compare_digest(self._hash(password or "", salt), row[0][2])
        if not (row and row[0][2]):
            self._hash(password or "", salt)                 # same work either way
        if not ok:
            n += 1
            self._fails[key] = (0, now + 600) if n >= 5 else (n, 0)
            raise ValueError("Wrong email or password.")
        self._fails.pop(key, None)
        return row[0][0]

    def new_session(self, uid):
        token = secrets.token_urlsafe(32)
        self.q("INSERT INTO sessions VALUES(?,?,?)", (hashlib.sha256(token.encode()).hexdigest(), uid,
                                                      time.time() + SESSION_DAYS * 86400))
        return token

    def user_for(self, token):
        if not token:
            return None
        r = self.q("SELECT u.id, u.email, u.is_admin, u.email_verified FROM sessions s JOIN users u ON u.id=s.user_id "
                   "WHERE s.token_hash=? AND s.expires>?", (hashlib.sha256(token.encode()).hexdigest(), time.time()))
        return {"id": r[0][0], "email": r[0][1], "is_admin": bool(r[0][2]), "verified": bool(r[0][3])} if r else None

    def end_session(self, token):
        if token:
            self.q("DELETE FROM sessions WHERE token_hash=?", (hashlib.sha256(token.encode()).hexdigest(),))

    def user_by_email(self, email):
        r = self.q("SELECT id FROM users WHERE email=?", ((email or "").strip().lower(),))
        return r[0][0] if r else None

    # ---- credits ----
    def balance(self, uid):
        return self.q("SELECT COALESCE(SUM(delta),0) FROM ledger WHERE user_id=?", (uid,))[0][0]

    def add_credits(self, uid, delta, reason, ref=None):
        """Returns False if this ref was already recorded (duplicate webhook, double click)."""
        try:
            self.q("INSERT INTO ledger(user_id, delta, reason, ref, created) VALUES(?,?,?,?,?)",
                   (uid, int(delta), reason, ref, time.time()))
            return True
        except sqlite3.IntegrityError:
            return False

    def spend(self, uid, amount, reason, ref):
        """Atomic: take credits only if the balance covers them."""
        with _LOCK:
            bal = self.db.execute("SELECT COALESCE(SUM(delta),0) FROM ledger WHERE user_id=?", (uid,)).fetchone()[0]
            if bal < amount:
                return False
            self.db.execute("INSERT INTO ledger(user_id, delta, reason, ref, created) VALUES(?,?,?,?,?)",
                            (uid, -int(amount), reason, ref, time.time()))
            return True

    def history(self, uid, limit=30):
        return [{"delta": d, "reason": r, "at": c} for d, r, c in
                self.q("SELECT delta, reason, created FROM ledger WHERE user_id=? ORDER BY id DESC LIMIT ?", (uid, limit))]

    # ---- jobs ----
    def job_new(self, jid, uid):
        self.q("INSERT INTO jobs(id, user_id, status, created) VALUES(?,?,?,?)", (jid, uid, "queued", time.time()))

    def job_set(self, jid, status, error=None, report=None):
        self.q("UPDATE jobs SET status=?, error=?, report=COALESCE(?, report) WHERE id=?",
               (status, error, json.dumps(report, ensure_ascii=False) if report is not None else None, jid))

    def job_get(self, jid):
        r = self.q("SELECT id, user_id, status, error, report, created FROM jobs WHERE id=?", (jid,))
        if not r:
            return None
        return {"id": r[0][0], "user_id": r[0][1], "status": r[0][2], "error": r[0][3],
                "report": json.loads(r[0][4]) if r[0][4] else None, "created": r[0][5]}

    def jobs_for(self, uid, limit=20):
        return [{"id": i, "status": s, "created": c} for i, s, c in
                self.q("SELECT id, status, created FROM jobs WHERE user_id=? AND status NOT IN ('expired','deleted') "
                       "ORDER BY created DESC LIMIT ?", (uid, limit))]

    # ---- studio library (pictures and clips a user generated) ----
    def asset_new(self, uid, kind, prompt, credits):
        with _LOCK:
            return self.db.execute("INSERT INTO assets(user_id, kind, prompt, status, credits, created) VALUES(?,?,?,?,?,?)",
                                   (uid, kind, prompt, "working", credits, time.time())).lastrowid

    def asset_set(self, aid, status, path=None, error=None):
        self.q("UPDATE assets SET status=?, path=COALESCE(?, path), error=? WHERE id=?", (status, path, error, aid))

    def asset_get(self, aid):
        r = self.q("SELECT id, user_id, kind, prompt, path, status, error, credits, created FROM assets WHERE id=?", (aid,))
        return dict(zip(("id", "user_id", "kind", "prompt", "path", "status", "error", "credits", "created"), r[0])) if r else None

    def assets_for(self, uid, limit=40):
        return [dict(zip(("id", "kind", "prompt", "status", "error", "created"), r)) for r in
                self.q("SELECT id, kind, prompt, status, error, created FROM assets WHERE user_id=? AND status NOT IN ('expired','deleted') "
                       "ORDER BY id DESC LIMIT ?", (uid, limit))]

    # ---- deleting an account ----
    def delete_user(self, uid):
        """Removes what identifies the person and returns the reel ids whose folders the caller must delete.
        Kept on purpose: ledger rows (payments and credits are accounting records) and bare job and asset rows
        stripped of content, under an anonymous placeholder address. A one-way hash of the old address is kept
        so the welcome credits are not given twice."""
        r = self.q("SELECT email FROM users WHERE id=? AND deleted IS NULL", (uid,))
        if not r:
            return None
        jobs = [j for (j,) in self.q("SELECT id FROM jobs WHERE user_id=?", (uid,))]
        with _LOCK:
            db = self.db
            db.execute("BEGIN")
            try:
                db.execute("INSERT OR IGNORE INTO deleted_emails VALUES(?,?)", (_email_hash(r[0][0]), time.time()))
                db.execute("UPDATE users SET email=?, salt=?, pw_hash=?, is_admin=0, email_verified=0, deleted=? WHERE id=?",
                           (f"deleted-{uid}@deleted.invalid", secrets.token_bytes(16), b"", time.time(), uid))
                for t in ("sessions", "tokens", "identities", "brands", "bank_shots", "bank_locations",
                         "carousel_photos", "carousel_collections", "carousels", "pairings", "splitscreens"):
                    db.execute(f"DELETE FROM {t} WHERE user_id=?", (uid,))
                for jid in jobs:
                    db.execute("UPDATE jobs SET status='deleted', error=NULL, report=? WHERE id=?", (_slim(self._report(jid)), jid))
                db.execute("UPDATE assets SET status='deleted', prompt='', path=NULL, error=NULL WHERE user_id=?", (uid,))
                db.execute("COMMIT")
            except Exception:
                db.execute("ROLLBACK")
                raise
        return jobs

    def _report(self, jid):
        r = self.db.execute("SELECT report FROM jobs WHERE id=?", (jid,)).fetchone()
        return json.loads(r[0]) if r and r[0] else None

    # ---- keeping the disk small: old reels and pictures are removed after a while ----
    def busy(self):
        return self.q("SELECT COUNT(*) FROM jobs WHERE status NOT IN ('done','failed','reference_blocked','interrupted','expired','deleted')")[0][0] \
            + self.q("SELECT COUNT(*) FROM assets WHERE status='working'")[0][0]

    def expire_before(self, cutoff):
        """Marks finished reels and library items made before cutoff as expired. Returns (reel ids, asset file paths)
        for the caller to delete from disk. The content is dropped from the rows; the cost figures stay."""
        jobs = [j for (j,) in self.q("SELECT id FROM jobs WHERE created<? AND status IN ('done','failed','reference_blocked','interrupted')", (cutoff,))]
        files = [p for (p,) in self.q("SELECT path FROM assets WHERE created<? AND status IN ('done','failed') AND path IS NOT NULL", (cutoff,))]
        with _LOCK:
            for jid in jobs:
                self.db.execute("UPDATE jobs SET status='expired', report=? WHERE id=?", (_slim(self._report(jid)), jid))
            self.db.execute("UPDATE assets SET status='expired', path=NULL WHERE created<? AND status IN ('done','failed')", (cutoff,))
            now = time.time()
            for t in ("sessions", "tokens", "oauth_states"):
                self.db.execute(f"DELETE FROM {t} WHERE expires<?", (now,))
        return jobs, files

    def interrupt_unfinished(self):
        """Called at start-up: edits that were running when the server stopped are closed and refunded."""
        out = self.q("SELECT id, user_id FROM jobs WHERE status NOT IN ('done','failed','reference_blocked','interrupted','expired','deleted')")
        for jid, uid in out:
            self.job_set(jid, "interrupted", "the server restarted during this edit; the credit was returned")
            self.add_credits(uid, self.q("SELECT COALESCE(-SUM(delta),0) FROM ledger WHERE ref=?", (f"job:{jid}",))[0][0],
                             "refund: edit interrupted", f"refund:{jid}")
        for aid, uid, cr in self.q("SELECT id, user_id, credits FROM assets WHERE status='working'"):
            self.asset_set(aid, "failed", error="the server restarted; the credits were returned")
            self.add_credits(uid, cr, "refund: generation interrupted", f"refund:asset:{aid}")
        for sid, uid in self.q("SELECT id, user_id FROM splitscreens WHERE status IN ('queued','rendering')"):
            self.splitscreen_status(uid, sid, "failed", error="The service restarted while this was rendering. Render it again.")
        return len(out)

def _email_hash(email):
    return hashlib.sha256(("editglow-deleted:" + (email or "").strip().lower()).encode()).hexdigest()

def _slim(rep):
    """What stays of a reel's report once its files are gone: money and generation figures, no words or prompts."""
    if not rep:
        return None
    keep = ("credits_charged", "credits_quoted", "charge_lines", "generation", "style_matched", "render_seconds")
    out = {k: rep[k] for k in keep if k in rep}
    if isinstance(rep.get("source"), dict):
        out["source_seconds"] = rep["source"].get("duration")
    if isinstance(rep.get("output"), dict):
        out["output_seconds"] = rep["output"].get("duration")
    return json.dumps(out, ensure_ascii=False)

def paddle_signature_ok(header, raw_body, secret, tolerance=5, now=None):
    """Paddle-Signature: ts=<unix>;h1=<hex>. Signed payload is '<ts>:<raw body>', HMAC-SHA256 with the
    notification destination's secret. Compared in constant time; old timestamps are refused (replay)."""
    try:
        parts = dict(p.split("=", 1) for p in (header or "").split(";"))
        ts, h1 = parts["ts"], parts["h1"]
        if abs((now or time.time()) - int(ts)) > tolerance:
            return False
        want = hmac.new(secret.encode(), ts.encode() + b":" + raw_body, hashlib.sha256).hexdigest()
        return hmac.compare_digest(want, h1)
    except Exception:
        return False
