"""Higgsfield provider: paid image and video generation through api.higgsfield.ai.

Contract (from docs.higgsfield.ai, read 5 Oct 2026):
  auth      Authorization: Key <KEY_ID>:<KEY_SECRET>           (server-side only)
  submit    POST https://api.higgsfield.ai/<model path>  -> {status, request_id, status_url, cancel_url}
  poll      GET status_url until completed | failed | nsfw | canceled
  result    images: [{url}]  or  video: {url}
  upload    POST /files/generate-upload-url {content_type} -> {public_url, upload_url, upload_headers}, then PUT
Models used: Soul standard (text to image) and Wan 2.7 (image to video).

Credentials come from the environment, never from code or the browser:
  HF_API_KEY_ID + HF_API_KEY_SECRET   or   HF_KEY="id:secret"
Every call spends account balance, so a per-process budget caps the number of generations.
Tested against a local mock of this contract; NOT yet run against the live service."""
from urllib.parse import urlsplit
import json, mimetypes, os, random, threading, time, urllib.error, urllib.request, uuid

class HiggsfieldError(RuntimeError):
    pass

class Higgsfield:
    parallel_ok = True                                    # several requests at once are fine; the budget below is shared safely
    IMAGE_PATH = "/higgsfield-ai/soul/standard"
    VIDEO_PATH = "/wan/v2.7/image-to-video"

    def __init__(self, key_id=None, key_secret=None, base=None, timeout=600, budget=None):
        if not (key_id and key_secret):
            from . import config
            if ":" in (config.secret("HF_KEY") or ""):
                key_id, key_secret = config.secret("HF_KEY").split(":", 1)
            else:
                key_id, key_secret = config.secret("HF_API_KEY_ID"), config.secret("HF_API_KEY_SECRET")
        if not (key_id and key_secret):
            raise HiggsfieldError("Higgsfield credentials missing: set HF_API_KEY_ID and HF_API_KEY_SECRET")
        self.auth = f"Key {key_id}:{key_secret}"
        self.base = (base or os.environ.get("HIGGSFIELD_BASE") or "https://api.higgsfield.ai").rstrip("/")
        self.timeout = timeout
        self.budget = int(budget if budget is not None else os.environ.get("REELFORGE_MAX_GENERATIONS", "8"))
        self.spent = 0
        self.usage = {"images": 0, "video_seconds": 0, "usd": 0.0, "usd_known": True}
        self._remote = {}                                 # local file -> URL Higgsfield can read
        self.lock = threading.Lock()

    # ---- HTTP ----
    def _req(self, method, url, body=None, headers=None, auth=True, raw=False):
        h = dict(headers or {})
        if auth and urlsplit(url).netloc == urlsplit(self.base).netloc:     # the key never goes to another host
            h["Authorization"] = self.auth
        data = body if raw else (json.dumps(body).encode() if body is not None else None)
        if data is not None and not raw:
            h["Content-Type"] = "application/json"
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, data, h, method=method), timeout=60) as r:
                    out = r.read()
                    return out if raw else (json.loads(out) if out else {})
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:300]
                if e.code in (401, 403):
                    raise HiggsfieldError("Higgsfield rejected the API key (check key id and secret)") from e
                if e.code == 402 or "balance" in detail.lower() or "credit" in detail.lower():
                    raise HiggsfieldError("Higgsfield balance is too low for this request: top up the account") from e
                if e.code == 429 or e.code >= 500:
                    time.sleep(2 ** attempt + random.random())
                    continue
                raise HiggsfieldError(f"Higgsfield error {e.code}: {detail}") from e
            except urllib.error.URLError:
                time.sleep(2 ** attempt + random.random())
        raise HiggsfieldError("Higgsfield did not respond after 4 attempts")

    def _estimate(self, path, payload):
        """Ask Higgsfield what this request costs (POST /estimate/<model path>). Best effort: the owner's
        cost report uses it; customer prices never depend on it."""
        try:
            r = self._req("POST", self.base + "/estimate" + path, payload)
            with self.lock:
                self.usage["usd"] += float(str(r.get("usd", "0")).lstrip("$"))
        except Exception:
            with self.lock:
                self.usage["usd_known"] = False

    def _run(self, path, payload):
        with self.lock:                                   # take a slot before asking, so parallel requests never pass the budget
            if self.spent >= self.budget:
                raise HiggsfieldError(f"generation budget reached ({self.budget} per run): raise REELFORGE_MAX_GENERATIONS to allow more")
            self.spent += 1
        try:
            self._estimate(path, payload)
            job = self._req("POST", self.base + path, payload, {"Idempotency-Key": str(uuid.uuid4())})
        except Exception:
            with self.lock:
                self.spent -= 1                           # never submitted: the slot is free again
            raise
        url = job.get("status_url") or f"{self.base}/requests/{job['request_id']}/status"
        if urlsplit(url).netloc != urlsplit(self.base).netloc:               # a status address elsewhere is not followed
            url = f"{self.base}/requests/{job['request_id']}/status"
        delay, t0 = 2.0, time.time()
        while True:
            st = job.get("status")
            if st == "completed":
                return job
            if st in ("failed", "nsfw", "canceled"):
                raise HiggsfieldError(f"Higgsfield request ended as {st}: {job.get('error') or 'no reason given'} (not charged)")
            if time.time() - t0 > self.timeout:
                raise HiggsfieldError("Higgsfield request timed out while waiting")
            time.sleep(delay + random.random() * 0.3)
            delay = min(delay * 1.5, 10.0)
            job = self._req("GET", url)

    def _download(self, url, out_path):
        req = urllib.request.Request(url, headers={"User-Agent": "reelforge"})
        with urllib.request.urlopen(req, timeout=120) as r, open(out_path, "wb") as f:
            f.write(r.read())
        return out_path

    def upload(self, path):
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        slot = self._req("POST", self.base + "/files/generate-upload-url", {"content_type": ctype})
        with open(path, "rb") as f:                       # the presigned URL must NOT receive our credentials
            self._req("PUT", slot["upload_url"], f.read(), dict(slot.get("upload_headers") or {}), auth=False, raw=True)
        return slot["public_url"]

    # ---- provider interface used by assets.resolve ----
    def image(self, prompt, out_path, reference=None, **kw):
        """reference: a local picture to change according to the prompt (sent as image_reference_url)."""
        payload = {"prompt": prompt, "aspect_ratio": "9:16", "resolution": "1080p", "enhance_prompt": False, "batch_size": 1}
        if reference:
            payload["image_reference_url"] = self._remote.get(os.path.abspath(reference)) or self.upload(reference)
        job = self._run(self.IMAGE_PATH, payload)
        url = job["images"][0]["url"]
        ext = os.path.splitext(url.split("?")[0])[1].lower()
        out_path = os.path.splitext(out_path)[0] + (ext if ext in (".png", ".jpg", ".jpeg", ".webp") else ".png")
        self._download(url, out_path)
        with self.lock:
            self._remote[os.path.abspath(out_path)] = url # reuse for image-to-video without re-uploading
            self.usage["images"] += 1
        return out_path

    def video(self, prompt, out_path, image_path, seconds=3.0):
        image_url = self._remote.get(os.path.abspath(image_path)) or self.upload(image_path)
        job = self._run(self.VIDEO_PATH, {"image_url": image_url, "prompt": prompt + ", smooth cinematic camera motion",
                                          "duration": int(min(max(round(seconds), 2), 15)), "resolution": "720p"})
        out = self._download(job["video"]["url"], out_path)
        with self.lock:
            self.usage["video_seconds"] += int(min(max(round(seconds), 2), 15))
        return out
