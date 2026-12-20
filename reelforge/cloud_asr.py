"""Speech to text through Groq's hosted Whisper large-v3: the same model the server runs locally, but many times
faster. Used for Arabic, French and automatic language detection when GROQ_API_KEY is set (deploy/secrets.env);
English keeps the local English model. Any failure here falls back to the local model, so a reel is never lost.

What leaves the server: only the audio track, as 16 kHz mono FLAC (no picture). The key goes only to Groq's address.
Whisper can invent words in long silences, so segments Groq itself marks as probably silent are dropped, and the
pipeline then fits every word to the measured speech regions.
Tested against a local stand-in for the service; check the live key with scripts/speech_check.py."""
import json, os, re, subprocess, tempfile, time, urllib.error, urllib.request, uuid
from urllib.parse import urlsplit
from . import config

URL = "https://api.groq.com/openai/v1/audio/transcriptions"
LIMIT = 24 << 20                                          # Groq's free tier accepts 25 MB per file
NAMES = {"english": "en", "arabic": "ar", "french": "fr", "spanish": "es", "german": "de", "italian": "it",
         "portuguese": "pt", "turkish": "tr", "russian": "ru", "persian": "fa", "urdu": "ur", "hindi": "hi",
         "dutch": "nl", "armenian": "hy", "hebrew": "he", "chinese": "zh", "japanese": "ja"}

class CloudASRError(RuntimeError):
    """The service could not be used this time. The caller falls back to the local model."""

def available():
    return config.has("GROQ_API_KEY") and os.environ.get("REELFORGE_CLOUD_ASR", "1") != "0"

def lang_code(v):
    v = str(v or "").strip().lower()
    return v if re.fullmatch(r"[a-z]{2}", v) else NAMES.get(v, "")

def _audio(src_path, out_dir):
    """The audio track only, small enough to send."""
    flac = os.path.join(out_dir, "speech.flac")
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src_path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "flac", flac],
                       capture_output=True)
    if r.returncode != 0 or not os.path.exists(flac):
        raise CloudASRError("could not prepare the audio")
    if os.path.getsize(flac) <= LIMIT:
        return flac, "audio/flac"
    mp3 = os.path.join(out_dir, "speech.mp3")             # very long recordings: compressed speech is still clear
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", flac, "-ac", "1", "-ar", "16000", "-b:a", "32k", mp3], capture_output=True)
    if not os.path.exists(mp3) or os.path.getsize(mp3) > LIMIT:
        raise CloudASRError("recording too long for the speech service")
    return mp3, "audio/mpeg"

def _form(fields, path, ctype):
    b = uuid.uuid4().hex
    parts = []
    for k, v in fields:
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    with open(path, "rb") as f:
        data = f.read()
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{os.path.basename(path)}"\r\n'
                 f'Content-Type: {ctype}\r\n\r\n'.encode() + data + b"\r\n")
    return b"".join(parts) + f"--{b}--\r\n".encode(), f"multipart/form-data; boundary={b}"

def transcribe(src_path, language=None, timeout=300):
    """Returns {"language": "ar", "language_raw": "Arabic", "words": [{"w", "s", "e", "chunk"}]} in source seconds.
    language: a two-letter code, or None to let Whisper decide. Raises CloudASRError on any service problem."""
    key = config.secret("GROQ_API_KEY")
    if not key:
        raise CloudASRError("no key")
    url = os.environ.get("REELFORGE_GROQ_URL", URL)
    if urlsplit(url).scheme not in ("https", "http") or not urlsplit(url).netloc:
        raise CloudASRError("bad service address")
    with tempfile.TemporaryDirectory() as tmp:
        path, ctype = _audio(src_path, tmp)
        fields = [("model", os.environ.get("REELFORGE_GROQ_MODEL", "whisper-large-v3")), ("response_format", "verbose_json"),
                  ("temperature", "0"), ("timestamp_granularities[]", "word"), ("timestamp_granularities[]", "segment")]
        if language:
            fields.append(("language", language))
        body, ct = _form(fields, path, ctype)
    out, last = None, ""
    for attempt in range(3):
        req = urllib.request.Request(url, body, {"Content-Type": ct, "Authorization": f"Bearer {key}", "User-Agent": "EditGlow/1.0"},
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                out = json.loads(r.read())
                break
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code == 429 or e.code >= 500:
                time.sleep(2 ** attempt)
                continue
            raise CloudASRError(last)                     # key refused, file refused: no point retrying
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            last = type(e).__name__
            time.sleep(2 ** attempt)
    if out is None:
        raise CloudASRError(f"no answer ({last})")
    return parse(out)

def parse(out):
    """verbose_json -> words. Words inside segments the service marks as probably silent are dropped."""
    segs = [s for s in out.get("segments") or [] if isinstance(s, dict)]
    silent = [(float(s.get("start", 0)), float(s.get("end", 0))) for s in segs
              if float(s.get("no_speech_prob", 0) or 0) > 0.6 and float(s.get("avg_logprob", 0) or 0) < -1.0]
    bounds = [(float(s.get("start", 0)), float(s.get("end", 0))) for s in segs]
    words = []
    for w in out.get("words") or []:
        if not isinstance(w, dict):
            continue
        txt = str(w.get("word", "")).strip()
        try:
            s, e = float(w["start"]), float(w["end"])
        except (KeyError, TypeError, ValueError):
            continue
        mid = (s + e) / 2
        if not re.search(r"\w", txt) or any(a <= mid <= b for a, b in silent):
            continue
        chunk = next((i for i, (a, b) in enumerate(bounds) if a <= mid <= b), None)
        words.append({"w": txt, "s": round(s, 3), "e": round(max(e, s + 0.04), 3), "chunk": chunk})
    if not words and (out.get("text") or "").strip():
        raise CloudASRError("no word timings in the answer")
    return {"language": lang_code(out.get("language")), "language_raw": str(out.get("language") or "")[:40], "words": words}
