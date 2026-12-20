"""Bounded Groq Whisper requests. Standard library; never logs credentials.
No retries and no local-model fallback: a failed request may still be billed.
"""
from __future__ import annotations
import io
import json
import math
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from dataclasses import dataclass, field
import numpy as np
from .config import settings

ENDPOINT = 'https://api.groq.com/openai/v1/audio/transcriptions'

class GroqUnavailable(RuntimeError):
    pass

@dataclass
class GroqBudget:
    """Shared by all attempts in one in-memory filming session."""
    calls: int = 0
    blocked_until: float = 0.0
    disabled_reason: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def check(self):
        with self._lock:
            self._check_unlocked()

    def _check_unlocked(self):
        if self.disabled_reason:
            raise GroqUnavailable(self.disabled_reason)
        if time.monotonic() < self.blocked_until:
            raise GroqUnavailable('Groq requests temporarily paused after an error; recording continues.')
        limit = settings.groq_max_calls_per_session
        if limit < 1 or self.calls >= limit:
            raise GroqUnavailable('Groq transcription call limit reached for this session. Use manual recording controls.')

    def reserve(self):
        with self._lock:
            self._check_unlocked()
            self.calls += 1  # reserve before sending; unknown failures can still cost money

    def pause(self, seconds):
        with self._lock:
            self.blocked_until = max(self.blocked_until, time.monotonic() + seconds)

    def disable(self, reason):
        with self._lock:
            self.disabled_reason = reason


def _wav_bytes(pcm):
    pcm = np.asarray(pcm, dtype=np.float32)
    if pcm.ndim != 1 or pcm.size < 1600 or pcm.size > 14 * 16000:
        raise GroqUnavailable('Groq audio window must be mono and between 0.1 and 14 seconds.')
    if not np.isfinite(pcm).all():
        raise GroqUnavailable('Audio contains invalid samples; no Groq request sent.')
    raw = (np.clip(pcm, -1, 1) * 32767).astype('<i2').tobytes()
    out = io.BytesIO()
    with wave.open(out, 'wb') as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000); f.writeframes(raw)
    return out.getvalue()


def _multipart(audio, language, prompt):
    boundary = 'filming-' + uuid.uuid4().hex
    fields = {'model': settings.groq_model, 'response_format': 'verbose_json', 'temperature': '0'}
    if language: fields['language'] = language
    if prompt: fields['prompt'] = prompt
    chunks = []
    for name, value in fields.items():
        chunks += [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode(), str(value).encode('utf-8'), b'\r\n']
    chunks += [f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode(), audio, f'\r\n--{boundary}--\r\n'.encode()]
    return b''.join(chunks), boundary


def transcribe_pcm(pcm, budget: GroqBudget, language=None, prompt=None):
    """Blocking request; caller must run in an executor. Fixed HTTPS endpoint."""
    if not settings.groq_api_key or not settings.groq_api_key.strip():
        raise GroqUnavailable('GROQ_API_KEY is missing. Add your replacement key to the local .env and restart.')
    if settings.groq_model != 'whisper-large-v3':
        raise GroqUnavailable('This integration requires GROQ_MODEL=whisper-large-v3.')
    budget.check()
    body, boundary = _multipart(_wav_bytes(pcm), language, prompt)
    budget.reserve()
    request = urllib.request.Request(ENDPOINT, data=body, method='POST', headers={
        'Authorization': 'Bearer ' + settings.groq_api_key.strip(),
        'User-Agent': 'GroqWhisperCheck/2.0',
        'Content-Type': 'multipart/form-data; boundary=' + boundary,
    })
    try:
        with urllib.request.urlopen(request, timeout=max(1, settings.groq_timeout_s)) as response:
            raw = response.read(1_000_001)
        if len(raw) > 1_000_000:
            raise GroqUnavailable('Groq response exceeded the allowed size.')
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get('segments'), list):
            raise GroqUnavailable('Groq returned an unexpected transcription response.')
        parts=[]
        for seg in data['segments']:
            if not isinstance(seg, dict) or not isinstance(seg.get('text'), str):
                continue
            try:
                scores=[float(seg.get('avg_logprob', -99)), float(seg.get('no_speech_prob', 1)), float(seg.get('compression_ratio', 99))]
            except (TypeError, ValueError):
                continue
            if (all(math.isfinite(v) for v in scores) and scores[0] >= -1.2
                    and scores[1] < .6 and scores[2] <= 2.4 and any(c.isalpha() for c in seg['text'])):
                parts.append(seg['text'].strip())
        detected=data.get('language')
        return ' '.join(parts), detected if isinstance(detected,str) else language, bool(parts)
    except urllib.error.HTTPError as exc:
        # Never expose response bodies, headers, request repr, or raw exceptions.
        if exc.code in (401,403):
            message=f'Groq denied access (HTTP {exc.code}). Check the replacement GROQ_API_KEY and model access, then restart.'
            budget.disable(message)
        elif exc.code==429:
            try: delay=float(exc.headers.get('Retry-After','30'))
            except (TypeError,ValueError): delay=30
            if not math.isfinite(delay): delay=30
            budget.pause(max(1,min(300,delay)))
            message='Groq rate limit reached (HTTP 429). Requests are temporarily paused; recording continues.'
        else:
            budget.pause(5)
            message=f'Groq transcription failed (HTTP {exc.code}). No automatic retry or local fallback was made.'
        exc.close()
        raise GroqUnavailable(message) from None
    except GroqUnavailable:
        budget.pause(5)
        raise
    except Exception:
        budget.pause(5)
        raise GroqUnavailable('Groq transcription request failed or returned invalid data. Check your connection. No automatic retry or local fallback was made.') from None
