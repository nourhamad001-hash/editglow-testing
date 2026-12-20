"""
Background speech transcription using faster-whisper.

Audio arrives from the browser as short, possibly-overlapping WebM/Opus
chunks. Each chunk is decoded to 16kHz mono PCM with ffmpeg (a subprocess,
so it never blocks the event loop for long) and transcribed in a worker
thread, since faster-whisper is CPU-bound and must not stall recording or
the websocket loop.

Language: configurable via WHISPER_LANGUAGE ("auto" lets faster-whisper
detect Arabic vs English per chunk; set "ar" or "en" to force one and skip
detection). This requires a *multilingual* model (not a "*.en" one) -- see
config.py and .env.example. WHISPER_MODEL_PATH can point at an
already-downloaded local model directory to avoid any network access at
runtime; see scripts/download_whisper_model.py and README.md.
"""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

import numpy as np

from .config import settings
from .groq_asr import GroqBudget, GroqUnavailable, transcribe_pcm

logger = logging.getLogger("filming_assistant.transcription")

_model = None
_model_lock = asyncio.Lock()


class TranscriptionUnavailable(RuntimeError):
    pass


async def get_model():
    """Lazily load the faster-whisper model once per process. Prefers a
    local model directory (WHISPER_MODEL_PATH) when set, so a machine with
    a pre-downloaded model never needs network access at runtime."""
    global _model
    if os.environ.get("REELFORGE_CLOUD_ASR_ONLY", "0") == "1":
        raise TranscriptionUnavailable("Local speech models are disabled on this instance. Set ASR_PROVIDER=groq.")
    if _model is not None:
        return _model
    async with _model_lock:
        if _model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:  # pragma: no cover
                raise TranscriptionUnavailable(
                    "faster-whisper is not installed"
                ) from exc
            loop = asyncio.get_event_loop()

            model_ref = settings.whisper_model_path or settings.whisper_model_size

            def _load():
                kwargs = dict(
                    device=settings.whisper_device,
                    compute_type=settings.whisper_compute_type,
                )
                if settings.whisper_cpu_threads > 0:
                    kwargs["cpu_threads"] = settings.whisper_cpu_threads
                return WhisperModel(model_ref, **kwargs)

            try:
                _model = await loop.run_in_executor(None, _load)
            except Exception as exc:
                raise TranscriptionUnavailable(str(exc)) from exc
    return _model


def reset_model_cache():
    """Test/ops hook: force the next get_model() call to reload (e.g. after
    changing WHISPER_MODEL_PATH at runtime in a test)."""
    global _model
    _model = None


def _decode_to_pcm(raw_bytes: bytes) -> np.ndarray:
    """Decode an arbitrary (webm/opus, ogg, etc.) audio chunk to float32 PCM
    at 16kHz mono using ffmpeg. Raises RuntimeError on failure.

    Cross-platform note: a NamedTemporaryFile that is still open cannot be
    reopened by another process on Windows (unlike POSIX, where that's
    fine). We therefore close our handle before invoking ffmpeg and clean
    the file up ourselves afterwards, rather than relying on the
    context-manager's delete-on-close (which would delete it before ffmpeg
    could open it, or fail to open at all while we still hold it open).
    """
    if isinstance(raw_bytes, np.ndarray):
        return raw_bytes
    fd, path = tempfile.mkstemp(suffix=".webm")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw_bytes)
        # File handle is now fully closed; safe to hand `path` to ffmpeg on
        # every platform, including Windows.
        cmd = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-i", path,
            "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=20)
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(
                f"ffmpeg decode failed: {proc.stderr.decode(errors='ignore')[:300]}"
            )
        pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        return pcm
    finally:
        try:
            os.remove(path)
        except OSError:
            pass  # best-effort cleanup; a leftover temp file is harmless


@dataclass
class TranscriptSegment:
    text: str
    start_ts: float
    end_ts: float
    chunk_index: int
    language: str | None = None
    reliable: bool = True


@dataclass
class TranscriptState:
    """Accumulates transcript segments for one recording attempt,
    deduplicating overlapping text between consecutive chunks (chunks are
    recorded with a deliberate overlap so words at the boundary aren't
    lost). Create a fresh instance per attempt (see session.py) so dedup
    state from a retried/previous attempt never leaks into the next."""

    language: str | None = field(default=None, kw_only=True)
    allow_prompt: bool = field(default=True, kw_only=True)
    groq_budget: GroqBudget = field(default_factory=GroqBudget, repr=False, compare=False, kw_only=True)
    segments: list[TranscriptSegment] = field(default_factory=list)
    _last_text_tail: str = ""
    _chunk_index: int = 0
    _last_chunk_end_ts: float | None = None
    silence_streak: int = 0
    failure_streak: int = 0
    # Re-decode the current short audio window, rather than concatenating
    # mutually inconsistent recognitions of isolated two-second fragments.
    _context_pcm: np.ndarray | None = field(default=None, repr=False, compare=False)
    _context_start: float = 0.0
    _context_end: float = 0.0
    _context_replace_from: int = 0
    _context_prefix: str = ""

    def audio_window(self, pcm, start, end):
        if self._context_pcm is not None and end <= self._context_end:
            return None
        duration = (end - self._context_start) if self._context_pcm is not None else 0
        if (self._context_pcm is None or start > self._context_end + .2
                or start < self._context_start or duration > 12):
            self._context_pcm = pcm.copy()
            self._context_start = start
            self._context_replace_from = len(self.segments)
            self._context_prefix = self._last_text_tail if start < (self._last_chunk_end_ts or start) else ""
        else:
            if end <= self._context_end:
                return None  # late or duplicate audio packet
            trim = max(0, round((self._context_end - start) * 16000))
            gap = max(0, round((start - self._context_end) * 16000))
            self._context_pcm = np.concatenate((self._context_pcm,
                np.zeros(gap, dtype=np.float32), pcm[min(trim, len(pcm)):]))
        self._context_end = end
        return self._context_pcm, self._context_start, end

    def replace_window(self, text, start, end, language, reliable):
        self._chunk_index += 1
        self._last_chunk_end_ts = end
        if not text.strip():
            self.silence_streak += 1
            return None  # uncertain re-decode must not erase previously trusted text
        self.silence_streak = 0
        deduped = _dedupe_overlap(self._context_prefix, text.strip())
        self._last_text_tail = text.strip()
        # The latest decode owns this window; replace it, never append a
        # second version of the same words. Earlier finalized windows stay.
        del self.segments[self._context_replace_from:]
        if not deduped:
            return None
        seg = TranscriptSegment(deduped, start, end, self._chunk_index, language, reliable)
        self.segments.append(seg)
        return seg

    def full_text(self) -> str:
        return " ".join(s.text for s in self.segments).strip()

    def recent_text(self, since_ts: float) -> str:
        return " ".join(s.text for s in self.segments if s.end_ts >= since_ts).strip()

    def reset(self):
        """Clear everything, including dedup/streak state -- use between
        recording attempts instead of only clearing `segments`."""
        self.segments.clear()
        self._last_text_tail = ""
        self._chunk_index = 0
        self._last_chunk_end_ts = None
        self.silence_streak = 0
        self.failure_streak = 0
        self._context_pcm = None
        self._context_start = self._context_end = 0.0
        self._context_replace_from = 0
        self._context_prefix = ""

    def add(
        self, text: str, start_ts: float, end_ts: float, language: str | None = None, reliable: bool = True
    ) -> TranscriptSegment | None:
        text = text.strip()
        self._chunk_index += 1
        overlaps = self._last_chunk_end_ts is not None and start_ts < self._last_chunk_end_ts - 0.001
        self._last_chunk_end_ts = end_ts
        if not text:
            self.silence_streak += 1
            return None
        self.silence_streak = 0
        deduped = _dedupe_overlap(self._last_text_tail, text) if overlaps else text
        self._last_text_tail = text
        if not deduped:
            return None
        seg = TranscriptSegment(
            text=deduped, start_ts=start_ts, end_ts=end_ts,
            chunk_index=self._chunk_index, language=language, reliable=reliable,
        )
        self.segments.append(seg)
        return seg


def _dedupe_overlap(prev_tail: str, new_text: str, max_words: int = 8) -> str:
    """Because consecutive audio chunks overlap, naive concatenation repeats
    a few trailing words. Trim the longest prefix of `new_text` that matches
    a suffix of `prev_tail`."""
    if not prev_tail:
        return new_text
    prev_words = prev_tail.split()
    new_words = new_text.split()
    max_k = min(max_words, len(prev_words), len(new_words))
    def normalized(words):
        return ["".join(c for c in w.casefold() if c.isalnum()) for w in words]
    for k in range(max_k, 0, -1):
        if normalized(prev_words[-k:]) == normalized(new_words[:k]):
            return " ".join(new_words[k:])
    return new_text


async def transcribe_chunk(
    raw_bytes: bytes, start_ts: float, end_ts: float, state: TranscriptState
) -> TranscriptSegment | None:
    """Decode + transcribe one audio chunk off the event loop. Returns the
    new (deduplicated) segment, or None for silence/no new words. Raises
    TranscriptionUnavailable if the model can't be used at all -- callers
    should report this without stopping the session.

    Live sessions set the spoken language on their transcript state.
    Other callers continue to use the configured default.
    """
    language = state.language or settings.whisper_language
    prompt = settings.whisper_initial_prompt if state.allow_prompt and language == settings.whisper_language else None
    if settings.asr_provider == "groq":
        return await _transcribe_groq(raw_bytes, start_ts, end_ts, state, language, prompt)
    if settings.asr_provider != "local":
        raise TranscriptionUnavailable("ASR_PROVIDER must be local or groq; no automatic fallback was made.")
    loop = asyncio.get_event_loop()
    try:
        model = await get_model()
        if language in ("ar", "fr") and not getattr(getattr(model, "model", None), "is_multilingual", True):
            raise TranscriptionUnavailable(
                "Arabic and French require a multilingual Whisper model. Check WHISPER_MODEL_PATH."
            )
    except TranscriptionUnavailable:
        state.failure_streak += 1
        raise

    try:
        pcm = await loop.run_in_executor(None, _decode_to_pcm, raw_bytes)
    except Exception as exc:
        state.failure_streak += 1
        logger.warning("audio decode failed: %s", exc)
        return None

    if pcm.size < 1600:  # less than ~0.1s of audio, not worth transcribing
        state.silence_streak += 1
        return None

    window = state.audio_window(pcm, start_ts, end_ts)
    if window is None:
        return None
    pcm, window_start, window_end = window

    def _run():
        t0 = time.monotonic()
        segments, info = model.transcribe(
            pcm, language=language, task="transcribe", vad_filter=True,
            vad_parameters=dict(threshold=0.5, min_speech_duration_ms=80,
                                min_silence_duration_ms=250, speech_pad_ms=200),
            beam_size=max(1, settings.whisper_beam_size),
            initial_prompt=prompt,
            # One decoding pass per short live chunk; default temperature
            # fallback can repeat inference six times on uncertain speech.
            temperature=0.0, best_of=1, condition_on_previous_text=False,
            max_new_tokens=max(64, min(256, int(pcm.size / 16000.0 * 24))),
        )
        parts = list(segments)
        parts = [seg for seg in parts if (
            getattr(seg, "avg_logprob", 0.0) >= -1.2
            and getattr(seg, "no_speech_prob", 0.0) < 0.6
            and getattr(seg, "compression_ratio", 0.0) <= 2.4
            and any(c.isalpha() for c in seg.text))]
        text = " ".join(seg.text for seg in parts)
        reliable = bool(parts) and any(
            getattr(seg, "avg_logprob", 0.0) >= -1.2
            and getattr(seg, "no_speech_prob", 0.0) < 0.6
            and any(c.isalpha() for c in seg.text)
            for seg in parts
        )
        elapsed = time.monotonic() - t0
        detected_lang = getattr(info, "language", None) or language
        return text, detected_lang, elapsed, reliable

    try:
        text, detected_lang, elapsed, reliable = await loop.run_in_executor(None, _run)
        audio_duration = pcm.size / 16000.0
        if elapsed > audio_duration:
            logger.warning(
                "transcription slower than real time: %.2fs audio took %.2fs to process "
                "(consider a smaller WHISPER_MODEL_SIZE or more AUDIO_CHUNK_SECONDS slack)",
                audio_duration, elapsed,
            )
    except Exception as exc:
        state.failure_streak += 1
        logger.warning("transcription failed: %s", exc)
        return None

    state.failure_streak = 0
    return state.replace_window(text, window_start, window_end, detected_lang, reliable)


async def _transcribe_groq(raw, start, end, state, language, prompt):
    """Reuse the attempt's rolling audio window and transcript replacement.
    The session's budget is shared across retries/steps. No local weights loaded.
    """
    loop = asyncio.get_running_loop()
    try:
        state.groq_budget.check()
        pcm = await loop.run_in_executor(None, _decode_to_pcm, raw)
        if pcm.size < 1600:
            state.silence_streak += 1
            return None
        window = state.audio_window(pcm, start, end)
        if window is None:
            return None
        pcm, window_start, window_end = window
        text, language, reliable = await loop.run_in_executor(None, lambda: transcribe_pcm(
            pcm, state.groq_budget, language, prompt))
        state.failure_streak = 0
        logger.info("Groq whisper-large-v3: transcribed %.2fs audio", pcm.size / 16000.0)
        return state.replace_window(text, window_start, window_end, language, reliable)
    except GroqUnavailable as exc:
        state.failure_streak += 1
        raise TranscriptionUnavailable(str(exc)) from None
    except Exception:
        state.failure_streak += 1
        raise TranscriptionUnavailable("Groq audio preparation failed; no local-model fallback was made.") from None
