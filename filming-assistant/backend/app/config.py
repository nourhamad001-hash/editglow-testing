"""
Central configuration for the live filming assistant backend.

Everything that affects responsiveness, cost, or behaviour on a CPU-only
machine is exposed here and overridable via environment variables (see
.env.example at the project root). Keep secrets (ANTHROPIC_API_KEY) out of
version control and out of the frontend.

The frontend does not hardcode sampling/timing constants: it fetches the
subset of these values relevant to it from GET /api/client-config at
startup (see main.py), so changing an env var here changes client behaviour
without touching frontend code.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# Load a .env file if present (project root, one level above backend/).
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))


def _bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _int(name: str, default: int) -> int:
    val = os.getenv(name)
    try:
        return int(val) if val is not None else default
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    val = os.getenv(name)
    try:
        return float(val) if val is not None else default
    except ValueError:
        return default


def _str_or_none(name: str) -> str | None:
    val = os.getenv(name)
    if val is None:
        return None
    val = val.strip()
    return val or None


@dataclass
class Settings:
    # --- Anthropic / Claude ---
    anthropic_api_key: str | None = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY")
    )
    claude_model: str = field(
        default_factory=lambda: os.getenv("CLAUDE_MODEL", "claude-sonnet-5")
    )
    claude_max_tokens: int = field(
        default_factory=lambda: _int("CLAUDE_MAX_TOKENS", 1024)
    )
    # Force mock mode even if a key is present (useful for demos/tests).
    claude_mock: bool = field(default_factory=lambda: _bool("CLAUDE_MOCK", False))
    # Hard network timeout per Claude API call (seconds). A hung request must
    # not hold up a review forever -- it should fail fast and fall back.
    claude_timeout_s: float = field(
        default_factory=lambda: _float("CLAUDE_TIMEOUT_S", 20.0)
    )
    # Hard cap on Claude calls (plan + reviews) per session, so a runaway
    # trigger loop or an unusually long session can't run up an unbounded
    # API bill. 0 disables the cap.
    max_claude_calls_per_session: int = field(
        default_factory=lambda: _int("MAX_CLAUDE_CALLS_PER_SESSION", 60)
    )

    # Explicit cloud opt-in; secrets never go to client config.
    asr_provider: str = field(default_factory=lambda: os.getenv("ASR_PROVIDER", "local").strip().lower())
    groq_api_key: str | None = field(default_factory=lambda: _str_or_none("GROQ_API_KEY"), repr=False)
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "whisper-large-v3"))
    groq_timeout_s: float = field(default_factory=lambda: _float("GROQ_TIMEOUT_S", 20.0))
    groq_max_calls_per_session: int = field(default_factory=lambda: _int("GROQ_MAX_CALLS_PER_SESSION", 60))

    # --- faster-whisper ---
    # Accuracy-first English profile; set language=auto only for multilingual takes.
    whisper_language: str | None = field(
        default_factory=lambda: (lambda v: None if v in (None, "auto") else v)(
            os.getenv("WHISPER_LANGUAGE", "en")
        )
    )
    # large-v3 is deliberately selected over tiny; CPU throughput must be measured.
    whisper_model_size: str = field(
        default_factory=lambda: os.getenv("WHISPER_MODEL_SIZE", "large-v3")
    )
    # Optional: path to an already-downloaded local CTranslate2 model
    # directory (e.g. produced by `ct2-transformers-converter`, or a model
    # pre-downloaded with huggingface-cli). When set, this is used instead
    # of whisper_model_size and avoids any network access at runtime.
    whisper_model_path: str | None = field(
        default_factory=lambda: _str_or_none("WHISPER_MODEL_PATH")
    )
    whisper_device: str = field(
        default_factory=lambda: os.getenv("WHISPER_DEVICE", "cpu")
    )
    whisper_compute_type: str = field(
        default_factory=lambda: os.getenv("WHISPER_COMPUTE_TYPE", "float32")
    )
    whisper_cpu_threads: int = field(
        default_factory=lambda: _int("WHISPER_CPU_THREADS", 0)  # 0 = let ctranslate2 choose
    )
    # Seconds of audio per chunk sent from the browser.
    audio_chunk_seconds: float = field(
        default_factory=lambda: _float("AUDIO_CHUNK_SECONDS", 2.0)
    )
    # Seconds of overlap requested between consecutive chunks (browser-side).
    audio_chunk_overlap_seconds: float = field(
        default_factory=lambda: _float("AUDIO_CHUNK_OVERLAP_SECONDS", 1.0)
    )

    # Accuracy profile: moderate beam search and conservative VAD retain short words.
    whisper_beam_size: int = field(default_factory=lambda: _int("WHISPER_BEAM_SIZE", 5))
    whisper_initial_prompt: str | None = field(default_factory=lambda: _str_or_none("WHISPER_INITIAL_PROMPT"))

    speechify_api_key: str | None = field(default_factory=lambda: _str_or_none("SPEECHIFY_API_KEY"), repr=False)

    # --- Local visual checks (OpenCV) ---
    # Baseline sampling interval. The frontend adapts *down* toward
    # frame_min_interval_ms (never below it) when the device keeps up, and
    # grows back toward this baseline otherwise -- see app.js.
    frame_sample_interval_ms: int = field(
        default_factory=lambda: _int("FRAME_SAMPLE_INTERVAL_MS", 900)
    )
    # Fastest allowed sampling interval; 100ms = 10 frames/second, the
    # ceiling called for when the device can keep up.
    frame_min_interval_ms: int = field(
        default_factory=lambda: _int("FRAME_MIN_INTERVAL_MS", 500)
    )
    brightness_low: float = field(
        default_factory=lambda: _float("BRIGHTNESS_LOW", 60.0)
    )
    brightness_high: float = field(
        default_factory=lambda: _float("BRIGHTNESS_HIGH", 200.0)
    )
    blur_threshold: float = field(
        default_factory=lambda: _float("BLUR_THRESHOLD", 60.0)
    )
    shake_threshold: float = field(
        default_factory=lambda: _float("SHAKE_THRESHOLD", 18.0)
    )
    quality_smoothing_alpha: float = field(
        default_factory=lambda: _float("QUALITY_SMOOTHING_ALPHA", 0.35)
    )
    # How often a *repeat* notification/ping may fire for an issue that is
    # still active (e.g. to re-flash or re-announce it). This no longer
    # controls whether the issue is reported as currently active at all --
    # that is always reported truthfully. See vision.py.
    quality_feedback_cooldown_s: float = field(
        default_factory=lambda: _float("QUALITY_FEEDBACK_COOLDOWN_S", 4.0)
    )
    scene_change_threshold: float = field(
        default_factory=lambda: _float("SCENE_CHANGE_THRESHOLD", 35.0)
    )

    # --- Recording-start handshake ---
    # How long a "preparing" recording (recording_state active=true received,
    # but no "capture_started" confirmation yet from the browser) may sit
    # unconfirmed before the SERVER gives up on it and expires it on its own
    # -- independent of, and a safety net beyond, the frontend's own
    # (shorter) start-ack timeout. This matters because a browser that has
    # gone away (crashed tab, killed process, a network partition with no
    # clean TCP close) cannot be relied on to ever send a cancellation; see
    # _prepare_expiry_loop in main.py. Deliberately longer than the
    # frontend's START_ACK_TIMEOUT_MS (4s) so the frontend's own, faster,
    # visible timeout is what a user normally sees -- this is the backstop.
    recording_prepare_timeout_s: float = field(
        default_factory=lambda: _float("RECORDING_PREPARE_TIMEOUT_S", 8.0)
    )

    # --- Claude review triggers ---
    periodic_review_interval_s: float = field(
        default_factory=lambda: _float("PERIODIC_REVIEW_INTERVAL_S", 5.0)
    )
    review_cooldown_s: float = field(
        default_factory=lambda: _float("REVIEW_COOLDOWN_S", 0.0)
    )
    review_frames_count: int = field(
        default_factory=lambda: _int("REVIEW_FRAMES_COUNT", 3)
    )
    review_frame_max_dim: int = field(
        default_factory=lambda: _int("REVIEW_FRAME_MAX_DIM", 640)
    )

    speech_pause_seconds: float = field(default_factory=lambda: _float("SPEECH_PAUSE_SECONDS", 2.0))

    # --- Automatic step completion ---
    # Auto-complete only fires on a real (non-mocked) Claude review whose
    # status is exactly "complete" and that does not ask for confirmation.
    # This flag exists for an explicit, documented kill switch; it does not
    # loosen the status/mocked/needs_confirmation gating in main.py.
    auto_complete_enabled: bool = field(
        default_factory=lambda: _bool("AUTO_COMPLETE_ENABLED", True)
    )

    # --- Queues / backpressure ---
    frame_queue_maxsize: int = field(
        default_factory=lambda: _int("FRAME_QUEUE_MAXSIZE", 4)
    )
    audio_queue_maxsize: int = field(
        default_factory=lambda: _int("AUDIO_QUEUE_MAXSIZE", 8)
    )

    # --- Storage ---
    sessions_dir: str = field(
        default_factory=lambda: os.getenv(
            "SESSIONS_DIR",
            os.path.join(os.path.dirname(__file__), "..", "sessions"),
        )
    )

    # --- Access protection (for exposing the dev server beyond localhost) ---
    # When set, GET/POST/DELETE under /api and the websocket both require it
    # (see main.py): either header "X-Access-Token: <value>", or query param
    # ?token=<value> (the websocket can't set custom headers from a browser).
    access_token: str | None = field(
        default_factory=lambda: _str_or_none("ACCESS_TOKEN")
    )

    def has_real_claude(self) -> bool:
        return bool(self.anthropic_api_key) and not self.claude_mock


settings = Settings()
