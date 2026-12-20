"""
Local, CPU-cheap visual quality checks using OpenCV.

These are deliberately "dumb" signals: brightness, blur, a rough shake
estimate, and whether a reasonably-positioned face is visible. None of this
claims to understand whether the user performed a semantic action correctly
-- that judgment is left to Claude, which only sees sampled frames plus
these signals as supporting context.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import logging
import os

import cv2
import numpy as np

# Bound OpenCV CPU use so camera checks do not monopolize the laptop.
cv2.setNumThreads(1)

from .config import settings

logger = logging.getLogger("filming_assistant.vision")


def _load_face_cascade() -> cv2.CascadeClassifier:
    """Haar cascades aren't bundled with every opencv-python wheel. Prefer
    the copy shipped in this project's assets/; fall back to whatever the
    installed cv2 package provides. If neither is usable, face checks are
    disabled (quality checks still run; this never crashes the app)."""
    candidates = [
        os.path.join(os.path.dirname(__file__), "assets", "haarcascade_frontalface_default.xml"),
        os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            clf = cv2.CascadeClassifier(path)
            if not clf.empty():
                return clf
    logger.warning("No usable Haar cascade found; face detection disabled.")
    return cv2.CascadeClassifier()  # .empty() == True; detectMultiScale returns []


_guided_yunet = None
if hasattr(cv2, "CascadeClassifier"):
    _face_cascade = _load_face_cascade()
else:
    _face_cascade = None

if (_face_cascade is None or _face_cascade.empty()) and os.getenv("GUIDED_FACE_MODEL"):
    _guided_yunet = cv2.FaceDetectorYN.create(os.environ["GUIDED_FACE_MODEL"], "", (320, 320))
    from threading import Lock
    _guided_face_lock = Lock()


@dataclass
class QualitySignal:
    ts: float
    brightness: float
    is_dark: bool
    is_bright: bool
    blur_score: float
    is_blurry: bool
    shake_score: float
    is_shaky: bool
    face_visible: bool
    face_centered: bool
    requires_face: bool
    scene_changed: bool
    # `issues`: EVERY currently-active problem, always reported truthfully,
    # regardless of notification cooldowns. The UI should show/hide its
    # warning state based on this list alone, so a suppressed repeat
    # notification can never make a persistent problem look resolved.
    issues: list[str] = field(default_factory=list)
    # `new_issues`: the subset of `issues` that just became notify-worthy
    # (i.e. passed `quality_feedback_cooldown_s` since last announced) --
    # purely for one-shot emphasis (a flash, a sound, a toast). Never used
    # to decide whether a problem is currently present.
    new_issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "type": "quality",
            "ts": self.ts,
            "brightness": round(self.brightness, 1),
            "blur_score": round(self.blur_score, 1),
            "shake_score": round(self.shake_score, 1),
            "face_visible": self.face_visible,
            "face_centered": self.face_centered,
            "scene_changed": self.scene_changed,
            "issues": self.issues,
            "new_issues": self.new_issues,
        }


def decode_jpeg(jpeg_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def _estimate_blur(gray: np.ndarray) -> float:
    # Variance of the Laplacian: low variance -> likely blurry.
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _estimate_shake(prev_gray: np.ndarray | None, gray: np.ndarray) -> float:
    """Very rough camera-shake proxy using the magnitude of global mean
    optical flow between consecutive sampled frames. This is NOT a precise
    shake measurement (frames are sampled seconds apart, not every tick),
    so it is treated only as a coarse, smoothed signal."""
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 0.0
    try:
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None, 0.5, 2, 15, 2, 5, 1.1, 0
        )
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        return float(mag.mean() * 10)  # scaled into a friendlier range
    except cv2.error:
        return 0.0


def _detect_face(gray: np.ndarray) -> tuple[bool, bool]:
    if _guided_yunet is not None:
        height, width = gray.shape
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        with _guided_face_lock:
            _guided_yunet.setInputSize((width, height))
            _, detections = _guided_yunet.detect(bgr)
        faces = detections[:, :4] if detections is not None else ()
    elif _face_cascade is not None and not _face_cascade.empty():
        faces = _face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
    else:
        return False, False
    if len(faces) == 0:
        return False, False
    h, w = gray.shape
    # Largest face
    fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    cx, cy = fx + fw / 2, fy + fh / 2
    centered = (0.2 * w < cx < 0.8 * w) and (0.15 * h < cy < 0.85 * h)
    return True, bool(centered)


def _scene_diff(prev_gray: np.ndarray | None, gray: np.ndarray) -> float:
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 100.0
    diff = cv2.absdiff(prev_gray, gray)
    return float(diff.mean())


class QualityTracker:
    """Keeps smoothed state across sampled frames for one session, so
    single noisy frames don't cause flickering feedback."""

    def __init__(self):
        self._prev_gray: np.ndarray | None = None
        self._last_scene_gray: np.ndarray | None = None
        self._smoothed_brightness: float | None = None
        self._smoothed_blur: float | None = None
        self._smoothed_shake: float | None = None
        self._last_feedback_ts: dict[str, float] = {}

    def analyze(self, img: np.ndarray, requires_face: bool) -> QualitySignal:
        now = time.time()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (320, int(320 * gray.shape[0] / gray.shape[1])))

        brightness = float(gray.mean())
        blur = _estimate_blur(gray)
        shake = _estimate_shake(self._prev_gray, small)
        face_visible, face_centered = _detect_face(gray)
        scene_changed = _scene_diff(self._last_scene_gray, small) > settings.scene_change_threshold

        self._prev_gray = small
        if scene_changed or self._last_scene_gray is None:
            self._last_scene_gray = small

        a = settings.quality_smoothing_alpha
        self._smoothed_brightness = (
            brightness if self._smoothed_brightness is None
            else a * brightness + (1 - a) * self._smoothed_brightness
        )
        self._smoothed_blur = (
            blur if self._smoothed_blur is None
            else a * blur + (1 - a) * self._smoothed_blur
        )
        self._smoothed_shake = (
            shake if self._smoothed_shake is None
            else a * shake + (1 - a) * self._smoothed_shake
        )

        is_dark = self._smoothed_brightness < settings.brightness_low
        is_bright = self._smoothed_brightness > settings.brightness_high
        is_blurry = self._smoothed_blur < settings.blur_threshold
        is_shaky = self._smoothed_shake > settings.shake_threshold

        issues = []
        new_issues = []
        for key, active, message in [
            ("dark", is_dark, "Too dark -- add light or move toward a window."),
            ("bright", is_bright, "Overexposed -- reduce backlight or direct light."),
            ("blur", is_blurry, "Image looks soft -- check focus or clean the lens."),
            ("shake", is_shaky, "Camera looks shaky -- brace your arm or use a stand."),
            (
                "face",
                requires_face and not face_visible,
                "No face detected -- frame yourself in the shot.",
            ),
            (
                "face_off_center",
                requires_face and face_visible and not face_centered,
                "Face is off-center -- recenter the shot.",
            ),
        ]:
            if active:
                # Always report the problem itself (never gated), and
                # separately note whether this is a fresh notification.
                issues.append(message)
                if self._should_notify(key, now):
                    new_issues.append(message)
            else:
                # Problem cleared: forget its cooldown so it notifies again
                # promptly if it recurs, rather than staying suppressed.
                self._last_feedback_ts.pop(key, None)

        return QualitySignal(
            ts=now,
            brightness=self._smoothed_brightness,
            is_dark=is_dark,
            is_bright=is_bright,
            blur_score=self._smoothed_blur,
            is_blurry=is_blurry,
            shake_score=self._smoothed_shake,
            is_shaky=is_shaky,
            face_visible=face_visible,
            face_centered=face_centered,
            requires_face=requires_face,
            scene_changed=scene_changed,
            issues=issues,
            new_issues=new_issues,
        )

    def _should_notify(self, key: str, now: float) -> bool:
        """Gates only the *repeat notification* (flash/sound/toast) for an
        issue that is still active -- never whether the issue is reported
        as active at all (see `issues` vs `new_issues` on QualitySignal)."""
        last = self._last_feedback_ts.get(key, 0.0)
        if now - last >= settings.quality_feedback_cooldown_s:
            self._last_feedback_ts[key] = now
            return True
        return False

    def summary(self) -> str:
        """One-line text summary of current smoothed signals, for inclusion
        in Claude review context (never raw pixels, just numbers/labels)."""
        if self._smoothed_brightness is None:
            return "no local quality signal yet"
        return (
            f"brightness={self._smoothed_brightness:.0f} "
            f"blur_score={self._smoothed_blur:.0f} "
            f"shake_score={self._smoothed_shake:.1f}"
        )
