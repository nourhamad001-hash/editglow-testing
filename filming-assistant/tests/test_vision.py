import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.vision import QualityTracker, decode_jpeg  # noqa: E402


def _make_frame(brightness=128, blurry=False, w=320, h=240):
    img = np.full((h, w, 3), brightness, dtype=np.uint8)
    if not blurry:
        # add sharp edges so Laplacian variance is high
        cv2.rectangle(img, (20, 20), (w - 20, h - 20), (0, 0, 0), 3)
        cv2.line(img, (0, 0), (w, h), (255, 255, 255), 2)
    return img


def test_dark_frame_flagged():
    tracker = QualityTracker()
    img = _make_frame(brightness=10)
    sig = None
    for _ in range(6):  # drive the EMA smoothing to converge, bypass cooldown by reusing tracker
        sig = tracker.analyze(img, requires_face=False)
    assert sig.is_dark
    assert sig.brightness < 60


def test_bright_frame_flagged():
    tracker = QualityTracker()
    img = _make_frame(brightness=250)
    sig = None
    for _ in range(6):
        sig = tracker.analyze(img, requires_face=False)
    assert sig.is_bright


def test_normal_frame_not_flagged_dark_or_bright():
    tracker = QualityTracker()
    img = _make_frame(brightness=128)
    sig = None
    for _ in range(6):
        sig = tracker.analyze(img, requires_face=False)
    assert not sig.is_dark
    assert not sig.is_bright


def test_blurry_vs_sharp_blur_score_ordering():
    tracker_sharp = QualityTracker()
    tracker_blur = QualityTracker()
    sharp_img = _make_frame(brightness=128, blurry=False)
    blur_img = cv2.GaussianBlur(_make_frame(brightness=128, blurry=False), (25, 25), 10)

    sharp_sig = None
    blur_sig = None
    for _ in range(4):
        sharp_sig = tracker_sharp.analyze(sharp_img, requires_face=False)
        blur_sig = tracker_blur.analyze(blur_img, requires_face=False)

    assert sharp_sig.blur_score > blur_sig.blur_score


def test_decode_jpeg_roundtrip():
    img = _make_frame()
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    decoded = decode_jpeg(buf.tobytes())
    assert decoded is not None
    assert decoded.shape[:2] == img.shape[:2]


def test_decode_jpeg_invalid_returns_none():
    assert decode_jpeg(b"not a jpeg") is None


def test_scene_change_detected_on_big_jump():
    tracker = QualityTracker()
    img1 = _make_frame(brightness=10)
    img2 = _make_frame(brightness=250)
    tracker.analyze(img1, requires_face=False)
    sig = tracker.analyze(img2, requires_face=False)
    assert sig.scene_changed


def test_persistent_issue_stays_in_issues_despite_notification_cooldown():
    # Regression test: a real, still-active problem must NEVER disappear
    # from `issues` just because its repeat notification is on cooldown --
    # that previously made the UI show "Looking good" while still dark.
    tracker = QualityTracker()
    img = _make_frame(brightness=5)
    issues_seen = []
    new_issues_seen = []
    for _ in range(5):
        sig = tracker.analyze(img, requires_face=False)
        issues_seen.append(bool(sig.issues))
        new_issues_seen.append(bool(sig.new_issues))
    # The dark-frame problem must be reported as active on every single
    # call, not just the first.
    assert all(issues_seen), "a persistent problem must never vanish from `issues`"
    # But the *notification* (new_issues) should fire once, then go quiet
    # while still within the cooldown window.
    assert new_issues_seen[0] is True
    assert new_issues_seen[1] is False


def test_issue_notification_cooldown_resets_once_problem_clears():
    tracker = QualityTracker()
    dark = _make_frame(brightness=5)
    normal = _make_frame(brightness=128)

    sig1 = tracker.analyze(dark, requires_face=False)
    assert sig1.new_issues  # first notification fires

    sig2 = tracker.analyze(dark, requires_face=False)
    assert not sig2.new_issues  # still within cooldown, no repeat ping

    # Clear the problem, then trigger it again: this should notify again
    # once the (EMA-smoothed) signal actually crosses back over the
    # threshold, rather than staying silenced by the old cooldown.
    for _ in range(8):
        tracker.analyze(normal, requires_face=False)
    any_new_issue = False
    last_sig = None
    for _ in range(4):  # give the EMA a few frames to settle back below the threshold
        last_sig = tracker.analyze(dark, requires_face=False)
        any_new_issue = any_new_issue or bool(last_sig.new_issues)
    assert last_sig.issues
    assert any_new_issue, "a freshly-recurring problem should notify again, not stay suppressed"


def test_face_detection_disabled_gracefully_if_cascade_missing(monkeypatch):
    from app import vision
    monkeypatch.setattr(vision, "_face_cascade", cv2.CascadeClassifier())
    tracker = QualityTracker()
    img = _make_frame(brightness=128)
    sig = tracker.analyze(img, requires_face=True)
    assert sig.face_visible is False
    # Should not raise even though requires_face=True and cascade is empty.


# --- OpenCV compatibility (requirement #5) --------------------------------
#
# An earlier revision only bundled a cascade XML file, reasoning that
# opencv-python-headless 5.0.0's own cv2.data.haarcascades directory was
# empty. An independent install of opencv-python-headless 5.1.0 was then
# reported to be missing cv2.CascadeClassifier ENTIRELY -- a more severe
# break than a missing data file: the class itself doesn't exist, so
# backend/app/vision.py fails at import time (cv2.CascadeClassifier() is
# called at module load, in _load_face_cascade), before a bundled XML file
# could possibly help. requirements.txt now pins opencv-python-headless to
# 4.10.0.84, verified (see the tests below) to have both a working
# CascadeClassifier class AND a correctly populated cv2.data.haarcascades
# directory. These tests exist to catch a regression if that pin is ever
# loosened without re-verifying the new version.

def test_opencv_cascade_classifier_class_exists():
    assert hasattr(cv2, "CascadeClassifier"), (
        "cv2.CascadeClassifier is missing entirely from the installed "
        "opencv-python-headless -- this exact failure (reported with "
        "5.1.0) breaks the app at import time. Check requirements.txt's pin."
    )


def test_opencv_own_bundled_cascade_data_is_usable():
    """opencv-python-headless 5.0.0 shipped cv2.data.haarcascades pointing
    at a directory that exists but is EMPTY of cascade XML files -- this
    confirms the pinned version's own bundled data actually works, so the
    project's bundled backend/app/assets/ copy is a belt-and-braces
    fallback, not the only thing standing between this app and a crash."""
    path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    assert os.path.isfile(path), f"expected a real cascade file at {path} (cv2.data.haarcascades directory is empty)"
    clf = cv2.CascadeClassifier(path)
    assert not clf.empty(), "cv2's own bundled haarcascade_frontalface_default.xml failed to load"


def test_bundled_face_cascade_loads_and_detects(monkeypatch):
    """The project's own _load_face_cascade() (which this app actually
    calls) returns a usable, non-empty classifier in this environment, and
    face detection genuinely runs end-to-end (not just "doesn't crash")."""
    from app.vision import _load_face_cascade

    clf = _load_face_cascade()
    assert not clf.empty()
    # A blank frame correctly finds no face (and must not raise).
    blank = _make_frame(brightness=128)
    faces = clf.detectMultiScale(cv2.cvtColor(blank, cv2.COLOR_BGR2GRAY))
    assert len(faces) == 0
