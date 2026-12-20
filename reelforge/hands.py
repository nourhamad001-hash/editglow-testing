"""Hands: where they are (so captions never cover them) and what they do (so an effect lands on the gesture).

Uses Google's MediaPipe gesture recogniser (Apache 2.0, runs on our server) on the frames the picture check
already samples. Gestures kept: open hand, point, victory, thumb up, and a snap (a sharp click in the sound with a
hand in view). A gesture counts when it is held for two samples in a row, so a passing hand shape is ignored.
Without the model file, hands are simply not tracked and effects land on the words."""
import os
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("REELFORGE_GESTURE_MODEL") or next(
    (p for p in (os.path.join(_HERE, "models", "gesture_recognizer.task"),
                 os.path.join(os.path.dirname(_HERE), "models", "gesture_recognizer.task")) if os.path.exists(p)),
    os.path.join(_HERE, "models", "gesture_recognizer.task"))

MODEL_NAMES = {"Open_Palm": "open_hand", "Pointing_Up": "point", "Victory": "victory", "Thumb_Up": "thumb_up",
               "ILoveYou": "open_hand"}


class Recognizer:
    """Thin wrapper; None-safe when MediaPipe or the model is missing."""

    def __init__(self, model=None):
        self.g = None
        model = model or MODEL
        if not os.path.exists(model):
            return
        try:
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions
            self._mp = __import__("mediapipe")
            self.g = vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
                base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=0.55, min_tracking_confidence=0.5))
        except Exception as e:                            # the edit goes on without hands
            print(f"hand tracking unavailable: {type(e).__name__}: {e}", flush=True)
            self.g = None

    @property
    def available(self):
        return self.g is not None

    def __call__(self, bgr, t_ms):
        """-> [{box: [x, y, w, h] fractions, gesture, score}]"""
        if self.g is None:
            return []
        import cv2
        mp = self._mp
        r = self.g.recognize_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                data=np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))), int(t_ms))
        out = []
        for k, lm in enumerate(r.hand_landmarks or []):
            xs = [p.x for p in lm]
            ys = [p.y for p in lm]
            x0, x1, y0, y1 = max(0.0, min(xs)), min(1.0, max(xs)), max(0.0, min(ys)), min(1.0, max(ys))
            g = r.gestures[k][0] if r.gestures and k < len(r.gestures) and r.gestures[k] else None
            name = MODEL_NAMES.get(g.category_name) if g is not None and g.score >= 0.6 else None
            if name is None:
                name = pose(lm)
            out.append({"box": [round(x0, 4), round(y0, 4), round(x1 - x0, 4), round(y1 - y0, 4)], "gesture": name,
                        "score": round(float(g.score), 3) if g is not None else 0.0})
        return out

    def close(self):
        try:
            if self.g is not None:
                self.g.close()
        except Exception:
            pass
        self.g = None


def pose(lm):
    """Point in any direction (index out, others folded) from the 21 hand landmarks; None otherwise."""
    def d(a, b):
        return ((lm[a].x - lm[b].x) ** 2 + (lm[a].y - lm[b].y) ** 2) ** 0.5
    ext = [d(tip, 0) > d(pip, 0) * 1.12 for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))]
    if ext[0] and not any(ext[1:]):
        return "point"
    if all(ext):
        return "open_hand"
    return None


def events(samples, min_run=2):
    """samples: [(t, [hand dicts])] in time order -> gesture starts [{t, kind}]: a gesture held for min_run samples
    in a row, after at least one sample without it."""
    out, run = [], {}
    prev = set()
    for t, hands in samples:
        now = {h["gesture"] for h in hands if h.get("gesture")}
        for g in now:
            if g in run:
                run[g][1] += 1
            elif g not in prev:
                run[g] = [t, 1]
            if g in run and run[g][1] == min_run:
                out.append({"t": round(run[g][0], 3), "kind": g})
        for g in list(run):
            if g not in now:
                run.pop(g)
        prev = now
    return out


def _band(x, sr, lo, hi):
    """Band-pass by FFT with soft edges (whole signal at once)."""
    n = len(x)
    m = 1 << int(np.ceil(np.log2(max(n, 2))))
    X = np.fft.rfft(x, m)
    f = np.fft.rfftfreq(m, 1.0 / sr)
    g = np.clip((f - lo * 0.8) / (lo * 0.4), 0, 1) * np.clip((hi * 1.2 - f) / (hi * 0.4), 0, 1)
    return np.fft.irfft(X * g, m)[:n].astype(np.float32)


def snaps(audio, sr, samples, hand_near=0.35):
    """Finger snaps: a sharp, bright click that is among the loudest sounds of the recording and dies away within
    about 15 ms, while a hand is in view. Speech sounds fail at least one of these: plosives ("t", "k") are weaker
    than the voice around them or leave a breathy tail, "s" sounds last far longer, and vowels are not bright."""
    if audio is None or len(audio) < sr // 2 or not samples:
        return []
    x = audio.astype(np.float32)
    hi = _band(x, sr, 2000, min(7000, sr * 0.45))
    lo = _band(x, sr, 100, 900)
    h = max(1, int(sr * 0.001))                            # 1 ms envelope
    n = len(x) // h
    if n < 60:
        return []
    eh = np.sqrt((hi[:n * h].reshape(n, h) ** 2).mean(1) + 1e-12)
    el = np.sqrt((lo[:n * h].reshape(n, h) ** 2).mean(1) + 1e-12)
    ax = np.abs(x[:n * h]).reshape(n, h).max(1)
    loud = float(np.percentile(np.abs(x), 99.5)) or 1e-6
    base = float(np.median(eh)) + 1e-9
    hand_t = sorted(t for t, hs in samples if hs)
    import bisect
    out, i = [], 8
    # thresholds tuned on six recordings (no false snaps) and on snaps mixed over speech (found from 1.2x the
    # loudest speech peaks, which is quieter than a real snap near a clip-on microphone)
    while i < n - 25:
        e = eh[i]
        if e > 10 * base and e >= eh[i - 1] and e >= eh[i + 1]:
            onset = e >= 3 * max(eh[i - 8:i - 3].max(), 1e-9)             # rises within about 3 ms
            gone = eh[i + 12:i + 22].max() < 0.3 * e                        # nearly silent again 12 to 22 ms later
            bright = e > 0.25 * el[max(0, i - 2):i + 3].max()               # a real share of high sound, even over a vowel
            strong = ax[max(0, i - 3):i + 4].max() >= 0.9 * loud             # one of the loudest sounds of the recording
            stands_out = e >= 6 * float(np.median(eh[max(0, i - 60):i + 60]))   # far above the sounds around it
            # AAC can smear a click into the few milliseconds before its peak. A click over
            # speech may also leave a quiet vowel underneath: require a low tail median AND
            # a capped tail peak, rather than accepting a long noisy tail or relaxing all gates.
            smeared_click = (
                e >= 3 * max(eh[max(0, i - 12):i - 6].max(), 1e-9)
                and eh[i - 8:i - 3].max() < 0.5 * e
                and np.median(eh[i + 12:i + 22]) < 0.3 * e
                and eh[i + 12:i + 22].max() < 0.5 * e
            )
            if ((onset and gone) or smeared_click) and bright and strong and stands_out:
                t = i * h / sr
                k = bisect.bisect_left(hand_t, t - hand_near)
                if k < len(hand_t) and hand_t[k] <= t + hand_near:
                    out.append({"t": round(t, 3), "kind": "snap"})
                    i += int(0.3 * sr / h)                 # 0.3 s before the next one
                    continue
        i += 1
    return out


def boxes_at(samples, t, window=0.2):
    """Hand boxes seen within `window` seconds of t (fractions of the source frame)."""
    out = []
    for ts, hs in samples:
        if abs(ts - t) <= window:
            out += [h["box"] for h in hs]
    return out
