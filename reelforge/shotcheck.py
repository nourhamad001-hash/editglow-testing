"""Look at the picture, not only the sound.

Finds the moments a human editor would not keep on screen:
- blur (out of focus, or the phone moving)
- the face leaving the frame or not visible
- looking away, or down at the phone or notes
- big movement (reaching for the phone, adjusting the camera)
- camera shake
- a very dark picture, or a sudden change of brightness

Every threshold is set from the recording itself (its own median), so a soft
phone camera or a dim room is not flagged as a whole.

Then decides what to do with each moment:
- during a pause: cut it
- while the speaker talks (up to 5 s): cover it with a full-screen visual
- longer than that: keep it and say so in the reel notes
"""
from __future__ import annotations

import json
import subprocess
from .media import ffmpeg_cmd
from dataclasses import dataclass, asdict, field

import cv2
import numpy as np


@dataclass
class Span:
    start: float
    end: float
    kind: str        # blur | no_face | face_edge | look_away | look_down | motion | shake | dark | flash
    severity: float  # 0..1

    def dict(self):
        return asdict(self)


@dataclass
class ShotReport:
    t: np.ndarray
    sharp: np.ndarray
    luma: np.ndarray
    face: np.ndarray        # [x, y, w, h, score] in 0..1 units, nan when no face
    yaw: np.ndarray
    pitch: np.ndarray
    motion: np.ndarray
    shift: np.ndarray
    fps: float
    size: tuple
    spans: list = field(default_factory=list)

    def summary(self):
        by = {}
        for s in self.spans:
            by.setdefault(s.kind, 0.0)
            by[s.kind] += s.end - s.start
        return {k: round(v, 2) for k, v in by.items()}


def _probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:stream_side_data=rotation:format=duration", "-of", "json", path],
                         capture_output=True, text=True).stdout
    j = json.loads(out or "{}")
    st = (j.get("streams") or [{}])[0]
    w, h = int(st.get("width", 0)), int(st.get("height", 0))
    rot = 0
    for sd in st.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if abs(rot) in (90, 270):
        w, h = h, w
    dur = float((j.get("format") or {}).get("duration", 0) or 0)
    return w, h, dur


def _frames(path, fps, width):
    w, h, dur = _probe(path)
    if not w or not h:
        return
    ow = width
    oh = int(round(h * ow / w / 2)) * 2
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={fps},scale={ow}:{oh}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(ffmpeg_cmd(cmd), stdout=subprocess.PIPE)
    n = ow * oh * 3
    k = 0
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield k / fps, np.frombuffer(buf, np.uint8).reshape(oh, ow, 3)
            k += 1
    finally:
        p.stdout.close()
        p.wait()


class _Faces:
    def __init__(self, yunet_path=None):
        self.yn = None
        self.haar = None
        if yunet_path:
            try:
                self.yn = cv2.FaceDetectorYN.create(yunet_path, "", (320, 320), 0.6, 0.3, 50)
            except Exception:
                self.yn = None
        if self.yn is None:
            try:
                c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
                self.haar = None if c.empty() else c
            except Exception:
                self.haar = None

    @property
    def available(self):
        return self.yn is not None or self.haar is not None

    def __call__(self, img):
        """Biggest face: (x, y, w, h, score, landmarks or None) in pixels, or None."""
        h, w = img.shape[:2]
        if self.yn is not None:
            self.yn.setInputSize((w, h))
            _, f = self.yn.detect(img)
            if f is None or len(f) == 0:
                return None
            f = max(f, key=lambda r: r[2] * r[3])
            return (*f[:4], float(f[14]), f[4:14].reshape(5, 2))
        if self.haar is not None:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            r = self.haar.detectMultiScale(g, 1.15, 5, minSize=(w // 10, w // 10))
            if len(r) == 0:
                return None
            x, y, fw, fh = max(r, key=lambda b: b[2] * b[3])
            return (x, y, fw, fh, 0.9, None)
        return None


def analyze(path, fps=8.0, width=540, yunet_path=None, max_seconds=None, hands=None):
    """hands: a hands.Recognizer; when given, each sampled frame also records where the hands are and their gesture."""
    det = _Faces(yunet_path)
    T, S, L, F, Y, P, M, SH = [], [], [], [], [], [], [], []
    HS = []
    prev_small = None
    size = None
    for t, img in _frames(path, fps, width):
        if max_seconds and t > max_seconds:
            break
        h, w = img.shape[:2]
        size = (w, h)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if hands is not None and getattr(hands, "available", False):
            try:
                HS.append((round(t, 3), hands(img, t * 1000)))
            except Exception:
                HS.append((round(t, 3), []))
        f = det(img)
        if f is not None:
            x, y, fw, fh, sc, lm = f
            F.append([x / w, y / h, fw / w, fh / h, sc])
            x0, y0 = max(0, int(x)), max(0, int(y))
            x1, y1 = min(w, int(x + fw)), min(h, int(y + fh))
            roi = gray[y0:y1, x0:x1] if (x1 - x0 > 16 and y1 - y0 > 16) else gray
            if lm is not None:
                re_, le_, nose, rm, lmo = lm
                eye_mid = (re_ + le_) / 2
                eye_d = np.linalg.norm(le_ - re_) + 1e-6
                mouth_mid = (rm + lmo) / 2
                Y.append(float((nose[0] - eye_mid[0]) / eye_d))
                P.append(float((nose[1] - eye_mid[1]) / (mouth_mid[1] - eye_mid[1] + 1e-6)))
            else:
                Y.append(np.nan)
                P.append(np.nan)
        else:
            F.append([np.nan] * 5)
            Y.append(np.nan)
            P.append(np.nan)
            ch, cw = h // 4, w // 4
            roi = gray[ch:h - ch, cw:w - cw]
        r = cv2.resize(roi, (160, max(16, int(160 * roi.shape[0] / max(1, roi.shape[1])))), interpolation=cv2.INTER_AREA)
        S.append(float(cv2.Laplacian(r, cv2.CV_64F).var()))
        L.append(float(gray.mean()))
        small = cv2.resize(gray, (96, int(96 * h / w)), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev_small is not None:
            d = np.abs(small - prev_small)
            if f is not None:
                sx, sy = 96 / w, small.shape[0] / h
                x, y, fw, fh = f[:4]
                pad = 0.25
                d[max(0, int((y - fh * pad) * sy)):int((y + fh * (1 + pad)) * sy),
                  max(0, int((x - fw * pad) * sx)):int((x + fw * (1 + pad)) * sx)] = 0
            M.append(float(d.mean()))
            try:
                (dx, dy), _ = cv2.phaseCorrelate(prev_small, small)
                SH.append(float(np.hypot(dx, dy)))
            except Exception:
                SH.append(0.0)
        else:
            M.append(0.0)
            SH.append(0.0)
        prev_small = small
        T.append(t)
    rep = ShotReport(np.array(T), np.array(S), np.array(L), np.array(F, dtype=float).reshape(-1, 5),
                     np.array(Y), np.array(P), np.array(M), np.array(SH), fps, size or (0, 0))
    rep.faces_checked = det.available
    rep.hands = HS
    rep.spans = find_spans(rep)
    return rep


def _runs(mask, t, step, min_len, sev=None, kind=""):
    out = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            a, b = t[i], (t[j - 1] + step)
            if b - a >= min_len:
                s = float(np.nanmax(sev[i:j])) if sev is not None else 1.0
                out.append(Span(round(float(a), 3), round(float(b), 3), kind, round(min(1.0, max(0.0, s)), 2)))
            i = j
        else:
            i += 1
    return out


def _close_holes(mask, k):
    m = mask.copy()
    n = len(m)
    i = 0
    while i < n:
        if not m[i]:
            j = i
            while j < n and not m[j]:
                j += 1
            if 0 < i and j < n and j - i <= k:
                m[i:j] = True
            i = j
        else:
            i += 1
    return m


def find_spans(r: ShotReport):
    n = len(r.t)
    if n < 4:
        return []
    step = 1.0 / r.fps
    spans = []
    has_face = ~np.isnan(r.face[:, 0])
    face_share = has_face.mean()

    # blur: relative to this recording's own sharpness
    med = np.median(r.sharp)
    blur = r.sharp < 0.38 * med
    sev = 1 - r.sharp / (0.38 * med + 1e-6)
    spans += _runs(_close_holes(blur, 1), r.t, step, 0.3, sev, "blur")

    # no face (only meaningful when the recording normally shows one and a detector ran)
    if face_share > 0.6 and getattr(r, "faces_checked", True):
        spans += _runs(_close_holes(~has_face, 1), r.t, step, 0.35, None, "no_face")
        # face cut by the frame edge
        x, y, w, h = r.face[:, 0], r.face[:, 1], r.face[:, 2], r.face[:, 3]
        edge = has_face & ((x < -0.01) | (y < -0.01) | (x + w > 1.01) | (y + h > 1.01))
        spans += _runs(_close_holes(edge, 1), r.t, step, 0.4, None, "face_edge")

    # looking away / down: relative to the speaker's usual pose
    ok_y = ~np.isnan(r.yaw)
    if ok_y.sum() > 8:
        y0 = np.nanmedian(r.yaw)
        p0 = np.nanmedian(r.pitch)
        ydev = np.abs(r.yaw - y0)
        pdev = r.pitch - p0
        away = ok_y & (ydev > 0.32)
        down = ok_y & (pdev > 0.30)
        spans += _runs(_close_holes(away, 1), r.t, step, 0.5, np.clip(ydev / 0.6, 0, 1), "look_away")
        spans += _runs(_close_holes(down, 1), r.t, step, 0.5, np.clip(pdev / 0.5, 0, 1), "look_down")

    # big movement outside the face, and camera shake
    mm = np.median(r.motion[1:]) if n > 2 else 0
    mad = np.median(np.abs(r.motion[1:] - mm)) + 1e-6 if n > 2 else 1
    mov = (r.motion > mm + 6 * mad) & (r.motion > 6.0)
    spans += _runs(_close_holes(mov, 2), r.t, step, 0.25, np.clip(r.motion / 25, 0, 1), "motion")
    shake = r.shift > max(3.0, np.median(r.shift) * 4)
    spans += _runs(_close_holes(shake, 2), r.t, step, 0.4, np.clip(r.shift / 10, 0, 1), "shake")

    # exposure
    dark = r.luma < 32
    spans += _runs(dark, r.t, step, 0.4, 1 - r.luma / 32, "dark")
    jump = np.zeros(n, bool)
    jump[1:] = np.abs(np.diff(r.luma)) > 22
    spans += _runs(_close_holes(jump, 2), r.t, step, 0.0, None, "flash")

    spans.sort(key=lambda s: s.start)
    return spans


# ---------------------------------------------------------------- what to do about each moment

def _words(words):
    out = []
    for w in words:
        if isinstance(w, dict):
            out.append((float(w.get("start", w.get("s", 0))), float(w.get("end", w.get("e", 0)))))
        else:
            out.append((float(w.start), float(w.end)))
    return out


def actions(spans, words, head=0.0, tail=None, max_cover=5.0, min_sev=0.0, ignore=("flash",)):
    """Turn bad moments into cuts, cover requests and notes.

    Returns dict(cuts=[(a, b, kind)], cover=[(a, b, kind)], notes=[str])."""
    W = _words(words)
    tail = tail if tail is not None else (W[-1][1] + 1 if W else 0)
    cuts, cover, notes = [], [], []
    long_bad = 0.0
    for s in spans:
        if s.kind in ignore or s.severity < min_sev:
            continue
        a, b = max(s.start, head), min(s.end, tail)
        if b - a <= 0.05:
            continue
        talk = [(ws, we) for ws, we in W if we > a + 0.03 and ws < b - 0.03]
        if not talk:
            cuts.append((a, b, s.kind))
            continue
        # silent parts before the first word / after the last word inside the span
        t0, t1 = talk[0][0], talk[-1][1]
        if t0 - a > 0.25:
            cuts.append((a, t0 - 0.08, s.kind))
        if b - t1 > 0.25:
            cuts.append((t1 + 0.08, b, s.kind))
        # pauses inside the moment go too (the speaker is silent there anyway)
        for (w0s, w0e), (w1s, w1e) in zip(talk, talk[1:]):
            if w1s - w0e > 0.5:
                cuts.append((w0e + 0.08, w1s - 0.08, s.kind))
        ca, cb = max(a, t0 - 0.12), min(b, t1 + 0.12)
        if cb - ca <= max_cover:
            if cb - ca < 1.2:                      # a visual shorter than this flickers
                mid = (ca + cb) / 2
                ca, cb = mid - 0.6, mid + 0.6
            cover.append((round(ca, 3), round(cb, 3), s.kind))
        else:
            long_bad += cb - ca
    # merge overlapping covers
    cover.sort()
    merged = []
    for a, b, k in cover:
        if merged and a <= merged[-1][1] + 0.3:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b), merged[-1][2])
        else:
            merged.append((a, b, k))
    nice = {"blur": "blur", "no_face": "face out of view", "face_edge": "face cut by the frame",
            "look_away": "looking away", "look_down": "looking down", "motion": "big movement",
            "shake": "shaky camera", "dark": "dark picture"}
    if long_bad > 0:
        notes.append(f"About {long_bad:.0f} s of the recording look off (too long to cover with a visual), so they stay in.")
    kinds = sorted({k for _, _, k in cuts} | {k for _, _, k in merged})
    if kinds:
        notes.append("Weak camera moments taken out or covered: " + ", ".join(nice.get(k, k) for k in kinds) + ".")
    return {"cuts": cuts, "cover": merged, "notes": notes}


def motion_spikes(report: ShotReport):
    return [(s.start, s.end) for s in report.spans if s.kind in ("motion", "shake")]
