"""Visual beats: generated images, video clips and code-drawn cards cut into the talking-head edit.
A beat is anchored to the words being spoken ("when") and has a layout:
  full  - the visual replaces the speaker while the voice continues
  split - the visual takes the top of the frame, the speaker stays below
  card  - a motion-graphic text card over the speaker (no outside model needed)
Stills get a slow camera move so they never sit frozen."""
import re, subprocess, numpy as np
from PIL import Image

def _norm(t):
    from .takes import norm                        # one alef, no marks, no punctuation: Arabic spellings match
    return norm(t)

def find_time(words, phrase):
    """First place the phrase is said (used for the user's own directions, "when I say ...").
    Exact match first; then the closest match, so a spelling difference does not drop the visual."""
    ph = [_norm(t) for t in phrase.split() if _norm(t)]
    toks = [_norm(w["w"]) for w in words]
    if not ph:
        return None
    for i in range(len(toks) - len(ph) + 1):
        if toks[i:i + len(ph)] == ph:
            return words[i]["s"]
    import difflib
    best, at = 0.0, None
    want = "".join(ph)
    for i in range(len(toks) - len(ph) + 1):
        r = difflib.SequenceMatcher(None, want, "".join(toks[i:i + len(ph)])).ratio()
        if r > best:
            best, at = r, words[i]["s"]
    return at if best >= 0.8 else None

def _cover(img, W, H, extra=1.14):
    """Resize an RGB PIL image to cover W x H with spare room for camera moves. Returns BGR array."""
    f = max(W / img.width, H / img.height) * extra
    im = img.convert("RGB").resize((int(img.width * f) + 1, int(img.height * f) + 1), Image.LANCZOS)
    return np.ascontiguousarray(np.array(im)[..., ::-1])

class Beat:
    def __init__(self, spec, t0, W, H, fps):
        self.kind, self.layout = spec.get("type", "image"), spec.get("layout", "full")
        self.t0, self.t1 = t0, t0 + float(spec.get("dur", 2.5))
        self.motion = spec.get("motion", "push_in")
        self.W, self.H = W, H
        self.vh = H if self.layout == "full" else int(H * float(spec.get("split", 0.44)))
        self.frames = None
        self.focus_y = 0.36
        if self.kind in ("video", "screen"):
            p = subprocess.run(["ffmpeg", "-v", "error", "-i", spec["src"], "-t", str(self.t1 - self.t0 + 0.2), "-vf",
                                f"fps={fps},scale={W}:{self.vh}:force_original_aspect_ratio=increase,crop={W}:{self.vh}",
                                "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
            a = np.frombuffer(p.stdout, np.uint8)
            n = len(a) // (W * self.vh * 3)
            if n == 0:
                raise ValueError(f"could not read video beat {spec['src']}")
            self.frames = a[:n * W * self.vh * 3].reshape(n, self.vh, W, 3)
            self.fps = fps
        else:
            self.img = _cover(Image.open(spec["src"]), W, self.vh)

    def frame(self, t):
        import cv2
        p = min(max((t - self.t0) / (self.t1 - self.t0), 0.0), 1.0)
        if self.frames is not None:
            return self.frames[min(int((t - self.t0) * self.fps), len(self.frames) - 1)]
        ih, iw = self.img.shape[:2]
        if self.motion == "pan":                          # drift sideways at fixed scale
            z, cx, cy = 1.0, iw / 2 + (p - 0.5) * (iw - self.W), ih / 2
        else:                                             # push in
            z, cx, cy = 1.0 + 0.10 * p, iw / 2, ih / 2
        s = z * 1.0
        M = np.float32([[s, 0, self.W / 2 - s * cx], [0, s, self.vh / 2 - s * cy]])
        return cv2.warpAffine(self.img, M, (self.W, self.vh), flags=cv2.INTER_LINEAR)

    def apply(self, frame, t):
        """Composite this beat onto the speaker frame (in place) with a short fade at both ends."""
        a = min(1.0, (t - self.t0) / 0.13, (self.t1 - t) / 0.13)
        v = self.frame(t)
        if self.layout == "full":
            frame[:] = v if a >= 1 else (frame * (1 - a) + v * a).astype(np.uint8)
            return
        H, vh = self.H, self.vh                           # split: speaker slides down under the visual
        top = int(min(max(self.focus_y - 0.30, 0.0), vh / H) * H)     # keep the face in the lower panel
        speaker = frame[top:top + (H - vh)].copy()
        out = frame.copy()
        out[:vh] = v
        out[vh:] = speaker
        out[vh - 3:vh + 3] = 255
        frame[:] = out if a >= 1 else (frame * (1 - a) + out * a).astype(np.uint8)

def plan(style, words, fps, duration=None):
    """Resolve the style's visual beats against the output timeline. Returns (beats, card_specs, notes)."""
    W, H = style["canvas"]["width"], style["canvas"]["height"]
    beats, cards, notes = [], [], []
    for spec in style.get("visuals", []):
        if spec.get("type") != "card" and not spec.get("src"):
            continue                                      # prompted beat with no asset yet (reported by assets.py)
        if "at" in spec:
            t0 = max(0.0, (duration or 0) - float(spec.get("dur", 2.5))) if spec["at"] == "end" else float(spec["at"])
        else:
            t0 = find_time(words, spec["when"])
        if t0 is None:
            notes.append(f'visual skipped, words not found: "{spec["when"]}"')
            continue
        if duration and t0 >= duration - 0.3:
            notes.append(f"visual skipped, {t0:.1f} s is past the end of the reel")
            continue
        t0 += float(spec.get("offset", 0.0))
        spec["_t0"] = round(t0, 3)                         # where it landed, for the editor
        if spec.get("type") == "card":
            cards.append({"text": spec["text"], "t0": t0, "t1": t0 + float(spec.get("dur", 2.2)),
                          "y": spec.get("y", 0.17), "accent": spec.get("accent"), "own": spec.get("own", True),
                          "hook": spec.get("hook")})
        else:
            try:
                beats.append(Beat(spec, t0, W, H, fps))
                beats[-1].focus_y = float(style.get("focus_y", 0.36))
            except Exception as e:
                print(f"visual skipped ({spec.get('src')}): {type(e).__name__}: {e}", flush=True)
                notes.append("a visual could not be read and was skipped")
    beats.sort(key=lambda b: b.t0)
    for a, b in zip(beats, beats[1:]):                    # never overlap two picture beats
        if b.t0 < a.t1:
            a.t1 = b.t0
    return beats, cards, notes
