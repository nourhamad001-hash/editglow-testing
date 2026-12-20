"""Effects on the speaker's picture, frame by frame, for the spoken edit orders.

bw          black and white, eased in and out over a fifth of a second
behind      big words BEHIND the speaker (cut-out): the words are drawn on the background, the speaker stays in front
background  a new background behind the speaker (cut-out)

The cut-out uses Google's MediaPipe selfie segmenter (Apache 2.0, runs on our server). The rough mask is refined on
the picture itself (a guided filter, so hair and shoulders follow real edges) and smoothed from frame to frame so it
does not flicker. When no person is found in a frame, the frame is left as it is rather than showing an empty
background. Cut-out is a paid option; without it, "behind" becomes a normal text card and "background" is skipped."""
import math, os
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


def _model(name):
    env = {"selfie_multiclass_256x256.tflite": "REELFORGE_SEGMENT_MODEL", "selfie_segmenter.tflite": "REELFORGE_SEGMENT_MODEL_LITE"}
    if os.environ.get(env.get(name, "")):
        return os.environ[env[name]]
    for p in (os.path.join(_HERE, "models", name), os.path.join(os.path.dirname(_HERE), "models", name)):
        if os.path.exists(p):
            return p
    return None


def cutout_available():
    if not (_model("selfie_multiclass_256x256.tflite") or _model("selfie_segmenter.tflite")):
        return False
    try:
        from mediapipe.tasks.python import vision  # noqa: F401
        return True
    except Exception:
        return False


def _ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (u * (u * 6 - 15) + 10)


def envelope(t, t0, t1, fade=0.18):
    """0..1: how much an effect from t0 to t1 shows at time t, eased in and out."""
    if t < t0 or t >= t1:
        return 0.0
    return min(_ease((t - t0) / fade), _ease((t1 - t) / fade) if t1 - t < fade else 1.0)


class Segmenter:
    """Person mask (0..1 float32) at the frame's size."""

    def __init__(self):
        self.seg, self.multi = None, False
        path = _model("selfie_multiclass_256x256.tflite")
        self.multi = path is not None
        path = path or _model("selfie_segmenter.tflite")
        if not path:
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions
            self._mp = mp
            self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
                base_options=BaseOptions(model_asset_path=path), running_mode=vision.RunningMode.IMAGE,
                output_confidence_masks=True, output_category_mask=False))
        except Exception as e:
            print(f"cut-out unavailable: {type(e).__name__}: {e}", flush=True)
            self.seg = None

    @property
    def available(self):
        return self.seg is not None

    def rough(self, bgr_small):
        import cv2
        mp = self._mp
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(bgr_small, cv2.COLOR_BGR2RGB)))
        r = self.seg.segment(img)
        cm = r.confidence_masks
        if self.multi:                                     # 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other
            m = 1.0 - cm[0].numpy_view().astype(np.float32)
        else:
            m = cm[0].numpy_view().astype(np.float32)
        return np.clip(m.reshape(bgr_small.shape[:2]), 0.0, 1.0)

    def close(self):
        try:
            if self.seg is not None:
                self.seg.close()
        except Exception:
            pass
        self.seg = None


def guided(I, p, r=8, eps=1e-3):
    """He et al.'s guided filter: the mask p follows the edges of the grey picture I. Both float32, same size."""
    import cv2
    k = (2 * r + 1, 2 * r + 1)
    box = lambda x: cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REFLECT)
    mI, mp_ = box(I), box(p)
    cov = box(I * p) - mI * mp_
    var = box(I * I) - mI * mI
    a = cov / (var + eps)
    b = mp_ - a * mI
    return box(a) * I + box(b)


def backdrop(W, H, accent="#7c4dff", seed=3):
    """A soft studio backdrop: a gradient from the brand colour to deep grey, with a few out-of-focus lights. BGR."""
    import cv2
    from .style import rgb
    r, g, b = rgb(accent)
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    top = np.array([b, g, r], np.float32) * 0.55 + 18
    bot = np.array([22, 20, 24], np.float32)
    img = top * (1 - y) + bot * y
    img = np.repeat(img, W, axis=1)
    rng = np.random.default_rng(seed)
    glow = np.zeros((H, W), np.float32)
    for _ in range(9):
        cx, cy = rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.6) * H
        rad = rng.uniform(0.05, 0.13) * W
        cv2.circle(glow, (int(cx), int(cy)), int(rad), float(rng.uniform(0.25, 0.6)), -1, lineType=cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), W * 0.02)
    img = img + glow[..., None] * np.array([b, g, r], np.float32) * 0.5 + glow[..., None] * 40
    return np.clip(img, 0, 255).astype(np.uint8)


def behind_text_layer(text, W, H, face_zone=None, font_name="Poppins-Black", fill="#FFFFFF", accent=None):
    """The words to put behind the speaker, as a BGRA layer the size of the frame: as big as fits (two lines at most),
    across the frame just above the head, so the head covers only the bottom of the letters and the words still read."""
    from PIL import Image, ImageDraw
    from .render import font, wrap
    from .style import rgb
    words = text.upper().split()[:6]
    if not words:
        return None
    size = H * 0.16
    while True:
        f = font(font_name, size)
        lines = wrap(words, f, W * 0.92)
        widest = max(sum(f.getlength(words[i]) for i in ln) + f.getlength(" ") * (len(ln) - 1) for ln in lines)
        if widest <= W * 0.92 or size < H * 0.05:
            break
        size *= 0.92
    asc, desc = f.getmetrics()
    lh = int((asc + desc) * 0.95)
    block = lh * len(lines)
    top_of_head = (face_zone["y0"] * H) if face_zone else H * 0.18
    y0 = int(min(max(top_of_head - block * 0.78, H * 0.05), H * 0.55))   # the head hides only the bottom of the letters
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for k, ln in enumerate(lines):
        line = " ".join(words[i] for i in ln)
        w = f.getlength(line)
        col = rgb(accent) if (accent and k == len(lines) - 1 and len(lines) > 1) else rgb(fill)
        d.text(((W - w) / 2, y0 + k * lh), line, font=f, fill=col + (255,))
    a = np.array(img)
    return np.ascontiguousarray(a[..., [2, 1, 0, 3]])


class Effects:
    """The effects of one reel on the OUTPUT timeline. fx: [{kind: bw|behind|background, t0, t1, text?}]"""

    def __init__(self, fx, W, H, face_zone=None, accent="#7c4dff", cutout=False, font_name="Poppins-Black"):
        self.W, self.H = W, H
        self.fx = sorted([dict(e) for e in fx or [] if e.get("kind") in ("bw", "behind", "background")
                          and float(e["t1"]) > float(e["t0"])], key=lambda e: e["t0"])
        self.cut = [e for e in self.fx if e["kind"] in ("behind", "background")]
        self.seg = Segmenter() if (cutout and self.cut) else None
        if self.seg is not None and not self.seg.available:
            self.seg = None
        self.layers = {}
        for k, e in enumerate(self.fx):
            if e["kind"] == "behind" and e.get("text"):
                self.layers[k] = behind_text_layer(e["text"], W, H, face_zone, font_name, accent=accent)
        self._bg = backdrop(W, H, accent) if any(e["kind"] == "background" for e in self.fx) else None
        self.prev, self.prev_n = None, -10
        self.stats = {"cutout_frames": 0, "no_person_frames": 0, "flicker_frames": 0, "min_iou": 1.0, "bw_frames": 0}

    @property
    def any(self):
        return bool(self.fx)

    def _mask(self, frame, n_out, new_piece):
        import cv2
        H, W = frame.shape[:2]
        sw = 540 if W >= 540 else W
        sh = int(round(H * sw / W))
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
        rough = self.seg.rough(cv2.resize(small, (256, int(round(256 * sh / sw))), interpolation=cv2.INTER_AREA))
        rough = cv2.resize(rough, (sw, sh), interpolation=cv2.INTER_LINEAR)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        m = np.clip(guided(grey, rough, r=max(4, sw // 70), eps=2e-3), 0.0, 1.0)
        m = np.clip((m - 0.18) / 0.64, 0.0, 1.0)            # a firm edge, a few pixels of soft transition
        if self.prev is not None and n_out == self.prev_n + 1 and not new_piece:
            a, b = self.prev > 0.5, m > 0.5
            inter, union = np.logical_and(a, b).sum(), np.logical_or(a, b).sum()
            iou = inter / union if union else 1.0
            self.stats["min_iou"] = min(self.stats["min_iou"], round(float(iou), 3))
            if iou < 0.85:
                self.stats["flicker_frames"] += 1
            m = 0.65 * m + 0.35 * self.prev              # steadier edges from frame to frame
        self.prev, self.prev_n = m, n_out
        return cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)

    def apply(self, frame, t, n_out, new_piece=False):
        """frame: BGR uint8 (H, W, 3) at output size; returns the frame with the effects on (may be a new array)."""
        import cv2
        if not self.fx:
            return frame
        out = frame
        on = [(k, e, envelope(t, float(e["t0"]), float(e["t1"]))) for k, e in enumerate(self.fx)]
        on = [x for x in on if x[2] > 0]
        if not on:
            return frame
        cut = [x for x in on if x[1]["kind"] in ("behind", "background")]
        if cut and self.seg is not None:
            m = self._mask(out, n_out, new_piece)
            area = float(m.mean())
            self.stats["cutout_frames"] += 1
            if area < 0.02:                                 # nobody in this frame: leave it as it is
                self.stats["no_person_frames"] += 1
            else:
                bg = out.astype(np.float32)
                for k, e, a in cut:
                    if e["kind"] == "background" and self._bg is not None:
                        bg = bg * (1 - a) + self._bg.astype(np.float32) * a
                for k, e, a in cut:
                    lay = self.layers.get(k)
                    if e["kind"] == "behind" and lay is not None:
                        al = lay[..., 3:4].astype(np.float32) / 255.0 * a
                        bg = bg * (1 - al) + lay[..., :3].astype(np.float32) * al
                m3 = m[..., None]
                out = np.clip(out.astype(np.float32) * m3 + bg * (1 - m3), 0, 255).astype(np.uint8)
        for k, e, a in on:
            if e["kind"] == "bw":
                g = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
                out = g if a >= 0.999 else cv2.addWeighted(out, 1.0 - a, g, a, 0.0)
                self.stats["bw_frames"] += 1
        return out

    def close(self):
        if self.seg is not None:
            self.seg.close()
