"""Rendering: text overlays drawn with Pillow, frames composited in numpy, one encode pass.
The renderer reads the source once, keeps only the frames inside KEEP ranges, applies zoom and
overlays per output frame and pipes them to the encoder together with the finished audio mix."""
import bisect, collections, math, os, re, subprocess, threading, numpy as np
from PIL import Image, ImageDraw, ImageFont
from . import sfx as sfxlib
from .media import load_audio, loudness, ffmpeg_cmd
from .style import rgb

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
# Encoder speed. ultrafast: about 3.5x faster than veryfast for a near-identical picture (99% structural match in our
# measurement) and a file about twice as big. Set REELFORGE_X264_PRESET=veryfast for smaller files.
PRESET = os.environ.get("REELFORGE_X264_PRESET", "ultrafast") if os.environ.get("REELFORGE_X264_PRESET", "ultrafast") in (
    "ultrafast", "superfast", "veryfast", "faster", "fast", "medium") else "ultrafast"

def font(name, px):
    p = name if os.path.isabs(name) else os.path.join(FONT_DIR, name + ".ttf")
    return ImageFont.truetype(p, int(px))

# ---------- text ----------
_AR = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")

def text_font(name, px, text):
    """Choose an Arabic font before measuring text, regardless of preset language."""
    if _AR.search(str(text or "")):
        name = "Cairo-Black" if any(x in str(name).lower() for x in ("black", "bold")) else "IBMPlexSansArabic-Regular"
    return font(name, px)

def visual_order(words):
    """Left-to-right drawing order for a line. Arabic lines run right to left; a run of consecutive
    Latin words or numbers inside them keeps its own left-to-right order."""
    if not any(_AR.search(w) for w, _ in words):
        return list(words)
    runs, cur = [], []
    for w in words:
        if _AR.search(w[0]):
            if cur:
                runs.append(cur); cur = []
            runs.append([w])
        else:
            cur.append(w)
    if cur:
        runs.append(cur)
    out = []
    for r in reversed(runs):
        out += r
    return out

def text_image(lines, fnt, stroke=None, stroke_w=0, box=None, pad=(0, 0), radius=0, gap=1.12, box_alpha=1.0):
    """lines: [[(word, hex_color), ...], ...] in reading order -> BGRA uint8 array.
    box_alpha < 1 makes the box behind the words see-through; the letters stay solid."""
    asc, desc = fnt.getmetrics()
    lh, space = int((asc + desc) * gap), fnt.getlength(" ")
    lines = [visual_order(ln) for ln in lines]
    widths = [sum(fnt.getlength(w) for w, _ in ln) + space * (len(ln) - 1) for ln in lines]
    m = stroke_w + 2
    W = int(max(widths)) + 2 * (pad[0] + m)
    H = lh * len(lines) + 2 * (pad[1] + m)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if box:
        d.rounded_rectangle([m, m, W - m, H - m], radius=radius, fill=rgb(box) + (int(round(255 * min(max(box_alpha, 0.0), 1.0))),))
    for li, ln in enumerate(lines):
        x = (W - widths[li]) / 2
        y = m + pad[1] + li * lh + (lh - (asc + desc)) / 2
        for word, col in ln:
            d.text((x, y), word, font=fnt, fill=rgb(col) + (255,),
                   stroke_width=stroke_w, stroke_fill=(rgb(stroke) + (255,)) if stroke and stroke_w else None)
            x += fnt.getlength(word) + space
    a = np.array(img)
    return np.ascontiguousarray(a[..., [2, 1, 0, 3]])       # BGRA

def wrap(words, fnt, max_w, max_lines=2):
    """Greedy wrap of a word list into lines; balances two lines when it has to break."""
    space = fnt.getlength(" ")
    total = sum(fnt.getlength(w) for w in words) + space * (len(words) - 1)
    if total <= max_w or len(words) == 1:
        return [list(range(len(words)))]
    best, bi = None, 1
    for i in range(1, len(words)):
        a = sum(fnt.getlength(w) for w in words[:i]) + space * (i - 1)
        b = sum(fnt.getlength(w) for w in words[i:]) + space * (len(words) - i - 1)
        if best is None or max(a, b) < best:
            best, bi = max(a, b), i
    return [list(range(bi)), list(range(bi, len(words)))]

def clean_caption(w, upper):
    w = re.sub(r"[.,;:]+$", "", w).replace("—", ",")
    return w.upper() if upper else w

# ---------- timeline ----------
def build_phrases(words, max_words, max_chars):
    out, cur = [], []
    def flush():
        if cur:
            out.append(list(cur)); cur.clear()
    for w in words:
        if cur:
            txt = " ".join(x["w"] for x in cur + [w])
            glued = cur[-1]["w"] in ("\u0627\u0644\u0640", "\u0627\u0644")      # Arabic article written apart: keep with its noun
            if not glued and (len(cur) >= max_words or len(txt) > max_chars or w["s"] - cur[-1]["e"] > 0.45
                              or re.search(r"[.!?\u061F]$", cur[-1]["w"])
                              or (w.get("chunk") is not None and w.get("chunk") != cur[-1].get("chunk"))):
                flush()
        cur.append(w)
    flush()
    return out

_CTA_KEY = {   # "comment the word GUIDE" style: the keyword follows, after up to three filler words
    "en": (("comment",), ("the", "word", "keyword", "below", "me")),
    "fr": (("commente", "commentez", "ecris", "ecrivez", "tape", "tapez"), ("le", "mot", "en", "commentaire", "moi")),
    "ar": (("علق", "علقي", "علقوا", "علقو", "اكتبولي", "اكتبوا", "اكتبو", "اكتبلي", "كتبولي", "كتبلي", "كومنت"),
           ("كلمه", "كلمة", "بالتعليقات", "بالتعليق", "بالكومنت", "بالكومنتس", "لي", "عالتعليقات")),
}
_CTA_PLAIN = [   # (language, words said in a row, what the button says)
    ("en", ("follow",), "FOLLOW FOR MORE"), ("en", ("save", "this"), "SAVE THIS"), ("en", ("share", "this"), "SHARE THIS"),
    ("en", ("link", "in", "bio"), "LINK IN BIO"), ("en", ("link", "in", "my", "bio"), "LINK IN BIO"),
    ("en", ("subscribe",), "FOLLOW FOR MORE"),
    ("fr", ("abonne", "toi"), "ABONNE-TOI"), ("fr", ("abonnetoi",), "ABONNE-TOI"), ("fr", ("abonnezvous",), "ABONNEZ-VOUS"),
    ("fr", ("abonnez", "vous"), "ABONNEZ-VOUS"), ("fr", ("suismoi",), "SUIS-MOI"), ("fr", ("suivezmoi",), "SUIVEZ-MOI"),
    ("fr", ("suis", "moi"), "SUIS-MOI"), ("fr", ("suivez", "moi"), "SUIVEZ-MOI"),
    ("fr", ("enregistre",), "ENREGISTRE"), ("fr", ("enregistrez",), "ENREGISTREZ"), ("fr", ("partage",), "PARTAGE"),
    ("fr", ("partagez",), "PARTAGEZ"), ("fr", ("lien", "en", "bio"), "LIEN EN BIO"),
    ("ar", ("تابعوني",), "تابعوني"), ("ar", ("تابعني",), "تابعوني"), ("ar", ("تابعيني",), "تابعوني"),
    ("ar", ("فولو",), "تابعوني"), ("ar", ("احفظ",), "احفظ الفيديو"), ("ar", ("احفظي",), "احفظ الفيديو"),
    ("ar", ("احفظوا",), "احفظ الفيديو"), ("ar", ("احفظو",), "احفظ الفيديو"), ("ar", ("سيفو",), "احفظ الفيديو"),
    ("ar", ("شاركوا",), "شاركوه"), ("ar", ("شاركو",), "شاركوه"), ("ar", ("شيرو",), "شاركوه"),
    ("ar", ("الرابط", "بالبايو"), "الرابط بالبايو"), ("ar", ("اللينك", "بالبايو"), "الرابط بالبايو"),
]

def _cta_tok(w):
    from .takes import norm
    return re.sub(r"[^\w]", "", norm(w))

def find_cta(words, language="en", tail=0.40):
    """The call to action, said in English, French or Arabic -> a button while the line is spoken.
    'comment the word GUIDE' (anywhere in the reel) wins; otherwise follow / save / share / link in bio, said in the
    last part of the reel (tail: fraction of the reel). Returns {"text", "t0", "t1", "keyword"} or None."""
    if not words:
        return None
    toks = [_cta_tok(w["w"]) for w in words]
    langs = [language] if language in _CTA_KEY else []
    langs += [l for l in ("en", "fr", "ar") if l not in langs]
    for lang in langs:
        verbs, fill = _CTA_KEY[lang]
        verbs, fill = {_cta_tok(v) for v in verbs}, {_cta_tok(v) for v in fill}
        for i, t in enumerate(toks):
            if t in verbs:
                j = i + 1
                while j < len(toks) and toks[j] in fill and j - i <= 3:
                    j += 1
                if j < len(toks) and toks[j] and j - i <= 4 and not toks[j].isdigit():
                    kw = re.sub(r"[.,!?؟،\"'«»“”]+", "", words[j]["w"]).strip()
                    if not kw:
                        continue
                    text = {"en": f'COMMENT "{kw.upper()}"', "fr": f"COMMENTE « {kw.upper()} »",
                            "ar": f"اكتب «{kw}» بالتعليقات"}[lang]
                    return {"text": text, "t0": words[i]["s"], "t1": words[j]["e"] + 2.2, "keyword": kw}
    start = words[-1]["e"] * (1.0 - tail)
    for lang in langs:
        for l, seq, label in _CTA_PLAIN:
            if l != lang:
                continue
            seq = [_cta_tok(s) for s in seq]
            for i in range(len(toks) - len(seq) + 1):
                if words[i]["s"] >= start and toks[i:i + len(seq)] == seq:
                    return {"text": label, "t0": words[i]["s"], "t1": words[i + len(seq) - 1]["e"] + 2.4, "keyword": None}
    return None

# ---------- the face stays clear ----------
def _crop(src, canvas, face):
    """The cover-scale and crop reframe_filter applies: (scale, scaled w, scaled h, crop x, crop y) in canvas px."""
    W, H = canvas["width"], canvas["height"]
    f = max(W / src["width"], H / src["height"])
    sw, sh = math.ceil(src["width"] * f / 2) * 2, math.ceil(src["height"] * f / 2) * 2
    x = min(max((face["cx"] if face else 0.5) * sw - W / 2, 0), sw - W)
    y = min(max((face["cy"] * sh - 0.33 * H) if face else (sh - H) / 2, 0), sh - H)
    return f, sw, sh, x, y

def _zoom_peak(zoom):
    z = float((zoom or {}).get("amount", 1.0)) * (1.0 + float((zoom or {}).get("drift", 0.0) or 0.0)) \
        if (zoom or {}).get("mode") in ("punch", "push") else 1.0
    return max(z, float((zoom or {}).get("peak") or 0.0))  # the tightest the camera track ever gets (hook punches included)

def _grow_for_zoom(box, cx, cy, z):
    """box [x0, x1, y0, y1] as it can appear anywhere between no zoom and zoom z around (cx, cy)."""
    if z <= 1.001:
        return box
    def zx(p, c):                                          # zoom_frame crops around the face and scales by z
        o = min(max(c - 0.5 / z, 0.0), 1.0 - 1.0 / z)
        return (p - o) * z
    zb = [zx(box[0], cx), zx(box[1], cx), zx(box[2], cy), zx(box[3], cy)]
    return [min(box[0], zb[0]), max(box[1], zb[1]), min(box[2], zb[2]), max(box[3], zb[3])]

def face_zone(face, src, canvas, zoom=None):
    """Where the speaker's face is on the OUTPUT frame, as fractions {x0, x1, y0, y1}, grown for the zoom
    (punch-in or push), for small movements around the detected position, and by a small margin.
    Mirrors reframe_filter and zoom_frame. None when no face was found."""
    if not face:
        return None
    W, H = canvas["width"], canvas["height"]
    if src and src.get("width") and src.get("height"):
        f, sw, sh, x, y = _crop(src, canvas, face)
        cx, cy, w, h = (face["cx"] * sw - x) / W, (face["cy"] * sh - y) / H, face["w"] * sw / W, face["h"] * sh / H
    else:
        cx, cy, w, h = face["cx"], face["cy"], face["w"], face["h"]
    w, h = w * 1.24, h * 1.24                             # the head moves a little around the detected box
    box = _grow_for_zoom([cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2], cx, cy, _zoom_peak(zoom))
    m = 0.012
    return {"x0": max(0.0, box[0] - m), "x1": min(1.0, box[1] + m), "y0": max(0.0, box[2] - m), "y1": min(1.0, box[3] + m),
            "cx": cx, "cy": cy}

def hand_zones(samples, src, canvas, face, zoom=None, to_out=None, zoom_at=None):
    """Hands seen by the picture check, on the OUTPUT frame and timeline: [(t_out, [{x0, x1, y0, y1}])].
    samples: [(source seconds, [{box: [x, y, w, h] source fractions}])]. to_out: source seconds -> output seconds,
    or None when the time is not in the reel. zoom_at: output seconds -> the camera zoom then (camera_track); without
    it, boxes are grown for the tightest framing like the face. A small margin is added."""
    if not samples or not src or not src.get("width"):
        return []
    W, H = canvas["width"], canvas["height"]
    f, sw, sh, x, y = _crop(src, canvas, face)
    fz = face_zone(face, src, canvas)
    cx, cy = (fz["cx"], fz["cy"]) if fz else (0.5, 0.36)
    z_peak = _zoom_peak(zoom)
    out = []
    for t, hs in samples:
        to = to_out(t) if to_out else t
        if to is None or not hs:
            continue
        zs = []
        z = max(zoom_at(max(0.0, to - 0.15)), zoom_at(to), zoom_at(to + 0.15)) if zoom_at else z_peak
        for h in hs:
            bx, by, bw, bh = h["box"]
            b = [(bx * sw - x) / W, ((bx + bw) * sw - x) / W, (by * sh - y) / H, ((by + bh) * sh - y) / H]
            if zoom_at:                                    # exactly where the zoom puts it (zoom_frame), not grown
                o_x = min(max(cx - 0.5 / z, 0.0), 1.0 - 1.0 / z) if z > 1.001 else 0.0
                o_y = min(max(cy - 0.5 / z, 0.0), 1.0 - 1.0 / z) if z > 1.001 else 0.0
                b = [(b[0] - o_x) * z, (b[1] - o_x) * z, (b[2] - o_y) * z, (b[3] - o_y) * z] if z > 1.001 else b
            else:
                b = _grow_for_zoom(b, cx, cy, z)
            m = 0.02
            b = [max(0.0, b[0] - m), min(1.0, b[1] + m), max(0.0, b[2] - m), min(1.0, b[3] + m)]
            if b[1] > b[0] and b[3] > b[2]:
                zs.append({"x0": b[0], "x1": b[1], "y0": b[2], "y1": b[3]})
        if zs:
            out.append((round(to, 3), zs))
    return out

def fit_clear(h, want, lo, hi, blocked):
    """Centre (px) for something h px tall that wants to sit at `want`, inside [lo, hi], outside every blocked
    (y0, y1) band. Stays put when it is already clear; otherwise the nearest free spot. None if nothing fits."""
    free = [(lo, hi)]
    for b0, b1 in sorted(blocked):
        nxt = []
        for a, b in free:
            if b1 <= a or b0 >= b:
                nxt.append((a, b))
            else:
                if b0 > a:
                    nxt.append((a, b0))
                if b1 < b:
                    nxt.append((b1, b))
        free = nxt
    best = None
    for a, b in free:
        if b - a >= h:
            c = min(max(want, a + h / 2), b - h / 2)
            if best is None or abs(c - want) < abs(best - want):
                best = c
    return best

def zoom_beats(seams, phrase_starts, every, min_gap=1.4):
    """Output times where the framing changes. A cut changes it only when the last change is at least min_gap
    seconds old (the soft cut hides the others); a spoken phrase starts a change when about `every` seconds have
    passed, the interval varying a little each time so the rhythm never feels like a metronome."""
    marks = sorted([(t, 0) for t in seams if t > 1.0] + [(t, 1) for t in phrase_starts if t > 1.0])
    vary = (1.0, 1.25, 0.85, 1.15, 0.95)
    out = []
    for t, is_phrase in marks:
        last = out[-1] if out else 0.0
        if is_phrase:
            if t - last >= every * vary[len(out) % len(vary)]:
                out.append(round(t, 3))
        elif t - last >= min_gap:
            out.append(round(t, 3))
    return out

def place_clear(img, want, lo, hi, blocked, W, cx=None):
    """Moves a text image off the blocked bands (y0, y1, x0, x1 in px), shrinking it a little (down to 75%)
    if no spot fits at full size. cx: its horizontal centre (default: the middle). Returns (img, centre_y, moved, clear)."""
    import cv2
    cx = W / 2 if cx is None else cx
    def across(im):
        return [(b0, b1) for b0, b1, x0, x1 in blocked if not (cx + im.shape[1] / 2 <= x0 or cx - im.shape[1] / 2 >= x1)]
    if not any(not (want + img.shape[0] / 2 <= b0 or want - img.shape[0] / 2 >= b1) for b0, b1 in across(img)):
        return img, want, False, True                     # already clear: leave it where the style puts it
    for sc in (1.0, 0.9, 0.82, 0.75):
        im = img if sc == 1.0 else cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        c = fit_clear(im.shape[0] + 8, want, lo, hi, across(im))
        if c is not None:
            return im, c, True, True
    return img, want, False, False

class Overlay:
    __slots__ = ("t0", "t1", "img", "cx", "cy", "anim", "kind")
    def __init__(self, t0, t1, img, cx, cy, anim="none", kind=""):
        self.t0, self.t1, self.img, self.cx, self.cy, self.anim, self.kind = t0, t1, img, cx, cy, anim, kind

def pill_image(text, fnt, fill, ink, H):
    """A rounded button: the call to action. BGRA."""
    ws = text.split()
    img = text_image([[(w, ink) for w in ws]], fnt, box=fill, pad=(int(H * 0.030), int(H * 0.012)), radius=10 ** 4, box_alpha=1.0)
    return img

def lower_third_image(name, tagline, f_name, f_tag, accent, W, H, alpha=0.62):
    """Name (and a short line under it) with an accent bar on the left, on a see-through dark box. BGRA."""
    pad_x, pad_y, bar = int(H * 0.016), int(H * 0.010), max(4, int(H * 0.0045))
    nm = Image.new("RGBA", (1, 1))
    d = ImageDraw.Draw(nm)
    lines = [(name, f_name, "#FFFFFF")] + ([(tagline, f_tag, "#E8E8E8")] if tagline else [])
    sizes = [(d.textlength(t, font=f), sum(f.getmetrics())) for t, f, _ in lines]
    w = int(min(W * 0.84, max(s[0] for s in sizes) + 2 * pad_x + bar + pad_x // 2))
    h = int(sum(s[1] for s in sizes) * 1.08 + 2 * pad_y)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=int(H * 0.008), fill=(12, 12, 14, int(255 * alpha)))
    d.rectangle([0, int(h * 0.12), bar, int(h * 0.88)], fill=rgb(accent) + (255,))
    y = pad_y
    for (t, f, col), (tw, th) in zip(lines, sizes):
        d.text((bar + pad_x, y), t, font=f, fill=rgb(col) + (255,))
        y += int(th * 1.08)
    a = np.array(img)
    return np.ascontiguousarray(a[..., [2, 1, 0, 3]])

def plan_overlays(style, words, duration, face=None, cards=None, src=None, hands=None, language="en", zoom_at=None):
    """All on-screen graphics for the output timeline. Returns (overlays, sfx_hits, layout_notes).
    House rule: no writing on the face or on the hands. Banner, notes (callouts) and cards move above the head or
    below the chin; captions sit below the chin and step aside when a hand comes up into their place. Boxes behind
    writing are see-through (style boxes.opacity). hands: [(output seconds, [{x0, x1, y0, y1}])] (hand_zones).
    zoom_at: output seconds -> camera zoom (camera_track). With it, the face is kept clear where it really is at
    that moment; without it, where it is at the tightest framing of the whole reel."""
    W, H = style["canvas"]["width"], style["canvas"]["height"]
    safe, notes, ovs, hits = style["safe_area"], [], [], []
    cap, ban, call = style["captions"], style["banner"], style["callouts"]
    bx = style.get("boxes") or {}
    op = float(bx.get("opacity", 0.55))
    avoid_face = bx.get("avoid_face", True)
    zm = style.get("zoom") or {}
    zone = face_zone(face, src, style["canvas"], zm if zoom_at is None else {k: v for k, v in zm.items() if k != "peak"}) \
        if avoid_face else None
    face_band = [(zone["y0"] * H, zone["y1"] * H, zone["x0"] * W, zone["x1"] * W)] if zone else []
    _fz = {}

    def face_at(t0, t1):
        """The face as a blocked band from t0 to t1, at the tightest zoom in that stretch."""
        if not avoid_face or not face:
            return []
        if zoom_at is None:
            return face_band
        z = max([zoom_at(t) for t in np.arange(max(0.0, t0 - 0.2), t1 + 0.21, 0.1)] or [1.0])
        z = max(z, float(zm.get("amount", 1.0)) if zm.get("mode") in ("punch", "push") else 1.0)
        k = round(z, 3)
        if k not in _fz:
            zz = face_zone(face, src, style["canvas"], {"mode": "none", "peak": k})
            _fz[k] = [(zz["y0"] * H, zz["y1"] * H, zz["x0"] * W, zz["x1"] * W)]
        return _fz[k]
    hands = sorted(hands or [], key=lambda h: h[0])
    hand_t = [h[0] for h in hands]

    def hand_band(t0, t1):
        """Hands seen on screen from t0 to t1 (a little either side), as blocked bands in px."""
        i = bisect.bisect_left(hand_t, t0 - 0.25)
        out = []
        while i < len(hands) and hands[i][0] <= t1 + 0.25:
            out += [(z["y0"] * H, z["y1"] * H, z["x0"] * W, z["x1"] * W) for z in hands[i][1]]
            i += 1
        return out

    cap_y = cap["y"]
    if zone:                                              # never put captions on the face
        low = zone["y1"] + 0.05
        if cap_y < low:
            notes.append(f"captions moved from y={cap_y:.2f} to {low:.2f} to clear the face")
            cap_y = low
    cap_y = min(max(cap_y, safe["top"] + 0.05), safe["bottom"] - 0.04)
    if zone and cap_y < zone["y1"] + 0.05:
        notes.append("the face fills the frame: captions could not go fully below it, their box stays see-through")
    cap_top = cap_y * H - cap["size"] * H * 1.3 if cap["enabled"] else safe["bottom"] * H   # writing above the caption band ends here
    over_captions = [tuple(x) for x in style.get("captions_pause") or []]   # (t0, t1): captions pause (a card in their band,
                                                                          # or a screen already showing the words)
    fx_bands = []                                         # words drawn behind the speaker: nothing else on top of them
    for e in style.get("fx") or []:
        if e.get("kind") == "behind" and e.get("text") and (style.get("cutout") or {}).get("enabled"):
            try:
                from . import fx as fxlib
                lay = fxlib.behind_text_layer(e["text"], W, H, face_zone(face, src, style["canvas"], style.get("zoom")),
                                              (style.get("cards") or {}).get("font", "Poppins-Black"))
                rows = np.where(lay[..., 3].max(axis=1) > 0)[0] if lay is not None else []
                if len(rows):
                    fx_bands.append((float(e["t0"]), float(e["t1"]), rows[0] - 0.01 * H, rows[-1] + 0.01 * H))
            except Exception:
                pass

    def busy(t0, t1):
        """What is already on screen from t0 to t1 (other writing, words behind the speaker), as blocked bands."""
        out = [(o.cy - o.img.shape[0] / 2 - 0.006 * H, o.cy + o.img.shape[0] / 2 + 0.006 * H,
                o.cx - o.img.shape[1] / 2, o.cx + o.img.shape[1] / 2) for o in ovs
               if o.kind not in ("caption", "banner") and o.t0 < t1 and o.t1 > t0]
        out += [(b0, b1, 0, W) for f0, f1, b0, b1 in fx_bands if f0 < t1 and f1 > t0]
        return out

    def clear(img, want, label, t0, extra=(), t1=None, cx=None, until=None):
        end = until if until is not None else (t1 if t1 is not None else t0 + 2.5)
        blocked = face_at(t0, end) + list(extra) + hand_band(t0, end) + busy(t0, end)
        im, c, moved, fits = place_clear(img, want, safe["top"] * H, cap_top - 0.01 * H, blocked, W, cx)
        if not fits and t1 is not None and cap["enabled"]:
            # a card says the speaker's own words: it may take the caption band, and the captions pause meanwhile
            im, c, moved, fits = place_clear(img, want, safe["top"] * H, safe["bottom"] * H, blocked, W, cx)
            if fits and c + im.shape[0] / 2 > cap_top - 0.01 * H:
                over_captions.append((t0, t1))
        if moved:
            notes.append(f"{label} at {t0:.1f}s moved off the face and hands")
        elif not fits:
            notes.append(f"{label} at {t0:.1f}s had no clear spot (face or hands nearby); it stays where it reads best")
        return im, c

    if ban["enabled"] and ban["text"].strip():
        f = text_font(ban["font"], ban["size"] * H, ban["text"])
        raw = ban["text"].upper() if ban["uppercase"] else ban["text"]
        lines = []
        for part in raw.split("\n"):
            ws = part.split()
            lines += [[(ws[i], ban["fill"]) for i in ln] for ln in wrap(ws, f, W * 0.80)]
        img = text_image(lines, f, box=ban["box"], pad=(int(H * 0.016), int(H * 0.008)), radius=int(H * 0.012), box_alpha=op)
        img, by = clear(img, max(ban["y"], safe["top"]) * H, "title banner", 0.0, t1=None)
        ovs.append(Overlay(0.0, duration, img, W / 2, by, "fade", "banner"))
        hits.append((0.0, "whoosh"))
    ban_band = [(ovs[0].cy - ovs[0].img.shape[0] / 2 - 0.008 * H, ovs[0].cy + ovs[0].img.shape[0] / 2 + 0.008 * H, 0, W)] if ovs else []

    intro = style.get("intro") or {}
    if intro.get("enabled") and str(intro.get("name") or "").strip() and duration > 4.0:
        # the intro look: who is speaking, slid in from the left for the first seconds, clear of the face and hands
        nf = text_font(intro.get("font") or call["font"], H * 0.030, intro["name"])
        tf = text_font(intro.get("tag_font") or cap["font"], H * 0.021, intro.get("tagline", ""))
        img = lower_third_image(str(intro["name"]).strip()[:40], str(intro.get("tagline") or "").strip()[:60], nf, tf,
                                intro.get("accent") or cap.get("highlight") or "#FFD400", W, H)
        t0 = float(intro.get("at", 0.5))
        for c in cards or []:                             # after a hook line written at the start, not on top of it
            if c.get("hook") and float(c["t0"]) < 0.3:
                t0 = max(t0, float(c["t1"]) + 0.2)
        t1 = t0 + float(intro.get("dur", 3.2))
        cx = W * 0.06 + img.shape[1] / 2
        want = cap_top - img.shape[0] / 2 - 0.02 * H
        img, cy = clear(img, want, "intro name", t0, ban_band, None, cx, until=t1)
        ovs.append(Overlay(t0, min(t1, duration - 0.5), img, cx, cy, "lower", "intro"))
        hits.append((t0, "whoosh"))

    cta_on = (style.get("cta") or {}).get("enabled", call["auto_cta"])
    cta = find_cta(words, language) if cta_on else None
    items = []
    toks = [re.sub(r"[^\w]", "", w["w"].lower()) for w in words]
    for it in call["items"]:                              # {"when": "three steps", "text": "...", "duration": 2.5}
        ph = [re.sub(r"[^\w]", "", t.lower()) for t in it["when"].split()]
        for i in range(len(toks) - len(ph) + 1):
            if toks[i:i + len(ph)] == ph:
                items.append({"text": it["text"], "t0": words[i]["s"],
                              "t1": words[i]["s"] + it.get("duration", 2.5)})
                break
    if cta:
        # the closing look: a solid button that pops in and breathes while the call to action is said
        ct = style.get("cta") or {}
        f = text_font(ct.get("font") or call["font"], float(ct.get("size", 0.036)) * H, cta["text"])
        img = pill_image(cta["text"], f, ct.get("fill") or call["box"], ct.get("ink") or call["fill"], H)
        cy = min(call["y"] * H, cap_top - img.shape[0] / 2 - 0.01 * H) if cap["enabled"] else call["y"] * H
        cy = max(cy, safe["top"] * H + img.shape[0])
        # it says the words being spoken: when there is no clear spot above, it may take the caption band (they pause)
        img, cy = clear(img, cy, "call to action", cta["t0"], ban_band, min(cta["t1"], duration))
        ovs.append(Overlay(cta["t0"], min(cta["t1"], duration), img, W / 2, cy, "pulse", "callout"))
        over_captions.append((cta["t0"], min(cta["t1"], duration)))   # the button says it: no caption repeating it
        hits.append((cta["t0"], "pop"))
    for it in items:
        f = text_font(call["font"], call["size"] * H, it["text"])
        ws = it["text"].split()
        lines = [[(ws[i], call["fill"]) for i in ln] for ln in wrap(ws, f, W * 0.78)]
        img = text_image(lines, f, box=call["box"], pad=(int(H * 0.018), int(H * 0.010)), radius=int(H * 0.014), box_alpha=op)
        cy = call["y"] * H
        if cap["enabled"]:                                # keep the callout clear of the caption band
            cy = min(cy, cap_top - img.shape[0] / 2)
        cy = max(cy, safe["top"] * H + img.shape[0])
        img, cy = clear(img, cy, "note", it["t0"], ban_band)
        ovs.append(Overlay(it["t0"], min(it["t1"], duration), img, W / 2, cy, "pop", "callout"))
        hits.append((it["t0"], "pop"))

    for c in (cards or []):                              # motion-graphic cards: big keyword panels
        cf = style.get("cards", {})
        f = text_font(cf.get("font", cap["font"]), cf.get("size", 0.050) * H, c["text"])
        ws = c["text"].split()
        accent = c.get("accent") or cf.get("accent", "#FFD400")
        lines = [[(ws[i], accent if re.search(r"[A-Za-z0-9=]", ws[i]) else cf.get("fill", "#FFFFFF"))
                  for i in ln] for ln in wrap(ws, f, W * 0.86)]
        img = text_image(lines, f, box=cf.get("box", "#111111"), pad=(int(H * 0.022), int(H * 0.012)),
                         radius=int(H * 0.016), box_alpha=op)
        # only a card of the speaker's own words may take the caption band (AI-written hook lines never do)
        img, cy = clear(img, max(c["y"], safe["top"]) * H + img.shape[0] / 2, "card", c["t0"], ban_band,
                        min(c["t1"], duration) if c.get("own", True) else None)
        ovs.append(Overlay(c["t0"], min(c["t1"], duration), img, W / 2, cy, "slide", "card"))
        hits.append((c["t0"], "pop"))

    if cap["enabled"] and words:
        f = text_font(cap["font"], cap["size"] * H, " ".join(w["w"] for w in words))
        sw = int(round(cap["size"] * H * cap["stroke_width"]))
        phrases = build_phrases(words, cap["max_words"], cap["max_chars"])
        moved_for_hands = 0
        for pi, ph in enumerate(phrases):
            txt = [clean_caption(w["w"], cap["uppercase"]) for w in ph]
            lines_idx = wrap(txt, f, W * 0.84)
            t_end = min(phrases[pi + 1][0]["s"] if pi + 1 < len(phrases) else duration, ph[-1]["e"] + 0.30)
            box_kw = dict(box=cap["box"], pad=(int(H * 0.012), int(H * 0.006)) if cap["box"] else (0, 0),
                          radius=int(H * 0.010), box_alpha=op)
            def state(active):
                lines = [[(txt[i], cap["highlight"] if (i == active or (active is None and (re.search(r"\d", txt[i]) or
                           (cap.get("highlight_latin") and re.search(r"[A-Za-z]", txt[i])))))
                           else cap["fill"]) for i in ln] for ln in lines_idx]
                return text_image(lines, f, stroke=cap["stroke"], stroke_w=sw, **box_kw)
            y = cap_y * H
            hb = hand_band(ph[0]["s"], t_end)
            fb = face_at(ph[0]["s"], t_end) if zoom_at is not None else []
            scale = 1.0
            if hb or fb:                                  # a hand comes up into the caption band (or a zoom brings the
                probe_img = state(None)                   # face down to it): step aside, up or down, but stay low
                others = [(o.cy - o.img.shape[0] / 2 - 0.006 * H, o.cy + o.img.shape[0] / 2 + 0.006 * H,
                           o.cx - o.img.shape[1] / 2, o.cx + o.img.shape[1] / 2)
                          for o in ovs if o.kind != "caption" and o.t0 < t_end and o.t1 > ph[0]["s"]]
                f_low = max([b[1] for b in (fb or face_band)] or [0.0])
                lo = max(f_low + 0.006 * H, cap_y * H - 0.14 * H)
                hi = min(H * 0.94, safe["bottom"] * H + 0.07 * H)
                im, c, moved, fits = place_clear(probe_img, y, lo, hi, (fb or face_band) + hb + others, W)
                if moved and fits:
                    y, scale = c, im.shape[0] / probe_img.shape[0]
                    moved_for_hands += 1
                elif not fits:
                    notes.append(f"caption at {ph[0]['s']:.1f}s could not get fully clear of a hand")
            def sized(img):
                if scale >= 0.999:
                    return img
                import cv2
                return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if cap["mode"] == "phrase":
                ovs.append(Overlay(ph[0]["s"], t_end, sized(state(None)), W / 2, y, cap["animation"], "caption"))
            else:                                         # karaoke / word: one state per spoken word
                for wi, w in enumerate(ph):
                    t1 = ph[wi + 1]["s"] if wi + 1 < len(ph) else t_end
                    ovs.append(Overlay(w["s"], t1, sized(state(wi)), W / 2, y,
                                       cap["animation"] if wi == 0 else "none", "caption"))
        if moved_for_hands:
            notes.append(f"{moved_for_hands} caption(s) moved to stay off the hands")
        if over_captions:                                 # captions wait while a card holds their place
            kept = []
            for o in ovs:
                if o.kind == "caption":
                    for a, b in over_captions:
                        if o.t0 < b and o.t1 > a:
                            if o.t0 < a:
                                o.t1 = a
                            else:
                                o.t0 = max(o.t0, b)
                    if o.t1 - o.t0 < 0.02:
                        continue
                kept.append(o)
            ovs = kept
        for o in ovs:                                     # layout check, reported by QA
            if o.kind == "caption":
                h, w = o.img.shape[:2]
                if w > W * 0.94 or o.cy - h / 2 < safe["top"] * H or o.cy + h / 2 > safe["bottom"] * H + 0.07 * H:
                    notes.append(f"caption at {o.t0:.2f}s is outside the safe area")
    return ovs, hits, notes

def text_on_hands(overlays, hands, W, H):
    """QA: writing that still overlaps a hand on screen: [(kind, t)]. Captions, cards, notes and the intro."""
    out = []
    for o in overlays:
        if o.kind not in ("caption", "card", "callout", "intro"):
            continue
        h, w = o.img.shape[:2]
        x0, x1, y0, y1 = o.cx - w / 2, o.cx + w / 2, o.cy - h / 2, o.cy + h / 2
        for t, zs in hands or ():
            if o.t0 <= t < o.t1 and any(not (x1 <= z["x0"] * W or x0 >= z["x1"] * W or y1 <= z["y0"] * H or y0 >= z["y1"] * H)
                                        for z in zs):
                out.append((o.kind, round(t, 2)))
                break
    return out

# ---------- compositing ----------
_PRE = collections.OrderedDict()                          # overlays shown fully: colour already multiplied by alpha

def _premultiplied(ov):
    """(colour x alpha, 255 - alpha) as uint16 for an overlay at full opacity and size. The few on screen at once are kept."""
    k = id(ov)
    hit = _PRE.get(k)
    if hit is not None and hit[0] is ov:
        _PRE.move_to_end(k)
        return hit[1], hit[2]
    a = ov[..., 3:4].astype(np.uint16)
    pre, inv = ov[..., :3].astype(np.uint16) * a, 255 - a
    _PRE[k] = (ov, pre, inv)
    while len(_PRE) > 12:
        _PRE.popitem(last=False)
    return pre, inv

def blend(frame, ov, cx, cy, alpha=1.0, scale=1.0):
    import cv2
    if alpha >= 1.0 and scale == 1.0:
        h, w = ov.shape[:2]
        x, y = int(round(cx - w / 2)), int(round(cy - h / 2))
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x0 >= x1 or y0 >= y1:
            return
        pre, inv = _premultiplied(ov)
        roi = frame[y0:y1, x0:x1]
        roi[:] = ((roi * inv[y0 - y:y1 - y, x0 - x:x1 - x] + pre[y0 - y:y1 - y, x0 - x:x1 - x]) // 255).astype(np.uint8)
        return
    if scale != 1.0:
        ov = cv2.resize(ov, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = ov.shape[:2]
    x, y = int(round(cx - w / 2)), int(round(cy - h / 2))
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    o = ov[y0 - y:y1 - y, x0 - x:x1 - x]
    a = (o[..., 3:4].astype(np.uint16) * int(alpha * 256)) >> 8
    roi = frame[y0:y1, x0:x1]
    roi[:] = ((roi.astype(np.uint16) * (255 - a) + o[..., :3].astype(np.uint16) * a) // 255).astype(np.uint8)

def _filter_path(p):
    """A file path as an ffmpeg filter option value. Single-quoted, ffmpeg's own documented way to make a
    filtergraph option literal: the drive-letter colon, spaces, parentheses and commas in a real path (e.g.
    "C:\\Users\\name\\Downloads\\app (1)\\grade.cube") are all then read as-is, not as filtergraph syntax.
    Only a literal quote inside the path needs its own escape ('\\'' closes, escapes, reopens the quote)."""
    s = str(p).replace("\\", "/")                          # ffmpeg accepts forward slashes on Windows too
    return "'" + s.replace("'", "'\\''") + "'"

def reframe_filter(src, canvas, face, native=False, pre=None):
    """Cover-scale the source to the canvas and crop around the speaker.
    native=True (a source smaller than the canvas): crop the same area at the source's own size and let the renderer
    enlarge it once, together with the zoom, instead of enlarging every frame twice. pre: a filter applied to the
    recording first (the colour table). Returns (filter, width, height)."""
    W, H = canvas["width"], canvas["height"]
    rate = canvas.get("fps_str") or canvas["fps"]
    head = f"fps={rate}," + (f"{pre}," if pre else "")
    f = max(W / src["width"], H / src["height"])
    sw, sh = int(math.ceil(src["width"] * f / 2) * 2), int(math.ceil(src["height"] * f / 2) * 2)
    cx = face["cx"] if face else 0.5
    x = int(min(max(cx * sw - W / 2, 0), sw - W))
    y = int(min(max((face["cy"] * sh - 0.33 * H) if face else (sh - H) / 2, 0), sh - H))
    if (sw, sh) == (src["width"], src["height"]) == (W, H):  # same size (keep my timing): no scaling at all
        return head + "setsar=1", W, H
    if not native:
        return head + f"scale={sw}:{sh},crop={W}:{H}:{x}:{y},setsar=1", W, H
    cw, ch = min(src["width"], int(round(W / f / 2) * 2)), min(src["height"], int(round(H / f / 2) * 2))
    x0 = int(min(max(round(x / f), 0), src["width"] - cw))
    y0 = int(min(max(round(y / f), 0), src["height"] - ch))
    return head + f"crop={cw}:{ch}:{x0}:{y0},setsar=1", cw, ch

def zoom_frame(frame, z, fx, fy, out=None):
    """Zoom in by z around (fx, fy). out=(W, H): also enlarge to that size in the same single resize.
    The crop is placed to a fraction of a pixel (an integer crop a little larger than needed is enlarged, then the
    exact window is taken at output resolution), so slow zooms and the camera float glide instead of stepping."""
    import cv2
    H, W = frame.shape[:2]
    OW, OH = out or (W, H)
    if z <= 1.0005 and (OW, OH) == (W, H):
        return frame
    z = max(z, 1.0)
    cw, ch = W / z, H / z
    x0 = min(max(fx * W - cw / 2, 0.0), W - cw)
    y0 = min(max(fy * H - ch / 2, 0.0), H - ch)
    sx, sy = OW / cw, OH / ch
    xi, yi = int(math.floor(x0)), int(math.floor(y0))
    xe, ye = min(W, int(math.ceil(x0 + cw)) + 1), min(H, int(math.ceil(y0 + ch)) + 1)
    rw, rh = max(OW, int(math.ceil((xe - xi) * sx))), max(OH, int(math.ceil((ye - yi) * sy)))
    grow = sx > 1.02                                       # enlarging: cubic keeps it as sharp as ffmpeg's scale
    big = cv2.resize(frame[yi:ye, xi:xe], (rw, rh), interpolation=cv2.INTER_CUBIC if grow else cv2.INTER_LINEAR)
    ox = min(max(int(round((x0 - xi) * sx)), 0), rw - OW)
    oy = min(max(int(round((y0 - yi) * sy)), 0), rh - OH)
    return big[oy:oy + OH, ox:ox + OW]

def _ease(u):
    """Smootherstep: starts and lands gently, like a hand on a zoom ring."""
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (u * (u * 6 - 15) + 10)

def camera_track(zm, keeps, fps, events=(), seams=()):
    """The camera for every output frame: (z, dx, dy). z is the zoom; dx, dy shift the framing (fractions of the frame).
    punch: the framing changes at the beats (zm["beats"], output seconds) to one of four levels between wide and
    zm["amount"], never the same twice in a row, each change eased over 0.3 s at a cut or 0.55 s mid-phrase, with a
    slow drift in between. push: a slow eased push in, then out, alternating piece by piece (never a jump at a cut).
    float (all modes but none): a slow, irregular sway of a few pixels, like a camera operator breathing.
    events: hook moments, [{"kind": "interrupt"|"rehook", "t": seconds, "dur": seconds}]."""
    n = sum(fe - fs for fs, fe in keeps)
    mode = zm.get("mode", "punch")
    z = np.ones(n)
    dx, dy = np.zeros(n), np.zeros(n)
    if n == 0 or (mode == "none" and not any(e.get("kind") in ("hold", "punch", "wide") for e in events or ())):
        return z, dx, dy                                   # spoken zoom orders still zoom when the rhythm is off
    t = np.arange(n) / fps
    a = max(0.0, float(zm.get("amount", 1.08)) - 1.0)
    drift = float(zm.get("drift", 0.0) or 0.0)
    fl = float(zm.get("float", 0.0) or 0.0) if mode != "none" else 0.0
    base = 1.0 + 3.0 * fl                                  # room for the sway even at the widest framing
    if mode == "punch":
        beats = sorted(float(b) for b in (zm.get("beats") or []))
        if zm.get("beats") is None:                        # older specs: a change at every cut
            beats = [x for x in seams if x > 0.05]
        levels, seq, r = [0.0, 0.45 * a, 0.75 * a, a], [0.0], int(zm.get("seed", 7)) * 7919 + n
        for _ in beats:                                    # alternate wide and close, with some surprise
            r = (r * 1103515245 + 12345) & 0x7fffffff
            close = seq[-1] < 0.6 * a
            pool = [l for l in levels if (l >= 0.6 * a) == close and l != seq[-1]] or [l for l in levels if l != seq[-1]]
            seq.append(pool[r % len(pool)])
        cut = [any(abs(b - x) < 1.5 / fps for x in seams) for b in beats]
        k, start, frm, T, val = 0, 0.0, 1.0, 0.0, 1.0
        for i in range(n):
            ti = t[i]
            while k < len(beats) and beats[k] <= ti:
                frm, start, T = val, beats[k], 0.3 if cut[k] else 0.55
                k += 1
            end = beats[k] if k < len(beats) else n / fps
            seg0 = beats[k - 1] if k else 0.0
            target = (1.0 + seq[k]) * (1.0 + drift * _ease((ti - seg0) / max(end - seg0, 0.1)))
            val = frm + (target - frm) * _ease((ti - start) / T) if T and ti - start < T else target
            z[i] = val
    elif mode == "push":
        o = 0
        for k, (fs, fe) in enumerate(keeps):
            m = fe - fs
            u = np.array([_ease(j / max(m - 1, 1)) for j in range(m)])
            z[o:o + m] = 1.0 + a * (u if k % 2 == 0 else 1.0 - 0.7 * u)
            o += m
    wide = []
    for ev in events or ():                               # hook moments and spoken orders ride on top of the rhythm
        t0, d = float(ev.get("t", 0)), float(ev.get("dur", 0.5))
        kind = ev.get("kind")
        if kind in ("interrupt", "punch"):                 # a fast, deliberate punch: 0.1 s in, hold, 0.35 s out
            up, hold, down, amt = 0.10, max(0.35, d), 0.35, float(ev.get("amt", 0.10))
        elif kind == "hold":                               # "zoom in": eases in fast and stays until "back to normal"
            up, hold, down, amt = 0.25, max(0.0, d - 0.25), 0.35, float(ev.get("amt", 0.16))
        elif kind == "wide":                               # "zoom out": back to the widest framing, then the rhythm resumes
            up, hold, down, amt = 0.3, max(0.0, d - 0.3), 0.4, 0.0
        else:                                              # rehook: a slow lean in while the line lands
            up, hold, down, amt = 0.7, max(0.6, d), 0.6, 0.05
        u = t - t0
        env = np.where(u < 0, 0.0, np.where(u < up, [_ease(x / up) for x in u], np.where(u < up + hold, 1.0,
                       np.where(u < up + hold + down, [1.0 - _ease((x - up - hold) / down) for x in u], 0.0))))
        if kind == "wide":
            wide.append(env)
        else:
            z *= 1.0 + amt * env
    for env in wide:
        z = z + (1.0 - z) * env
    if fl:
        dx = fl * (np.sin(2 * np.pi * t / 6.7 + 0.4) + 0.45 * np.sin(2 * np.pi * t / 2.9 + 1.3))
        dy = fl * 0.8 * (np.sin(2 * np.pi * t / 8.3 + 2.1) + 0.35 * np.sin(2 * np.pi * t / 3.7))
    return z * base, dx, dy

def join_audio(x, keeps, spf, sr, xfade=0.024):
    """The kept pieces end to end, in sync with the picture (piece k starts exactly where its first frame does).
    Each join is a short equal-power crossfade (24 ms): the end of one piece runs a few milliseconds past its cut
    while the next one fades in from a few milliseconds before its own, so the room sound never drops out and the
    join is not heard. The very start and end get a 4 ms fade."""
    n = sum(fe - fs for fs, fe in keeps) * spf
    out = np.zeros(n, np.float32)
    h = int(sr * xfade / 2)
    edge = int(sr * 0.004)
    t = np.linspace(0, 1, 2 * h, dtype=np.float32) if h else np.zeros(0, np.float32)
    fin, fout = np.sin(t * np.pi / 2), np.cos(t * np.pi / 2)
    pos = 0
    for k, (fs, fe) in enumerate(keeps):
        a, b = fs * spf, fe * spf
        pre = h if k > 0 else 0                           # reach back/forward past the cut only at inner joins
        post = h if k + 1 < len(keeps) else 0
        seg = np.zeros(b - a + pre + post, np.float32)
        lo, hi = max(0, a - pre), min(len(x), b + post)
        if hi > lo:
            seg[lo - (a - pre):hi - (a - pre)] = x[lo:hi]
        if pre:
            seg[:2 * h] *= fin
        else:
            seg[:edge] *= np.linspace(0, 1, edge, dtype=np.float32)
        if post:
            seg[-2 * h:] *= fout
        else:
            seg[-edge:] *= np.linspace(1, 0, edge, dtype=np.float32)
        o0 = pos - pre
        s0 = max(0, -o0)
        o1 = min(n, o0 + len(seg))
        out[o0 + s0:o1] += seg[s0:o1 - o0]
        pos += b - a
    return out

VOICE_CLEAN = {   # ffmpeg chains for "Voice": rumble out, steady background noise down, harsh s sounds softened
    "clean": "highpass=f=75,afftdn=nr=10:nf=-42:tn=1,deesser=i=0.25",
    "strong": "highpass=f=85,afftdn=nr=18:nf=-38:tn=1,deesser=i=0.35",
}

def _lufs_of(x, sr, path):
    import soundfile as sf
    sf.write(path, x, sr)
    try:
        return loudness(path)
    finally:
        os.remove(path)

def _soft_limit(v, thr=0.80, ceil=0.89):
    over = np.abs(v) > thr
    v[over] = np.sign(v[over]) * (thr + (ceil - thr) * np.tanh((np.abs(v[over]) - thr) / (ceil - thr)))
    return v

def master(mix, sr, target, tmp):
    """The finished mix to the target loudness (integrated LUFS), peaks kept under -1 dBFS. Two measured passes."""
    for _ in range(2):
        m = _lufs_of(mix, sr, tmp)
        if m["lufs"] is None or m["lufs"] < -70:
            break
        g = target - m["lufs"]
        if abs(g) < 0.2:
            break
        mix = _soft_limit(mix * 10 ** (g / 20))
    return np.clip(mix, -0.89, 0.89)

def _undelay(y, x, sr, max_ms=120):
    """Noise reduction works on blocks and delays the sound a little (about 25 ms): line the cleaned voice y back up
    with the original x, to the sample, so the voice stays on the lips."""
    n = min(len(x), len(y), sr * 20)
    if n < sr:
        return y
    a, b = x[:n].astype(np.float64), y[:n].astype(np.float64)
    m = 1 << int(math.ceil(math.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(b, m) * np.conj(np.fft.rfft(a, m)), m)
    L = int(sr * max_ms / 1000)
    lags = np.concatenate([c[:L + 1], c[-L:]])
    k = int(np.argmax(lags))
    lag = k if k <= L else k - len(lags)
    if lag > 0:
        y = np.concatenate([y[lag:], np.zeros(lag, np.float32)])
    elif lag < 0:
        y = np.concatenate([np.zeros(-lag, np.float32), y[:lag]])
    return y.astype(np.float32)

def apply_music(mix, v, sr, mus, energy="calm"):
    """Adds the music -- the account's own uploaded track, or the soft bed made on our server -- to mix,
    at a level set relative to v's own loudness, with the chosen fades and ducking. v is the "voice" the
    music ducks under and levels against; for a format with no voice (Split Screen) pass silence of the
    output's length and ducking has nothing to react to, so level_db alone sets the volume.
    Shared by the reel pipeline (build_audio) and the Split Screen renderer, so a change to fades,
    ducking or the starting-point maths only has to be made, and tested, once."""
    mp = mus.get("path")
    mu = None
    if mp and os.path.exists(mp):
        raw = load_audio(mp, sr)
        if len(raw):
            # "choosing the starting point": begin this many seconds into the file, wrapping back to its
            # start once the reel runs past the end of it, rather than cutting to silence.
            start = max(0.0, float(mus.get("start", 0.0) or 0.0))
            off = int(start * sr) % len(raw)
            raw = np.concatenate([raw[off:], raw[:off]])
            mu = np.tile(raw, int(math.ceil(len(mix) / len(raw))))[:len(mix)]
    elif mus.get("bed"):                                   # the soft bed made on our server
        from . import music as musiclib
        mu = musiclib.bed(len(mix) / sr, sr, mus.get("energy") or energy, int(mus.get("seed", 1)))
    if mu is not None and len(mu):
        mu = mu[:len(mix)].astype(np.float32).copy()
        vr = float(np.sqrt(np.mean(v[np.abs(v) > 0.02] ** 2))) if np.any(np.abs(v) > 0.02) else 0.1
        # the music's own level, set relative to the voice's loudness (not an absolute number): turning the
        # voice up or down later never buries it or lets it fight the voice for room.
        mu = mu * (vr * 10 ** (float(mus.get("level_db", -24)) / 20) / (float(np.sqrt(np.mean(mu ** 2))) + 1e-9))
        if mus.get("duck", True):
            from . import music as musiclib
            mu = musiclib.duck(mu, np.concatenate([v, np.zeros(max(0, len(mu) - len(v)), np.float32)]), sr,
                               float(mus.get("under_db", -9.0)))
        fade_in = min(max(0.0, float(mus.get("fade_in", 0.0) or 0.0)) * sr, len(mu))
        fade_out = min(max(0.0, float(mus.get("fade_out", 0.8) or 0.0)) * sr, len(mu) - fade_in)
        fi, fo = int(fade_in), int(fade_out)
        if fi > 0:
            mu[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
        if fo > 0:
            mu[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
        mix[:len(mu)] += mu
    return mix

def build_audio(src_path, keeps, fps, style, hits, out_wav, sr=48000, keep_timing=False, frames=None):
    """Cut the voice from the same frame numbers as the picture, declick every join, clean and level it, add the
    sound effects and the music bed under the voice, then bring the whole mix to the loudness target.
    keep_timing: the recording's own sound from its first to its last frame, nothing cut (frames: how many)."""
    import soundfile as sf
    au = style.get("audio") or {}
    vc = (style.get("voice") or {}).get("clean", "clean")
    x = load_audio(src_path, sr)
    if VOICE_CLEAN.get(vc):
        x = _undelay(load_audio(src_path, sr, VOICE_CLEAN[vc]), x, sr)
    if keep_timing:
        n = int(round((frames or sum(fe - fs for fs, fe in keeps)) * sr / fps))
        v = np.zeros(n, np.float32)
        v[:min(n, len(x))] = x[:n]
        e = int(sr * 0.004)
        if n > 2 * e:
            v[:e] *= np.linspace(0, 1, e, dtype=np.float32)
            v[-e:] *= np.linspace(1, 0, e, dtype=np.float32)
    else:
        spf = sr // int(round(fps))
        v = join_audio(x, keeps, spf, sr)
    tmp = out_wav + ".measure.wav"
    target = float(au.get("target_lufs", -14.0))
    m = _lufs_of(v, sr, tmp)
    if m["lufs"] is not None and m["lufs"] > -60:
        v = v * 10 ** ((target - m["lufs"]) / 20)
    v = _soft_limit(v)                                     # soft knee so the gain never clips
    ec = float((style.get("end_card") or {}).get("dur", 0) or 0) if not keep_timing else 0.0
    spf_ec = int(round(sr / fps))
    mix = np.concatenate([v, np.zeros(int(round(ec * fps)) * spf_ec, np.float32)]) if ec > 0 else v.copy()
    if ec > 0 and style["sfx"]["enabled"]:
        hits = list(hits) + [(len(v) / sr, "whoosh")]       # the closing card comes in on a soft whoosh
    vpeak = float(np.percentile(np.abs(v), 99.9)) or 0.5
    placed = []
    if style["sfx"]["enabled"]:
        for t, name in hits:
            s = sfxlib.KIT[name](sr) * vpeak * 10 ** (style["sfx"]["level_db"] / 20)
            i = int(t * sr)
            if 0 <= i < len(mix):
                mix[i:i + len(s)] += s[:len(mix) - i]
                placed.append({"t": round(t, 2), "sfx": name})
    mix = apply_music(mix, v, sr, style.get("music") or {}, style.get("energy") or "calm")
    mix = master(mix, sr, target, tmp)
    # a tenth of a second of silence after the end: the picture is then the shorter stream, so the encoder's
    # "-shortest" never trims the last frame
    mix = np.concatenate([mix, np.zeros(int(0.1 * sr), np.float32)])
    sf.write(out_wav, mix.astype(np.float32), sr)
    return placed

def _anim(o, t, H):
    """(alpha, scale, dy px, dx px) of an overlay at time t."""
    age, left, a, sc, dy, dx = t - o.t0, o.t1 - t, 1.0, 1.0, 0.0, 0.0
    if o.anim == "pop" and age < 0.10:
        sc = 0.86 + 0.14 * (1 - (1 - age / 0.10) ** 2)
    elif o.anim == "fade" and age < 0.25:
        a = age / 0.25
    elif o.anim == "slide":                                # rise in, breathe, fade out
        if age < 0.22:
            e = 1 - (1 - age / 0.22) ** 3
            a, dy = e, (1 - e) * 0.03 * H
        sc = 1.0 + 0.02 * min(age, 3.0) / 3.0
        if left < 0.15:
            a = max(0.0, left / 0.15)
    elif o.anim == "pulse":                                # the call to action: pops in, then breathes gently
        if age < 0.14:
            sc = 0.80 + 0.20 * (1 - (1 - age / 0.14) ** 2)
        else:
            sc = 1.0 + 0.035 * (0.5 - 0.5 * math.cos(2 * math.pi * (age - 0.14) / 0.9))
        if left < 0.18:
            a = max(0.0, left / 0.18)
    elif o.anim == "lower":                                # the intro name slides in from the left, fades out
        w = o.img.shape[1]
        if age < 0.35:
            e = 1 - (1 - age / 0.35) ** 3
            a, dx = e, -(1 - e) * (o.cx + w / 2)
        if left < 0.3:
            a = max(0.0, left / 0.3)
    return a, sc, dy, dx

def _text_frame_layout(overlays, t, W, H, safe, full=False, seam=None):
    """Keep the actual animated caption and banner rectangles apart, including split-screen overrides.

    Only coordinates are stored here, never extra image copies. If two oversized text blocks
    cannot both fit, keep speech readable and temporarily omit the banner for that frame.
    """
    active = []
    for o in overlays:
        if not (o.t0 <= t < o.t1) or (full and o.kind in ("card", "intro")):
            continue
        if seam is not None and o.kind in ("card", "intro"):
            continue
        a, sc, dy, dx = _anim(o, t, H)
        if a > 0.0:
            active.append([o, a, sc, o.cx + dx,
                           (seam if seam is not None and o.kind == "caption" else o.cy) + dy, dy])
    banners = [item for item in active if item[0].kind == "banner"]
    if not banners:
        return active
    gap = max(4.0, 0.012 * H)
    hidden = set()
    for item in active:
        o, a, sc, x, y, dy = item
        if o.kind != "caption":
            continue
        half_h, half_w = o.img.shape[0] * sc / 2, o.img.shape[1] * sc / 2
        bands = []
        for b, ba, bs, bx, by, _ in banners:
            if id(b) in hidden:
                continue
            bh, bw = b.img.shape[0] * bs / 2, b.img.shape[1] * bs / 2
            if x + half_w + gap > bx - bw and x - half_w - gap < bx + bw:
                bands.append((by - bh - gap, by + bh + gap, b))
        if not any(y + half_h > lo and y - half_h < hi for lo, hi, _ in bands):
            continue
        lo, hi = safe["top"] * H, safe["bottom"] * H
        # Prefer the original planned caption position when a split divider caused the clash.
        wanted = o.cy + dy
        clear_y = fit_clear(2 * half_h + 4, wanted, lo, hi, [(a, b) for a, b, _ in bands])
        if clear_y is not None:
            item[4] = clear_y
        else:
            hidden.update(id(b) for _, _, b in bands)
    return [item for item in active if id(item[0]) not in hidden]

def render(src_path, src, out_path, keeps, style, overlays, face, wav_path, beats=(), stats=None):
    """Picture: reads the recording once, keeps the frames inside `keeps`, applies the camera, the effects, the
    visuals and the writing, and pipes every frame to the encoder with the finished sound.
    stats: a dict filled with what the effects did (for the checks and the edit notes)."""
    from . import fx as fxlib
    canvas = style["canvas"]
    W, H, fps = canvas["width"], canvas["height"], canvas["fps"]
    rate = str(canvas.get("fps_str") or fps)
    native = max(W / src["width"], H / src["height"]) > 1.0          # a small source: enlarge once, in Python, with the zoom
    vf, DW, DH = reframe_filter(src, canvas, face, native, (style.get("grade") or {}).get("filter"))
    grade_dir = (style.get("grade") or {}).get("dir") or None   # "grade.cube" in the filter above is a bare
    def decoder(start_frame):                              # job-local name; this is the folder it resolves in --
        seek = ["-ss", f"{start_frame / fps:.4f}"] if start_frame > 0 else []   # no path-escaping landmines
        return_src = os.path.abspath(str(src_path))        # stays absolute: a changed cwd must not break "-i"
        p = subprocess.Popen(ffmpeg_cmd(["ffmpeg", "-v", "error"] + seek + ["-i", return_src, "-an", "-vf", vf, "-f", "rawvideo",
                              "-pix_fmt", "bgr24", "-"]), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             bufsize=DW * DH * 3, cwd=grade_dir)
        err_chunks = collections.deque(maxlen=16)          # last 64 KiB, drained continuously so a full stderr pipe never
        def _drain():                                      # blocks ffmpeg's own stdout (and so our frame reads)
            try:
                while True:
                    chunk = p.stderr.read(4096)
                    if not chunk:
                        break
                    err_chunks.append(chunk)
            except Exception:
                pass
        th = threading.Thread(target=_drain, daemon=True)
        th.start()
        p.err_chunks, p.err_thread = err_chunks, th
        return p
    enc = subprocess.Popen(ffmpeg_cmd(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", rate, "-i", "-", "-i", wav_path, "-c:v", "libx264", "-preset", PRESET,
                            "-crf", "19", "-pix_fmt", "yuv420p", "-g", str(int(round(fps))), "-c:a", "aac", "-b:a", "192k",
                            "-ac", "2", "-movflags", "+faststart", "-shortest", str(out_path)]),
                           stdin=subprocess.PIPE)
    total = sum(fe - fs for fs, fe in keeps)
    zm = style["zoom"]
    fz = face_zone(face, src, canvas)
    fx, fy = (fz["cx"], fz["cy"]) if fz else (0.5, float(style.get("focus_y", 0.36)))
    cut_at, o = [], 0                                       # output frame where each piece starts
    for fs, fe in keeps:
        cut_at.append(o); o += fe - fs
    ztrack, dxs, dys = camera_track(zm, keeps, fps, style.get("hook_events") or (), [c / fps for c in cut_at[1:]])
    co = style.get("cutout") or {}
    effects = fxlib.Effects(style.get("fx") or [], W, H, face_zone(face, src, canvas, zm),
                            accent=(style.get("screens") or {}).get("accent") or style["captions"].get("highlight") or "#7c4dff",
                            cutout=bool(co.get("enabled")), font_name=(style.get("cards") or {}).get("font", "Poppins-Black"))
    tr = style.get("transitions") or {}
    soft = int(tr.get("frames", 4)) if tr.get("cut", "soft") == "soft" else 0
    held, fading = None, 0
    pb = style["progress_bar"]
    order = sorted(overlays, key=lambda o: {"banner": 0, "card": 1, "intro": 2, "caption": 3, "callout": 4}.get(o.kind, 1))
    flashes = [float(x) for x in style.get("flash_at", [])]
    runs = []                                              # in-order stretches; a teaser played first starts its own
    for i, (fs, fe) in enumerate(keeps):
        if runs and fs >= runs[-1][-1][2]:
            runs[-1].append((i, fs, fe))
        else:
            runs.append([(i, fs, fe)])
    n_out, size, last_out = 0, DW * DH * 3, None
    bufs, bi = (bytearray(size), bytearray(size)), 0      # two reusable frame buffers, no copy per frame: the last frame
    try:                                                   # shown stays intact while the next one is read
     for run in runs:
      dec = decoder(run[0][1])
      n_src, j = run[0][1], 0
      run_end = run[-1][2]
      while j < len(run):
        buf, bi = bufs[bi], bi ^ 1
        if dec.stdout.readinto(buf) < size:
            break
        ki, fs, fe = run[j]
        if n_src >= fe:
            j += 1
            if j >= len(run):
                break
            ki, fs, fe = run[j]
        if fs <= n_src < fe:
            frame = np.frombuffer(buf, np.uint8).reshape(DH, DW, 3)
            t = n_out / fps
            frame = zoom_frame(frame, float(ztrack[n_out]), fx + float(dxs[n_out]), fy + float(dys[n_out]), (W, H))
            if effects.any:
                frame = effects.apply(np.ascontiguousarray(frame), t, n_out, n_src == fs)
            if n_src == fs and held is not None and soft and not any(abs(t - ft) < 0.05 for ft in flashes):
                fading = soft                              # a new piece: dissolve out of the last frame of the one before
            if fading:
                import cv2
                a = (soft - fading + 1) / (soft + 1)
                frame = cv2.addWeighted(held, 1.0 - a, np.ascontiguousarray(frame), a, 0.0)
                fading -= 1
            if n_src == fe - 1 and soft:
                held = np.array(frame, copy=True)          # before any writing is drawn, so text never ghosts
            full, seam = False, None
            for b in beats:
                if t >= b.t1 and hasattr(b, "close"):
                    b.close()
                if b.t0 <= t < b.t1:
                    if not frame.flags.writeable:
                        frame = np.array(frame, copy=True)
                    b.apply(frame, t)
                    full = b.layout == "full"
                    seam = None if full else b.vh              # split: captions ride on the divider
            for o, a, sc, x, y, _ in _text_frame_layout(order, t, W, H, style["safe_area"], full, seam):
                if not frame.flags.writeable:
                    frame = np.array(frame, copy=True)
                blend(frame, o.img, x, y, a, sc)
            if pb["enabled"]:
                hgt = max(2, int(pb["height"] * H))
                if not frame.flags.writeable:
                    frame = np.array(frame, copy=True)
                frame[H - hgt:, :int(W * (n_out + 1) / total)] = rgb(pb["color"])[::-1]
            for ft in flashes:                             # short white flash where the teaser hands over
                if 0 <= t - ft < 0.12:
                    a = 0.85 * (1 - (t - ft) / 0.12)
                    frame = (frame * (1 - a) + 255 * a).astype(np.uint8)
            frame = np.ascontiguousarray(frame)
            enc.stdin.write(memoryview(frame).cast("B"))
            last_out = frame
            n_out += 1
        n_src += 1
      short = (run_end - n_src) > 2                         # tolerate the expected one-frame-short tail at end of file
      dec.kill()
      dec.err_thread.join(timeout=3.0)                      # the drain thread already has everything; just wait for it
      dec_err = b"".join(dec.err_chunks)
      dec_rc = dec.wait()
      if short:
          detail = dec_err.decode("utf-8", "replace").strip().replace("/", "-")
          where = f"source frame {run[0][1]} to {run_end}"
          raise ValueError(
              "export stopped short while reading a clip section (" + where + "): only reached frame " +
              str(n_src) + " of " + str(run_end) + " (ffmpeg exit code " + str(dec_rc) + ")" +
              (": " + detail if detail else ", and ffmpeg reported no error text")
          )
    finally:
        import sys
        effects.close()
        for beat in beats:
            if hasattr(beat, "close"):
                beat.close()
        if sys.exc_info()[0] is not None:
            for proc in (locals().get("dec"), enc):
                if proc is not None:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                    for pipe in (proc.stdin, proc.stdout, proc.stderr):
                        if pipe is not None:
                            try:
                                pipe.close()
                            except (OSError, BrokenPipeError):
                                pass
    if total > 0 and n_out < max(1, int(round(0.9 * total))):
        raise ValueError(
            "export produced only " + str(n_out) + " of " + str(total) + " expected frames (more than 10 percent short)"
        )
    ec = style.get("end_card") or {}
    if ec.get("image") and os.path.exists(ec["image"]) and float(ec.get("dur", 0)) > 0:
        import cv2
        card = cv2.resize(cv2.imread(ec["image"], cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA)
        last = last_out if last_out is not None else card
        fade = max(1, int(0.25 * fps))
        for k in range(int(round(float(ec["dur"]) * fps))):       # a quarter-second blend, then the card holds
            a = min(1.0, (k + 1) / fade)
            frame = card if a >= 1.0 else (last * (1 - a) + card * a).astype(np.uint8)
            enc.stdin.write(np.ascontiguousarray(frame).tobytes())
            n_out += 1
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("encoder failed")
    if stats is not None:
        stats.update(effects.stats, frames=n_out, cutout_used=bool(effects.seg is not None and effects.stats["cutout_frames"]))
    return n_out
