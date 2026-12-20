"""My brand: one profile per account that the editor and the AI use on every reel.

What it holds: name and handle, logo, two colours, the default look and language, a closing card, and how the
person talks (tone, audience, what they like, what to avoid, their usual call to action and hashtags).
Where it is used:
  colours        captions highlight, banner, callouts, text cards and progress bar (style_over)
  closing card   the logo on the brand colour for the last 1.8 seconds of the reel (end_card_image)
  everything     a short profile handed to the AI that writes hooks, b-roll ideas, captions and suggestions
                 (context). The profile is the customer's own data about themselves; it is passed as data,
                 and whatever the AI returns is still checked against a closed format before use.
Every field is checked here; anything unexpected is dropped, not repaired."""
import re

from . import style as stylelib

HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
HANDLE = re.compile(r"^[\w.]{1,30}$")
TEXT_LIMITS = {"name": 60, "end_line": 60, "tone": 300, "audience": 300, "likes": 500, "avoid": 500, "cta": 150}
GOALS = ("reach", "trust", "sales")
END_CARD_SECONDS = 1.8

def _text(v, n):
    return re.sub(r"\s+", " ", v).strip()[:n] if isinstance(v, str) else ""

def clean(raw):
    """Untrusted form data -> a checked profile. Unknown keys are ignored."""
    raw = raw if isinstance(raw, dict) else {}
    kit = {k: _text(raw.get(k), n) for k, n in TEXT_LIMITS.items()}
    h = _text(raw.get("handle"), 40).lstrip("@")
    kit["handle"] = h if HANDLE.match(h) else ""
    for k in ("primary", "accent"):
        v = _text(raw.get(k), 7)
        kit[k] = v.upper() if HEX.match(v) else ""
    kit["preset"] = raw.get("preset") if raw.get("preset") in stylelib.PRESETS else ""
    kit["language"] = raw.get("language") if raw.get("language") in ("en", "ar", "fr", "auto") else ""
    kit["goal"] = raw.get("goal") if raw.get("goal") in GOALS else "trust"
    kit["end_card"] = raw.get("end_card") is True
    tags = raw.get("hashtags")
    tags = re.split(r"[\s,]+", tags) if isinstance(tags, str) else tags if isinstance(tags, list) else []
    out = []
    for t in tags[:20]:
        t = _text(t, 31).lstrip("#")
        if re.fullmatch(r"\w{1,30}", t) and t.lower() not in [x.lower() for x in out]:
            out.append(t)
    kit["hashtags"] = out[:8]
    return kit

def is_empty(kit):
    return not kit or not any(v for k, v in kit.items() if k not in ("goal",))

# ---------- colours ----------
def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

def luminance(h):
    def ch(c):
        c /= 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(c) for c in _rgb(h))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b

def contrast(a, b):
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)

def text_on(bg):
    """White or near-black, whichever reads better on bg."""
    return "#FFFFFF" if contrast("#FFFFFF", bg) >= contrast("#111111", bg) else "#111111"

def style_over(kit):
    """Brand colours as style settings. Applied after the look and before a matched reference or hand edits."""
    if not kit:
        return {}
    p, a, over = kit.get("primary"), kit.get("accent"), {}
    if a:
        over["captions"] = {"highlight": a}
        over["progress_bar"] = {"color": a}
        over["callouts"] = {"box": a, "fill": text_on(a)}
    if p:
        over["banner"] = {"box": p, "fill": text_on(p)}
        card_text = text_on(p)
        over["cards"] = {"box": p, "fill": card_text,
                         "accent": a if a and contrast(a, p) >= 3.0 else card_text}
    return over

# ---------- the AI's picture of the person ----------
def context(kit):
    """A short profile for the AI. Empty string when there is nothing useful in it."""
    if is_empty(kit):
        return ""
    who = " ".join(x for x in (kit.get("name"), f"(@{kit['handle']})" if kit.get("handle") else "") if x)
    rows = [("Creator", who), ("Audience", kit.get("audience")), ("Tone of voice", kit.get("tone")),
            ("They like", kit.get("likes")), ("Avoid", kit.get("avoid")),
            ("Usual call to action", kit.get("cta")), ("Main goal of their posts", kit.get("goal")),
            ("Their hashtags", " ".join("#" + t for t in kit.get("hashtags") or []))]
    return "\n".join(f"{k}: {v}" for k, v in rows if v)[:1800]

# ---------- closing card ----------
def end_card_image(kit, logo_path, W, H, out_path):
    """The brand's closing frame: logo, name, handle and an optional line, on the brand colour. Returns out_path."""
    import os
    from PIL import Image, ImageDraw
    from . import render
    bg = kit.get("primary") or "#111111"
    fg = text_on(bg)
    accent = kit.get("accent") or ""
    top, bottom = _rgb(bg), tuple(int(c * 0.78) for c in _rgb(bg))
    img = Image.new("RGB", (W, H), top)
    d = ImageDraw.Draw(img)
    for y in range(H):                                    # gentle top-to-bottom shade
        f = y / (H - 1)
        d.line([(0, y), (W, y)], fill=tuple(int(top[i] * (1 - f) + bottom[i] * f) for i in range(3)))
    y = H * 0.40
    if logo_path and os.path.exists(logo_path):
        logo = Image.open(logo_path).convert("RGBA")
        logo.thumbnail((int(W * 0.56), int(H * 0.22)), Image.LANCZOS)
        lw, lh = logo.size
        px = [p for p in logo.getdata() if p[3] > 128]
        if px:                                            # a logo the same tone as the background gets a plate behind it
            avg = "#%02X%02X%02X" % tuple(int(sum(p[i] for p in px) / len(px)) for i in range(3))
            if contrast(avg, bg) < 1.8:
                plate = text_on(bg)
                pad = int(W * 0.05)
                d.rounded_rectangle([(W - lw) // 2 - pad, int(y - lh / 2) - pad, (W + lw) // 2 + pad, int(y + lh / 2) + pad],
                                    radius=int(W * 0.04), fill=_rgb(plate))
        img.paste(logo, ((W - lw) // 2, int(y - lh / 2)), logo)
        y += lh / 2 + H * 0.05
    else:
        y = H * 0.42

    def put(text, size, color, box=None, alpha=1.0):
        nonlocal y
        if not text:
            return
        name = "Cairo-Black" if render._AR.search(text) else "Poppins-Black" if size > 0.035 else "Poppins-SemiBold"
        fnt = render.font(name, size * H)
        ws = text.split()
        lines = [[(ws[i], color) for i in ln] for ln in render.wrap(ws, fnt, W * 0.80)]
        arr = render.text_image(lines, fnt, box=box, pad=(int(H * 0.022), int(H * 0.010)) if box else (0, 0),
                                radius=int(H * 0.03), box_alpha=alpha)
        t = Image.fromarray(arr[..., [2, 1, 0, 3]], "RGBA")
        img.paste(t, ((W - t.width) // 2, int(y)), t)
        y += t.height + H * 0.012

    big = 0.058 if not (logo_path and os.path.exists(logo_path)) else 0.042
    put(kit.get("name"), big, fg)
    put("@" + kit["handle"] if kit.get("handle") else "", 0.030, fg)
    if kit.get("end_line"):
        y = max(y + H * 0.04, H * 0.68)
        pill = accent if accent and contrast(accent, bg) >= 1.5 else fg
        put(kit["end_line"], 0.032, text_on(pill), box=pill)
    img.save(out_path, "PNG")
    return out_path

def logo_clean(src_path, out_path, max_side=1500):
    """Re-save an uploaded logo as a plain PNG: only the pixels survive (no metadata, no embedded extras)."""
    from PIL import Image
    with Image.open(src_path) as im:
        if im.width * im.height > 40_000_000:             # checked from the header, before the pixels are read
            raise ValueError("That picture is too large. Use a logo under 6000 by 6000 pixels.")
        im.load()
        im = im.convert("RGBA")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        im.save(out_path, "PNG")
    return out_path
