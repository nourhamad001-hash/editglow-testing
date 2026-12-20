"""Carousel slides: Single Photo or Split Photo, built from the account's own Carousel Bank photos,
with an optional line of text set in the brand's colours and type. Exported as a ZIP of one JPEG per
slide, in the order the slides were arranged in.

No AI, no network, no per-slide cost: this is plain image compositing with Pillow, reusing the same
font files and text-box drawing helpers (render.font / render.wrap / render.text_image) the reel
renderer uses, so a carousel posted next to a reel looks like it came from the same hand."""
import io, os, zipfile
from PIL import Image, ImageDraw

from . import render

W, H = 1080, 1350                                           # 4:5: the one size that isn't cropped by IG, TikTok or LinkedIn
LAYOUTS = ("single", "split")
TEXT_POS = ("top", "bottom")
TEXT_MAX_CHARS = 140                                        # a slide's caption limit -- see clean_slide
TEXT_SCALE_RANGE = (0.6, 1.6)                                # how far the typography control can shrink/grow the caption


def _hex(h, default):
    h = (h or "").strip()
    return h if len(h) == 7 and h[0] == "#" else default


def _cover(path, box_w, box_h, crop=None):
    """Load a photo and fill (box_w, box_h), cropping rather than letterboxing. crop is (cx, cy) in
    0..1: where the centre of the visible window sits, so a tall or wide photo can be panned instead
    of always centred."""
    with Image.open(path) as src:
        im = src.convert("RGB")
        iw, ih = im.size
        scale = max(box_w / iw, box_h / ih)
        nw, nh = max(1, round(iw * scale)), max(1, round(ih * scale))
        im = im.resize((nw, nh), Image.LANCZOS)
    cx, cy = crop if crop and len(crop) == 2 else (0.5, 0.5)
    cx, cy = min(max(float(cx), 0.0), 1.0), min(max(float(cy), 0.0), 1.0)
    x0 = int(min(max(0, nw * cx - box_w / 2), max(0, nw - box_w)))
    y0 = int(min(max(0, nh * cy - box_h / 2), max(0, nh - box_h)))
    return im.crop((x0, y0, x0 + box_w, y0 + box_h))


def _wrap_all(words, fnt, max_w):
    """Greedy word-wrap across as many lines as it takes to fit every word. render.wrap (shared with the
    reel's own captions, banner and Split Screen's caption) deliberately balances a short, word-timed
    phrase into at most two lines and is tuned for that; a carousel caption is the whole slide's text, up
    to TEXT_MAX_CHARS, already validated as a clear 400 rather than silently cut down to fit (clean_slide)
    -- it must never lose words a second time here just because it doesn't fit in two lines."""
    space = fnt.getlength(" ")
    lines, cur, cur_w = [], [], 0.0
    for i, w in enumerate(words):
        ww = fnt.getlength(w)
        add_w = ww if not cur else ww + space
        if cur and cur_w + add_w > max_w:
            lines.append(cur)
            cur, cur_w = [i], ww
        else:
            cur.append(i)
            cur_w += add_w
    if cur:
        lines.append(cur)
    return lines or [[]]


def _text_overlay(canvas, text, box_hex, fg_hex, pos, scale=1.0):
    text = (text or "").strip()
    if not text:
        return
    scale = min(max(float(scale or 1.0), TEXT_SCALE_RANGE[0]), TEXT_SCALE_RANGE[1])
    fnt = render.text_font("Poppins-Bold", 0.044 * H * scale, text)
    ws = text.split()
    lines_idx = _wrap_all(ws, fnt, W * 0.86)
    lines = [[(ws[i], fg_hex) for i in ln] for ln in lines_idx]
    arr = render.text_image(lines, fnt, box=box_hex, pad=(int(H * 0.028), int(H * 0.016)), radius=int(H * 0.028), box_alpha=0.88)
    t = Image.fromarray(arr[..., [2, 1, 0, 3]], "RGBA")
    x = (W - t.width) // 2
    y = int(H * 0.055) if pos == "top" else int(H * 0.945 - t.height)
    canvas.paste(t, (x, max(0, y)), t)


def render_slide(slide, photo_paths, accent_hex=None, fg_hex=None):
    """slide: {"layout": "single"|"split", "text": str, "text_pos": "top"|"bottom", "crop": [[cx,cy], ...],
    "text_color": "#RRGGBB" or None, "box_color": "#RRGGBB" or None, "text_scale": float or None}.
    photo_paths: resolved file paths, same order as slide['photos'] (1 for single, up to 2 for split);
    a missing photo is drawn as a plain dark panel rather than failing the whole export.

    text_color/box_color/text_scale are this slide's own typography overrides -- when a slide doesn't
    set one, it falls back to the brand kit's own colours (accent_hex/fg_hex, exactly as before this
    control existed), so "consistent with EditGlow branding" is still the default, not something every
    slide has to opt into."""
    accent_hex, fg_hex = _hex(accent_hex, "#111111"), _hex(fg_hex, "#FFFFFF")
    box_hex = _hex(slide.get("box_color"), accent_hex)
    text_hex = _hex(slide.get("text_color"), fg_hex)
    canvas = Image.new("RGB", (W, H), (17, 17, 17))
    crops = slide.get("crop") or []
    layout = slide.get("layout") if slide.get("layout") in LAYOUTS else "single"
    if layout == "split":
        half = H // 2
        for i, (y0, y1) in enumerate(((0, half), (half, H))):
            if i < len(photo_paths) and photo_paths[i]:
                canvas.paste(_cover(photo_paths[i], W, y1 - y0, crops[i] if i < len(crops) else None), (0, y0))
        ImageDraw.Draw(canvas).rectangle([0, half - 3, W, half + 3], fill=accent_hex)
    elif photo_paths and photo_paths[0]:
        canvas.paste(_cover(photo_paths[0], W, H, crops[0] if crops else None), (0, 0))
    _text_overlay(canvas, slide.get("text"), box_hex, text_hex,
                 slide.get("text_pos") if slide.get("text_pos") in TEXT_POS else "bottom", slide.get("text_scale"))
    return canvas


def clean_slide(raw, owned_photo_ids):
    """Untrusted slide data -> a checked slide dict, or None if there's nothing usable in it.
    owned_photo_ids: the set of this account's Carousel Bank photo ids, so a slide can't be made to
    point at someone else's picture. Raises ValueError (with a message naming the limit) if the
    caption text is over TEXT_MAX_CHARS -- callers must surface that as a clear validation error, not
    silently cut the text down and save something the person didn't write."""
    if not isinstance(raw, dict):
        return None
    layout = raw.get("layout") if raw.get("layout") in LAYOUTS else "single"
    photos = raw.get("photos") if isinstance(raw.get("photos"), list) else []
    photos = [p for p in photos if isinstance(p, str) and p in owned_photo_ids][:2 if layout == "split" else 1]
    text = raw.get("text")
    text = " ".join(str(text).split()) if isinstance(text, str) else ""
    if len(text) > TEXT_MAX_CHARS:
        raise ValueError(f"That slide's text is too long ({len(text)}/{TEXT_MAX_CHARS} characters). Shorten it and try again.")
    crop_in = raw.get("crop") if isinstance(raw.get("crop"), list) else []
    crop = []
    for c in crop_in[:2]:
        if isinstance(c, (list, tuple)) and len(c) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in c):
            crop.append([min(max(float(c[0]), 0.0), 1.0), min(max(float(c[1]), 0.0), 1.0)])
        else:
            crop.append([0.5, 0.5])
    text_scale = raw.get("text_scale")
    if isinstance(text_scale, (int, float)) and not isinstance(text_scale, bool):
        text_scale = min(max(float(text_scale), TEXT_SCALE_RANGE[0]), TEXT_SCALE_RANGE[1])
    else:
        text_scale = None
    if not photos and not text:
        return None
    return {"layout": layout, "photos": photos, "text": text,
           "text_pos": raw.get("text_pos") if raw.get("text_pos") in TEXT_POS else "bottom", "crop": crop,
           "text_color": _hex(raw.get("text_color"), None) if isinstance(raw.get("text_color"), str) else None,
           "box_color": _hex(raw.get("box_color"), None) if isinstance(raw.get("box_color"), str) else None,
           "text_scale": text_scale}


def export_zip(slides, photo_path_lookup, accent_hex, fg_hex, out_path):
    """slides: checked slide dicts (clean_slide output). photo_path_lookup(pid) -> file path or None.
    Writes a ZIP of slide-01.jpg, slide-02.jpg, ... to out_path and returns it."""
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for i, sl in enumerate(slides, 1):
            paths = [photo_path_lookup(p) for p in sl.get("photos") or []]
            img = render_slide(sl, paths, accent_hex, fg_hex)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=92)
            z.writestr(f"slide-{i:02d}.jpg", buf.getvalue())
    return out_path
