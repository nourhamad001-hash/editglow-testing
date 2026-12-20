"""The style spec: one JSON object drives the whole edit. Presets are starting points; a cloned
reference style is just another spec. Sizes and positions are fractions of frame height so a spec
is resolution-independent."""
import copy, json

DEFAULT = {
    "name": "clean",
    "canvas": {"width": 1080, "height": 1920, "fps": 30},
    # pauses up to max_pause stay as recorded; a longer one keeps keep_pause to gap_max seconds (longer after a long
    # thought or a sentence end), so the reel breathes like a human edit instead of running every line together
    "pacing": {"trim_pauses": True, "max_pause": 0.5, "keep_pause": 0.24, "gap_max": 0.42,
               "remove_retakes": True, "remove_fillers": True},
    # punch: the framing eases between four levels (wide to `amount`) at some cuts and, about every `every` seconds,
    # at the start of a spoken phrase; drift: slow push in between (0.02 = 2%). push: a slow eased push in and out,
    # piece by piece. float: a slow sway of a few pixels, like a camera operator (0 = locked off).
    "zoom": {"mode": "punch", "amount": 1.08, "every": 4.5, "drift": 0.02, "float": 0.005},
    # soft: each cut dissolves over a few frames from the last frame before it, so jump cuts stop popping
    "transitions": {"cut": "soft", "frames": 4},
    "captions": {"enabled": True, "mode": "karaoke",      # karaoke | phrase | word
                 "font": "Poppins-ExtraBold", "size": 0.040, "uppercase": False,
                 "fill": "#FFFFFF", "highlight": "#FFD400", "stroke": "#000000", "stroke_width": 0.12,
                 "box": None, "y": 0.70, "max_words": 3, "max_chars": 22, "animation": "pop"},
    "banner": {"enabled": False, "text": "", "font": "Poppins-Black", "size": 0.032, "uppercase": True,
               "fill": "#FFFFFF", "box": "#0E7C66", "y": 0.13},
    "callouts": {"auto_cta": True, "items": [], "font": "Poppins-Black", "size": 0.036,
                 "fill": "#111111", "box": "#FFD400", "y": 0.55},
    "progress_bar": {"enabled": False, "color": "#FFD400", "height": 0.005},
    "sfx": {"enabled": True, "level_db": -14},
    # music: your own file (path), or the soft bed made on our server (bed), dipped further while you speak.
    # start: seconds into your file to begin from. fade_in/fade_out: seconds of ramp at the start/end of the reel.
    "music": {"path": None, "level_db": -24, "bed": False, "duck": True, "under_db": -9.0,
             "start": 0.0, "fade_in": 0.0, "fade_out": 0.8},
    "audio": {"target_lufs": -14.0},                      # the whole mix, measured (EBU R128); peaks under -1 dBFS
    "voice": {"clean": "clean"},                          # clean | strong | none
    "colour": "natural",                                  # natural: skin tint from screens or LEDs corrected, a touch of warmth
    "energy": "calm",                                     # calm | lively | max
    "timing": "cut",                                      # cut: retakes and long pauses out | keep: same length, frame for frame
    "orders": {"enabled": False, "cut_words": True},      # edit orders said out loud ("zoom in", "back to normal")
    "cutout": {"enabled": False},                         # cut-out effects (words behind you, new background): paid option
    "intro": {"enabled": True, "name": "", "tagline": ""},   # who is speaking, for the first seconds (only with a name)
    "cta": {"enabled": True, "size": 0.036},              # the call to action said at the end becomes a button
    "safe_area": {"top": 0.11, "bottom": 0.80},           # keep text clear of platform UI
    # House rule: writing never covers the speaker's face (it moves above the head or below the chin),
    # and the box behind any writing is see-through so the picture shows. 1.0 = solid.
    "boxes": {"opacity": 0.55, "avoid_face": True},
}

PRESETS = {
    "clean": {},
    "bold": {"name": "bold", "zoom": {"mode": "punch", "amount": 1.12, "every": 3.2}, "pacing": {"keep_pause": 0.2, "gap_max": 0.32},
             "transitions": {"frames": 3},
             "captions": {"mode": "word", "uppercase": True, "font": "Poppins-Black", "size": 0.058,
                          "highlight": "#FFE600", "max_words": 1},
             "progress_bar": {"enabled": True}},
    "editorial": {"name": "editorial", "zoom": {"mode": "push", "amount": 1.05}, "pacing": {"keep_pause": 0.3, "gap_max": 0.5},
                  "captions": {"mode": "phrase", "font": "Poppins-SemiBold", "size": 0.034, "stroke_width": 0.0,
                               "box": "#111111", "highlight": "#FFFFFF", "max_words": 3, "max_chars": 24,
                               "animation": "none"},
                  "sfx": {"enabled": False}},
    "rawcut": {"name": "rawcut", "zoom": {"mode": "none"}, "captions": {"enabled": False},
               "callouts": {"auto_cta": False}, "sfx": {"enabled": False}, "cta": {"enabled": False},
               "intro": {"enabled": False}},
}

def for_language(style, language):
    """The speech model and the caption fonts a spoken language needs. English: the default fast model."""
    if not language or language == "en":
        return style
    st = merge(style, {"asr": {"backend": "whisper", "language": language}})
    if language == "ar":                                  # a font that has the Arabic script; phrase captions (word times are estimates)
        st = merge(st, {"captions": {"font": "Cairo-Black", "mode": "phrase", "highlight_latin": True},
                        "cards": {"font": "Cairo-Black"}, "callouts": {"font": "Cairo-Black", "auto_cta": False},
                        "cta": {"font": "Cairo-Black"}, "intro": {"font": "Cairo-Black", "tag_font": "Cairo-Black"}})
    return st

# Energy: how often something changes on screen. Calm is the house default (edits never feel harsh); Lively and Max
# tighten the rhythm of the framing changes and add more visuals. They never switch on what the look switched off.
ENERGY = {
    "calm": {},
    "lively": {"zoom": {"every": 3.0, "amount": 1.10}, "transitions": {"frames": 3}, "sfx": {"level_db": -13},
               "visual_every": 5.0},
    "max": {"zoom": {"every": 1.8, "amount": 1.12, "drift": 0.03}, "transitions": {"frames": 3}, "sfx": {"level_db": -12},
            "captions": {"max_words": 2}, "visual_every": 3.5},
}

def with_energy(style):
    e = style.get("energy") or "calm"
    over = copy.deepcopy(ENERGY.get(e, {}))
    if not over:
        return style
    zm = style.get("zoom") or {}
    if zm.get("mode", "punch") == "none":
        over.pop("zoom", None)
    elif "zoom" in over:
        over["zoom"]["every"] = min(float(zm.get("every") or 99), over["zoom"]["every"])
        over["zoom"]["amount"] = max(float(zm.get("amount") or 1.0), over["zoom"]["amount"])
    if "captions" in over:
        over["captions"]["max_words"] = min(int((style.get("captions") or {}).get("max_words", 3)), over["captions"]["max_words"])
    return merge(style, over)

def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out

def load(preset="clean", path=None, overrides=None):
    s = merge(DEFAULT, PRESETS.get(preset or "clean", {}))
    if path:
        with open(path) as f:
            s = merge(s, json.load(f))
    return merge(s, overrides or {})

def rgb(hexstr):
    h = hexstr.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
