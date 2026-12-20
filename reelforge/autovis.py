"""Automatic visuals, pinned to the words they show.

Levels the customer picks on the Create page:
  screens - drawn finance/audit screens only (free, no outside service)
  light   - screens plus up to 3 AI pictures
  rich    - screens plus 4 AI pictures and one 3-second clip
The AI (if switched on) chooses the moments and writes the content; without it, a keyword matcher does.
Every visual carries src_at (SOURCE seconds), so later versions and the hand editor keep it on its words.
A picture that cannot be made is replaced by a drawn screen (see assets.resolve), never left empty."""
from . import cuts, llm, vplan
from .screens import TEMPLATES

PHOTO_CAPS = {"screens": (0, 0), "light": (3, 0), "rich": (4, 1)}      # (pictures, clips) quoted to the customer


def wanted(level, duration, every=7.0):
    """How many visuals a reel of this length should get: about one every `every` seconds (7 when calm), 2 to 8
    (up to 14 for the livelier energies)."""
    every = max(2.5, float(every or 7.0))
    n = int(round(duration / every))
    return max(2, min(8 if every >= 6 else 14, n)) if level in PHOTO_CAPS else 0


def plan(words, level, duration, keeps, fps, offset=0.0, covers=(), brief="", brand="", language="en", log=print, avoid=(),
         every=7.0):
    """words: output-timeline words of the main part (after the teaser). covers: [(start, end, kind)] OUTPUT
    seconds that must be hidden by a visual. every: about one visual every this many seconds (energy).
    Returns (specs, notes)."""
    notes = []
    if level not in PHOTO_CAPS:
        return [], notes
    n = wanted(level, duration, every)
    pics, clips = PHOTO_CAPS[level]
    items = []
    if llm.available() and words:
        prompt = vplan.plan_prompt(words, language, n, cover_words=_cover_words(words, covers))
        if brief:
            prompt += f"\n\nThe creator's directions: {brief[:500]}"
        if brand:
            prompt += f"\n\nAbout the creator (their audience, tone, what to avoid):\n{brand[:1500]}"
        if pics == 0:
            prompt += "\n\nUse only \"screen\" visuals for this reel (no photos)."
        else:
            prompt += f"\n\nUse at most {pics} \"scene\" photos; the rest are screens."
        try:
            items = vplan.parse_plan(llm.complete("You plan b-roll and answer with JSON only.", prompt, 2500))
        except Exception as e:
            notes.append(f"the AI could not plan the visuals this time ({type(e).__name__}), so they were matched on your words")
            items = []
    if not items:
        items = vplan.keyword_plan(words, language, n)
    vis = vplan.place(items, words, duration, cover=covers, lang=language, avoid=avoid)
    vis = vplan.ensure_visuals(vis, words, duration, min(n, 3), language, avoid=avoid)

    specs, used_pics, used_clips = [], 0, 0
    for v in vis:
        if v.kind == "scene" and v.scene:
            if used_pics >= pics:                          # more photos than quoted: draw a screen instead
                v.kind = "screen"
            else:
                used_pics += 1
        t0 = round(v.start, 3)
        dur = round(max(1.2, v.end - v.start), 2)
        src_at = round(cuts.out_to_src(max(0.0, t0 - offset), keeps, fps), 3)
        base = {"at": t0, "src_at": src_at, "dur": dur, "layout": v.layout, "auto": True,
                "when": v.quote[:60], "why": v.why or "words"}
        screen = v.screen if v.screen in TEMPLATES else vplan.keyword_screen_for(words, max(0, v.i0), max(0, v.i1))
        if v.kind == "scene":
            sp = dict(base, type="image", prompt=vplan.scene_prompt(v.scene)[:300], alt_screen=screen,
                      alt_title=v.title, alt_fields=v.fields)
            if used_clips < clips and v.why != "cover":
                sp["type"], sp["dur"] = "video", 3.0
                used_clips += 1
        else:
            sp = dict(base, type="screen", screen=screen, title=v.title, fields=_clean_fields(v.fields))
        specs.append(sp)
    if covers:
        notes.append(f"{sum(1 for s in specs if s.get('why') == 'cover')} weak camera moment(s) covered with a visual")
    return specs, notes


def _cover_words(words, covers):
    out = []
    for a, b, _ in covers or []:
        idx = [i for i, w in enumerate(words) if w["e"] > a and w["s"] < b]
        if idx:
            out.append((idx[0], idx[-1]))
    return out


def _clean_fields(f):
    """The AI's extra content for a screen: short strings and numbers only."""
    out = {}
    for k, v in (f or {}).items() if isinstance(f, dict) else []:
        if not isinstance(k, str) or len(k) > 20:
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = v
        elif isinstance(v, str):
            out[k] = v.strip()[:140]
        elif isinstance(v, list):
            out[k] = [str(x).strip()[:90] for x in v[:6] if str(x).strip()]
    return out
