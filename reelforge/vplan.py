"""Choose the visuals for a reel and pin each one to the words it illustrates.

Why this exists: visuals were landing at the wrong moments and sometimes not at
all. Here every visual is tied to a quoted stretch of the transcript, checked
against the real words, and timed from those words' timestamps. If an AI image
cannot be made (no credits, an error, a timeout), a drawn audit screen takes its
place, so a reel never comes out without the visuals it was promised.

Two kinds of visual:
- screen: an audit/finance screen drawn in code (auditviz.py), for explaining
  numbers, documents, controls, steps. Free to make.
- scene: an AI photo (Higgsfield) of a real audit or finance moment, for people,
  places and situations. Prompts follow an audit-realism style and avoid the
  usual stock clichés.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, asdict, field

from .takes import norm, _w

try:
    from .screens import CATALOG
except Exception:          # the planner can run without the renderer
    CATALOG = {}


@dataclass
class Visual:
    start: float
    end: float
    kind: str                 # screen | scene
    screen: str = ""          # auditviz template when kind == screen (or the stand-in for a scene)
    fields: dict = field(default_factory=dict)
    title: str = ""           # short headline on the screen, in the reel's language
    scene: str = ""           # what the AI photo shows, when kind == scene
    prompt: str = ""          # full prompt sent to the image model
    layout: str = "full"      # full | split
    i0: int = -1
    i1: int = -1
    quote: str = ""
    why: str = ""             # 'cover' when it hides a bad moment of the recording
    source: str = "ai"        # ai | keywords | cover

    def dict(self):
        return asdict(self)


# ---------------------------------------------------------------- keyword fallback (no AI needed)

LEXICON = {
    "trial_balance": ["trial balance", "ميزان المراجعة", "ميزان مراجعة", "balance generale", "balance générale",
                      "ledger", "دفتر الاستاذ", "grand livre", "debit", "credit", "مدين", "دائن"],
    "journal_entry": ["journal entr", "قيد", "قيود", "ecriture", "écriture", "posting", "ترحيل", "manual entr",
                      "management override", "تجاوز الادارة"],
    "bank_rec": ["reconcil", "تسوية", "تسويات", "مطابقة البنك", "rapprochement", "bank statement", "كشف البنك",
                 "كشف حساب"],
    "sampling": ["sample", "sampling", "عينة", "عينه", "echantillon", "échantillon", "population", "مجتمع"],
    "control_matrix": ["control", "controls", "ضوابط", "ضابط", "رقابة", "رقابه", "controle", "contrôle", "racm"],
    "finding": ["finding", "observation", "ملاحظة", "ملاحظات", "constat", "recommendation", "توصية", "recommandation",
                "audit report", "تقرير التدقيق"],
    "three_way_match": ["purchase order", "امر شراء", "أمر شراء", "bon de commande", "goods receiv", "استلام",
                        "three-way", "three way", "مطابقة ثلاثية"],
    "duplicates": ["duplicate", "مكرر", "مكررة", "مكرره", "doublon", "double payment", "دفعة مرتين", "fraud", "احتيال",
                   "fraude", "red flag"],
    "variance": ["budget", "موازنة", "موازنه", "variance", "انحراف", "ecart", "écart", "actual", "الفعلي"],
    "risk_heatmap": ["risk", "risks", "مخاطر", "مخاطرة", "risque", "risques", "likelihood", "impact", "heat map"],
    "ai_chat": ["chatgpt", "claude", "gemini", "copilot", "prompt", "برومبت", "ذكاء اصطناعي", "الذكاء الاصطناعي",
                " ai ", "intelligence artificielle", "ia "],
    "checklist": ["checklist", "audit program", "برنامج التدقيق", "خطوات التدقيق", "programme de travail", "étapes de l'audit",
                  "check list"],
    "cash_forecast": ["cash flow", "forecast", "توقعات", "تدفق نقدي", "سيولة", "liquidity", "tresorerie", "trésorerie",
                      "prevision", "prévision"],
    "sod": ["segregation", "فصل المهام", "separation des taches", "séparation des tâches", "access right",
            "صلاحيات", "approval", "موافقة", "approbation"],
    "spreadsheet": ["excel", "اكسل", "إكسل", "spreadsheet", "formula", "معادلة", "vlookup", "xlookup", "pivot",
                    "جدول", "tableur"],
}
_LEX_N = {k: [norm(x) if not x.startswith(" ") else x for x in v] for k, v in LEXICON.items()}


def _windows(words, size=6):
    W = [_w(x) for x in words]
    for i in range(len(W)):
        j = min(len(W), i + size)
        raw = " ".join(x[0] for x in W[i:j]).lower()
        yield i, j - 1, raw, "".join(norm(x[0]) for x in W[i:j])


def keyword_plan(words, lang="en", n=4, min_gap=4.0, first_after=1.5):
    """Screens matched on words, spread through the reel. Used when the AI planner is off or fails."""
    W = [_w(x) for x in words]
    hits = []
    for i, j, raw, flat in _windows(words, 5):
        for screen, keys in _LEX_N.items():
            for k in keys:
                if (k.startswith(" ") and k in f" {raw} ") or (k and not k.startswith(" ") and k in flat):
                    hits.append((i, j, screen))
                    break
    chosen, used = [], set()
    for i, j, screen in hits:
        st = W[i][1]
        if st < first_after:
            continue
        if any(abs(st - W[c[0]][1]) < min_gap for c in chosen):
            continue
        if screen in used and len(used) < len(LEXICON) // 2:
            continue
        chosen.append((i, min(j, i + 6), screen))
        used.add(screen)
        if len(chosen) >= n:
            break
    return [dict(start_word=i, end_word=j, kind="screen", screen=s, source="keywords") for i, j, s in chosen]


def keyword_screen_for(words, i0, i1, default="checklist"):
    """Best screen for one stretch of words (used to replace a failed AI image)."""
    W = [_w(x) for x in words]
    raw = " ".join(x[0] for x in W[max(0, i0 - 4):i1 + 5]).lower()
    flat = "".join(norm(x[0]) for x in W[max(0, i0 - 4):i1 + 5])
    best, score = default, 0
    for screen, keys in _LEX_N.items():
        sc = sum(1 for k in keys if (k.startswith(" ") and k in f" {raw} ") or (not k.startswith(" ") and k in flat))
        if sc > score:
            best, score = screen, sc
    return best


# ---------------------------------------------------------------- AI scene prompts

SCENE_STYLE = ("Documentary photograph, real working office in the Middle East, natural window light, "
               "35mm lens, shallow depth of field, realistic people and hands, muted natural colours, "
               "vertical 9:16 framing. No readable text, no numbers on screens, no logos, no watermark.")
BANNED = ["light bulb", "lightbulb", "robot", "android", "hologram", "glowing brain", "brain", "puzzle", "handshake",
          "rocket", "money rain", "falling money", "matrix code", "binary code", "neon", "futuristic", "cyborg",
          "server room", "data center", "stack of paper", "piles of paper", "magnifying glass over dollar",
          "lock icon", "shield icon", "cartoon", "3d render", "illustration"]
SCENE_BANK = {
    "en": ["an auditor's hand ticking printed bank statements with a green pen next to a calculator",
           "two finance colleagues reviewing a spreadsheet on a laptop at a meeting table",
           "close-up of a finance manager signing an approval form at a desk",
           "an auditor counting stock in a warehouse aisle with a clipboard",
           "a woman auditor in a blazer explaining figures to a client across a desk",
           "hands sorting supplier invoices into folders on an office desk"],
}


def clean_scene(desc: str) -> str:
    d = " ".join(str(desc or "").split())[:240]
    if len(d.split()) < 4:
        return ""                         # too vague to make a picture worth paying for
    low = d.lower()
    for b in BANNED:
        if b in low:
            return ""
    return d


def scene_prompt(desc: str, brand_hint: str = "") -> str:
    d = clean_scene(desc)
    if not d:
        return ""
    extra = f" {brand_hint.strip()}." if brand_hint else ""
    return f"{d}.{extra} {SCENE_STYLE}"


# ---------------------------------------------------------------- AI planner prompt

PLAN_PROMPT = """You choose b-roll for a short vertical video by a finance or audit professional.
The viewers are accountants and auditors: every visual must look like their real work, never like stock clichés.

Reel language: {lang}. Number of visuals wanted: {n} (fewer if the talk does not support them).
{must}

Two kinds of visual:
1. "screen": an audit screen drawn by us. Pick the template that matches what is said:
{catalog}
   Give "title": a short headline for the screen in the reel language, 2 to 6 words, taken from the speaker's
   own point (no claim she did not make). Optional "fields" for some templates:
   - kpi: {{"value": number she said, "unit": "hours/%/days...", "label": "what it measures"}}
   - ai_chat: {{"prompt": what she says to ask the AI (reel language, under 20 words),
                "answer": ["2 to 4 short result lines"]}}
   - checklist: {{"steps": ["3 to 6 short steps she lists"]}}
   - finding: {{"condition": "...", "recommendation": "..."}} only if she states them
   Never invent numbers: only use numbers the speaker said.
2. "scene": a realistic photo of a real audit or finance moment (people, hands, documents, a warehouse,
   a meeting). Describe it concretely in English in under 25 words: who, doing what, with which objects.
   Do NOT use: light bulbs, robots, holograms, brains, puzzles, handshakes, rockets, neon, server rooms,
   piles of paper, cartoons. No readable text in the image. Also give "alt_screen": the template to use
   if the photo cannot be made.

Use a screen when she explains a number, a document, a test, a control, steps or a tool.
Use a scene when she talks about people, a situation, a client, a place or a feeling.
Pin every visual to the exact words it illustrates: "from" and "to" are word indices, and "quote" copies
those words exactly. A visual should cover 4 to 12 words. Do not place one in the first 4 words.
Leave at least 6 words between two visuals.

Transcript (each word with its index):
{numbered}

Answer with JSON only:
{{"visuals": [{{"from": 12, "to": 20, "quote": "...", "kind": "screen", "screen": "bank_rec", "title": "...",
  "fields": {{}}, "layout": "full"}},
 {{"from": 40, "to": 47, "quote": "...", "kind": "scene", "scene": "...", "alt_screen": "finding",
  "layout": "split"}}]}}"""


def plan_prompt(words, lang="en", n=4, cover_words=()):
    W = [_w(x) for x in words]
    numbered = " ".join(f"[{i}]{x[0].strip()}" for i, x in enumerate(W))
    catalog = "\n".join(f"   - {k}: {v}" for k, v in CATALOG.items())
    must = ""
    if cover_words:
        spans = ", ".join(f"words {a} to {b}" for a, b in cover_words)
        must = ("These stretches MUST each get a visual (the camera shot is poor there), "
                f"in addition to the others: {spans}.")
    return PLAN_PROMPT.format(lang={"ar": "Arabic (Lebanese)", "fr": "French", "en": "English"}.get(lang, lang),
                              n=n, must=must, catalog=catalog, numbered=numbered)


def parse_plan(text):
    if isinstance(text, dict):
        return text.get("visuals", [])
    m = re.search(r"\{.*\}", str(text or ""), re.S)
    if not m:
        return []
    try:
        return json.loads(m.group(0)).get("visuals", [])
    except Exception:
        return []


# ---------------------------------------------------------------- pin to the words

def _quote_ok(quote, W, a, b):
    if not quote:
        return True
    q = norm(quote.replace(" ", ""))
    t = "".join(norm(x[0]) for x in W[a:b + 1])
    return difflib.SequenceMatcher(None, q, t).ratio() >= 0.6


def _find_quote(quote, W):
    q = [norm(x) for x in str(quote or "").split() if norm(x)]
    if len(q) < 2:
        return None
    toks = [norm(x[0]) for x in W]
    best, where = 0.0, None
    L = len(q)
    for i in range(0, max(1, len(W) - L + 1)):
        r = difflib.SequenceMatcher(None, "".join(q), "".join(toks[i:i + L])).ratio()
        if r > best:
            best, where = r, (i, i + L - 1)
    return where if best >= 0.7 else None


def place(items, words, duration, cover=(), min_len=1.8, max_screen=4.2, max_scene=3.2, gap=0.9,
          hook_until=1.2, lang="en", avoid=()):
    """Turn planner items into timed Visuals, on the same timeline as `words`.

    cover: (start, end, kind) moments that must be hidden by a visual (bad camera shots).
    Visuals that cover a bad moment are timed to that moment, not to the words."""
    W = [_w(x) for x in words]
    n = len(W)
    out: list[Visual] = []
    for it in items or []:
        try:
            a, b = int(it.get("from", it.get("start_word", -1))), int(it.get("to", it.get("end_word", -1)))
        except Exception:
            continue
        quote = it.get("quote", "")
        if not (0 <= a <= b < n) or not _quote_ok(quote, W, a, b):
            found = _find_quote(quote, W)
            if not found:
                continue
            a, b = found
        b = min(b, a + 14)
        kind = it.get("kind", "screen")
        screen = it.get("screen") or it.get("alt_screen") or ""
        if screen not in CATALOG and CATALOG:
            screen = keyword_screen_for(words, a, b)
        if screen == "kpi" and not (it.get("fields") or {}).get("value"):
            screen = keyword_screen_for(words, a, b)      # a big number only when the speaker said one
        v = Visual(0, 0, kind if kind in ("screen", "scene") else "screen", screen=screen,
                   fields=dict(it.get("fields") or {}), title=str(it.get("title") or "")[:60],
                   scene=clean_scene(it.get("scene", "")) if kind == "scene" else "",
                   layout=it.get("layout") if it.get("layout") in ("full", "split") else "full",
                   i0=a, i1=b, quote=" ".join(x[0] for x in W[a:b + 1]), source=it.get("source", "ai"))
        if v.kind == "scene" and not v.scene:
            v.kind = "screen"             # cliché or empty description: use a drawn screen instead
        st = W[a][1] - 0.12
        en = W[b][2] + 0.25
        cap = max_screen if v.kind == "screen" else max_scene
        en = min(max(en, st + min_len), st + cap)
        v.start, v.end = max(0.0, st), min(duration, en)
        if v.start < hook_until:
            continue
        if any(v.start < b and v.end > a for a, b in avoid):
            continue                      # keeps the title hook and the rehook line visible
        out.append(v)

    # bad camera moments come first: each gets a visual timed to the moment
    covers = []
    for (ca, cb, ck) in cover:
        ca, cb = max(0.0, ca), min(duration, cb)
        if cb - ca < 0.3:
            continue
        inside = [i for i, x in enumerate(W) if x[2] > ca and x[1] < cb]
        i0, i1 = (inside[0], inside[-1]) if inside else (-1, -1)
        # reuse a planned visual that overlaps the moment, stretched to hide all of it
        hit = next((v for v in out if v.start < cb and v.end > ca), None)
        if hit is not None:
            out.remove(hit)
            hit.start, hit.end = min(hit.start, ca), max(hit.end, cb)
            if hit.end - hit.start > 5.5:
                hit.start, hit.end = ca, cb
            hit.why, hit.source = "cover", "cover"
            covers.append(hit)
        else:
            scr = keyword_screen_for(words, max(0, i0), max(0, i1), default="quote") if inside else "quote"
            if cb - ca < 2.2:                             # long enough for the screen to be read, not a flash
                mid = (ca + cb) / 2
                ca = max(0.0, mid - 1.1)
                cb = min(duration, ca + 2.2)
            said = [x[0] for x in W if x[2] > ca - 0.6 and x[1] < cb + 0.6][:12]
            covers.append(Visual(ca, cb, "screen", screen=scr, i0=i0, i1=i1,
                                 fields={"text": " ".join(said)} if scr == "quote" else {},
                                 quote=" ".join(x[0] for x in W[i0:i1 + 1]) if inside else "", why="cover",
                                 source="cover"))

    # no overlaps, a breath between visuals; covers win, then earlier ones
    final = sorted(covers, key=lambda v: v.start)
    for v in sorted(out, key=lambda v: v.start):
        if all(v.end + gap <= f.start or v.start >= f.end + gap for f in final):
            final.append(v)
    final.sort(key=lambda v: v.start)
    return final


# ---------------------------------------------------------------- timeline mapping

def map_time(t, keeps):
    """Source time -> reel time, given the kept source ranges in order [(a, b), ...].
    A time inside a removed range snaps to the next kept moment."""
    acc = 0.0
    for a, b in keeps:
        if t < a:
            return acc
        if t <= b:
            return acc + (t - a)
        acc += b - a
    return acc


def map_visuals(visuals, keeps, min_len=1.0):
    """Move visuals planned on the source recording onto the edited reel's timeline.
    Without this, every cut before a visual pushes it later than the words it shows."""
    out = []
    for v in visuals:
        a, b = map_time(v.start, keeps), map_time(v.end, keeps)
        if b - a < min_len:
            continue
        nv = Visual(**asdict(v))
        nv.start, nv.end = round(a, 3), round(b, 3)
        out.append(nv)
    return out


def ensure_visuals(visuals, words, duration, want, lang="en", avoid=()):
    """If the planner gave fewer visuals than promised, top up from the keyword matcher."""
    if len(visuals) >= want:
        return visuals
    extra = place(keyword_plan(words, lang, want * 2), words, duration, avoid=avoid)
    out = list(visuals)
    for v in extra:
        if len(out) >= want:
            break
        if all(v.end + 0.9 <= f.start or v.start >= f.end + 0.9 for f in out):
            out.append(v)
    out.sort(key=lambda v: v.start)
    return out
