"""Hook finder: choose the opening of a reel from what the speaker actually said.

The recording is split into short spoken lines (clauses of at most about 4.5 seconds). Each line is judged
as a possible first thing the viewer hears: does it open a question the video answers, name a specific
number or result, call out a mistake, speak straight to the viewer, or push against a common belief?
It must stand on its own, must not be a greeting or a call to action, and should not give the ending away.

Two ways to judge: a language model when ANTHROPIC_API_KEY is set, otherwise built-in scoring rules.
Either way the answer is checked: line numbers must exist, screen text must be the speaker's own words.
The model never writes words into the speaker's mouth, and nothing it returns is executed.

The opening it builds:
  front   the best line already opens the reel: keep it, add big on-screen text and a sound hit
  teaser  the best line plays first (2 to 4 s), a quick flash, then the reel starts from the top
Warm-up at the very start ("hi everyone, today I want to talk about") is cut in both modes."""
import json, re
from . import llm

MAX_LINE = 4.5
GREETING = re.compile(r"^(hi|hello|hey|welcome|good (morning|evening|afternoon)|my name|i'?m [a-z]+ and|today i|in this video|so today|"
                      r"مرحبا|اهلا|أهلا|هاي|صباح|مساء|بونجور|bonjour|salut)\b", re.I)
CTA = re.compile(r"\b(comment|follow|subscribe|link in|dm me|save this|share this|اكتب|علق|تابع|commente|abonne)", re.I)
NUM_WORDS = r"\b(one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|hundred|thousand|million|percent|half|double)\b"
CURIOUS = r"\b(mistake|wrong|secret|nobody|never|stop|truth|actually|instead|without|waste|lose|losing|save|faster|biggest|worst|best|why|how)\b"

def _norm(t):
    return re.sub(r"[^\w%]", "", t.lower())

def lines(words):
    """Short spoken lines in SOURCE time: [{"n", "s", "e", "text", "i0", "i1"}]."""
    out, cur = [], []
    def flush():
        if cur:
            out.append({"n": len(out), "s": cur[0]["s"], "e": cur[-1]["e"], "text": " ".join(w["w"] for w in cur),
                        "i0": cur[0]["_i"], "i1": cur[-1]["_i"]})
            cur.clear()
    for i, w in enumerate(words):
        w = dict(w, _i=i)
        if cur and (w["s"] - cur[-1]["e"] > 0.6 or (w["e"] - cur[0]["s"] > MAX_LINE and len(cur) >= 3)):
            flush()
        cur.append(w)
        if re.search(r"[.?!؟]$", w["w"]) or (re.search(r"[,،]$", w["w"]) and w["e"] - cur[0]["s"] > 2.5):
            flush()
    flush()
    return out

def _rule_score(ln, n_lines):
    t, low = ln["text"], ln["text"].lower()
    dur, nw = ln["e"] - ln["s"], len(t.split())
    if dur < 1.0 or dur > MAX_LINE or nw < 3:
        return None, None
    if GREETING.search(low) or CTA.search(low):
        return None, None
    score, kind = 0.0, "statement"
    if re.search(r"\d|" + NUM_WORDS, low):
        score += 3; kind = "number"
    if re.search(CURIOUS, low):
        score += 2; kind = "mistake" if re.search(r"mistake|wrong|stop|never|waste|lose", low) else ("curiosity" if kind == "statement" else kind)
    if re.search(r"\b(you|your)\b", low):
        score += 2; kind = "callout" if kind == "statement" else kind
    if t.rstrip().endswith(("?", "؟")) or re.match(r"(why|how|what|stop|don'?t|never)\b", low):
        score += 2; kind = "curiosity" if kind == "statement" else kind
    if ln["n"] >= n_lines * 0.8:
        score -= 1.5                                        # the ending usually holds the payoff and the ask
    score += min(nw, 10) * 0.05                             # a full thought beats a fragment
    return score, kind

def _screen_text(text, proposed=None):
    toks = text.split()
    allowed = {_norm(x) for x in toks}
    if proposed:
        p = [x for x in str(proposed).split() if _norm(x)]
        if 2 <= len(p) <= 6 and all(_norm(x) in allowed for x in p):
            return " ".join(p).strip(" ,.;:")
    return " ".join(toks[:6]).strip(" ,.;:")

def warmup(ls, limit=10.0):
    """Lines at the very start that are greetings or 'today I will talk about' set-up."""
    out = []
    for ln in ls:
        if ln["s"] > limit:
            break
        low = ln["text"].lower()
        if GREETING.search(low) or re.search(r"\b(today|in this (video|reel)) (i|we)('?m| am| will| want|'?ll)\b", low):
            out.append(ln["n"])
        else:
            break
    return out

SYSTEM = """You choose the opening of a vertical talking-head reel. Viewers decide in the first 3 seconds whether to stay.
You get the speaker's recording as numbered short lines (any language). Pick up to 3 lines that would work best as
the very first thing the viewer hears. A strong opening line does at least one of these: makes the viewer need the
answer the video gives; names a specific number, result or surprising fact; points out a common mistake; speaks
straight to the person it is for; or challenges something people believe. It must make sense heard alone, with no
context. It must not be a greeting, a self-introduction or a call to action, and it should not give away the ending.
Also list the numbers of lines at the very start that are only warm-up (greetings, "today I will talk about") and
can be cut. For each pick give screen_text: 2 to 6 words COPIED EXACTLY from that line, to show big on screen.
Reply with ONLY JSON: {"picks":[{"line":<n>,"type":"curiosity|number|mistake|callout|contrarian|story","why":"<one short sentence>","screen_text":"<words>"}],"warmup":[<n>,...]}"""

def find(words, n=3, brand=""):
    """Returns {"candidates": [{"s","e","text","screen_text","type","why","line"}], "warmup": [[s,e],...], "by"}.
    brand: the creator's own profile (brand.context), to judge which opening suits their audience."""
    ls = lines(words)
    if not ls:
        return {"candidates": [], "warmup": [], "by": "none"}
    by_n = {ln["n"]: ln for ln in ls}
    usable = {ln["n"] for ln in ls if 1.0 <= ln["e"] - ln["s"] <= MAX_LINE and len(ln["text"].split()) >= 3
              and not GREETING.search(ln["text"].lower()) and not CTA.search(ln["text"].lower())}
    picks, warm, by = [], warmup(ls), "rules"
    if llm.available():
        try:
            text = llm.complete(SYSTEM, (f"About the creator (their own profile, use it to judge what suits their audience):\n{brand}\n\n" if brand else "")
                                + "\n".join(f"{ln['n']}: [{ln['s']:.1f}s] {ln['text']}" for ln in ls)[:8000], 900)
            obj = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
            for p in obj.get("picks") or []:
                k = p.get("line") if isinstance(p, dict) else None
                if isinstance(k, int) and k in usable and k not in [x["line"] for x in picks]:
                    ln = by_n[k]
                    picks.append({"line": k, "type": str(p.get("type") or "curiosity")[:20], "why": str(p.get("why") or "")[:160],
                                  "screen_text": _screen_text(ln["text"], p.get("screen_text"))})
            # the model may only cut short lines near the start; a long line it calls warm-up is kept (content is never lost)
            warm = sorted({k for k in (obj.get("warmup") or []) if isinstance(k, int) and k in by_n and by_n[k]["s"] < 12.0
                           and len(by_n[k]["text"].split()) <= 6 and k not in [x["line"] for x in picks]} | set(warm))
            by = "model"
        except Exception:
            picks, by = [], "rules"
    if len(picks) < n:                                      # rules fill whatever the model did not give
        scored = []
        for ln in ls:
            if ln["n"] in usable and ln["n"] not in [x["line"] for x in picks] and ln["n"] not in warm:
                sc, kind = _rule_score(ln, len(ls))
                if sc is not None:
                    scored.append((sc, ln, kind))
        for sc, ln, kind in sorted(scored, key=lambda x: -x[0])[:n - len(picks)]:
            picks.append({"line": ln["n"], "type": kind, "why": "", "screen_text": _screen_text(ln["text"])})
    cands = [dict(p, s=round(by_n[p["line"]]["s"], 3), e=round(by_n[p["line"]]["e"], 3), text=by_n[p["line"]]["text"]) for p in picks[:n]]
    # warm-up is cut only if it is really at the start: contiguous from the first line
    wspans, expect = [], 0
    for k in sorted(warm):
        if k != expect:
            break
        wspans.append([round(by_n[k]["s"], 3), round(by_n[k]["e"] + 0.05, 3)]); expect += 1
    return {"candidates": cands, "warmup": wspans, "by": by}

# ---------- the four hook types, about two per reel ----------
# verbal     the speaker's strongest line opens the reel (find() above: front or teaser)
# title      a short title on screen for the first seconds (the creator's banner counts as one)
# interrupt  a pattern interrupt early on: a quick, deliberate punch-in with a soft thump
# rehook     mid-reel, just before a new point: a short line on screen and a slow lean in, so viewers stay
TYPES = ("verbal", "title", "interrupt", "rehook")
NAMES = {"verbal": "Verbal hook", "title": "Title hook", "interrupt": "Pattern interrupt", "rehook": "Rehook"}
REHOOK_LINES = {
    "en": ["But here's the catch", "Now the part that matters", "Wait, it gets better", "This is where it changes"],
    "fr": ["Mais attention", "Et c'est là que tout change", "Le plus important arrive", "Attendez la suite"],
    "ar": ["والأهم...", "ركّزوا هون", "وهون الفرق", "بس انتبهوا"],
}
TURN = re.compile(r"^(but|however|so here|here'?s|the (real|truth|secret|problem|trick)|second|third|now|then|what|why|and the|"
                  r"لكن|بس|هون|والأهم|المشكلة|السر|ثاني|mais|alors|maintenant|le vrai|voici|ensuite)\b", re.I)

EXTRA_SYSTEM = """You edit short vertical talking-head reels. You get the speaker's recording as numbered short lines,
and the language of the reel. Write two short pieces of on-screen text and recommend which hook types to use.
1. title: an on-screen title shown for the first 3 seconds. 2 to 7 words, in the reel's language (match the speaker's
   dialect and tone). It promises what THIS video gives the viewer. Use only facts the speaker states: no number, name,
   result or claim that is not in the lines. No emojis, hashtags, quotes or dashes.
2. rehook: the number of the line where a mid-video rehook should appear: between 35% and 65% of the way through,
   right before a new point, a turn, a reveal or the most useful part. Then 2 to 5 words of on-screen text that renew
   curiosity at that moment (for example "But here's the catch"), in the same language. No claims.
3. suggest: the two hook types that suit this recording best, from: verbal (the speaker's own strongest line opens
   the reel; only if one line is strong on its own), title, interrupt (a quick deliberate punch-in early on), rehook
   (only for reels longer than about 25 seconds).
Reply with ONLY JSON: {"title":"<text>","rehook":{"line":<n>,"text":"<text>"},"suggest":["<type>","<type>"]}"""

_SCRIPT_AR = re.compile(r"[؀-ۿ]")
_SCRIPT_LAT = re.compile(r"[A-Za-zÀ-ÿ]")

def clean_line(text, lang, transcript, max_words=7, max_chars=48):
    """An AI-written on-screen line, or None. Dashes become commas; quotes, emojis and hashtags go; it must be short,
    in the reel's script, and every number in it must be one the speaker said."""
    if not isinstance(text, str):
        return None
    t = re.sub(r"\s*[—–]\s*", ", ", text)
    t = re.sub(r"[\"“”«»#*_`~<>\[\]{}|\\]", "", t)
    t = "".join(ch for ch in t if ch.isalnum() or ch.isspace() or ch in ".,!?؟،'’%:…&")
    t = re.sub(r"\s+", " ", t).strip(" ,;:")
    words = t.split()
    if not 2 <= len(words) <= max_words or len(t) > max_chars:
        return None
    if lang == "ar" and not _SCRIPT_AR.search(t) or lang in ("en", "fr") and (_SCRIPT_AR.search(t) or not _SCRIPT_LAT.search(t)):
        return None
    said = set(re.findall(r"\d+(?:[.,]\d+)?", transcript))
    if any(n not in said for n in re.findall(r"\d+(?:[.,]\d+)?", t)):
        return None                                        # a number the speaker never said is a claim we cannot make
    return t

def _rehook_line(ls, pick=None):
    """The line a rehook goes before: the model's pick if it falls in the middle of the reel, else the first line in
    the middle that turns to a new point, else the line nearest the middle."""
    if len(ls) < 4:
        return None
    t0, t1 = ls[0]["s"], ls[-1]["e"]
    span = max(t1 - t0, 0.1)
    mid = [ln for ln in ls if 0.35 <= (ln["s"] - t0) / span <= 0.65]
    if not mid:
        return None
    if isinstance(pick, int) and not isinstance(pick, bool) and any(ln["n"] == pick for ln in mid):
        return next(ln for ln in mid if ln["n"] == pick)
    turns = [ln for ln in mid if TURN.search(ln["text"].strip().lower())]
    return turns[0] if turns else min(mid, key=lambda ln: abs((ln["s"] - t0) / span - 0.5))

def extras(words, language="en", brand="", seed=0):
    """Title and rehook text for this recording, and the model's suggested hook types.
    Returns {"title", "rehook": {"s", "text"} or None, "suggest": [...], "by"}. Times are SOURCE seconds."""
    ls = lines(words)
    lang = language if language in REHOOK_LINES else "en"
    transcript = " ".join(w["w"] for w in words)
    title, rk_text, rk_pick, suggest, by = None, None, None, [], "rules"
    if ls and llm.available():
        try:
            text = llm.complete(EXTRA_SYSTEM, (f"About the creator (their own profile):\n{brand}\n\n" if brand else "")
                                + f"Language of the reel: {lang}\n" + "\n".join(f"{ln['n']}: [{ln['s']:.1f}s] {ln['text']}" for ln in ls)[:8000], 500)
            obj = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
            title = clean_line(obj.get("title"), lang, transcript)
            rk = obj.get("rehook") if isinstance(obj.get("rehook"), dict) else {}
            rk_text, rk_pick = clean_line(rk.get("text"), lang, transcript, 5, 34), rk.get("line")
            suggest = [x for x in (obj.get("suggest") or []) if x in TYPES][:3] if isinstance(obj.get("suggest"), list) else []
            by = "model"
        except Exception:
            pass
    if not title:                                          # the speaker's own most promising words
        scored = [(_rule_score(ln, len(ls))[0], ln) for ln in ls]
        scored = [(sc, ln) for sc, ln in scored if sc is not None]
        if scored:
            title = _screen_text(max(scored, key=lambda x: x[0])[1]["text"])
    ln = _rehook_line(ls, rk_pick)
    if ln and not rk_text:
        pool = REHOOK_LINES[lang]
        rk_text = pool[(seed + len(ls)) % len(pool)]
    return {"title": title, "rehook": {"s": round(ln["s"], 3), "text": rk_text, "line": ln["n"]} if ln and rk_text else None,
            "suggest": suggest, "by": by}

def choose(available, suggest=(), out_dur=30.0, seed=0, requested=None, have_title=False):
    """Which hook types this reel gets: what the creator asked for, or about two chosen for the recording
    (three when the reel is longer than 50 s). available: the types that can be built here.
    have_title: the creator's own title banner is on, so a title hook is already there and counts as one."""
    avail = [t for t in TYPES if t in available]
    if requested is not None:
        return [t for t in TYPES if t in requested and (t in avail or t == "title" and have_title)]
    want = 3 if out_dur >= 50 else 2
    picked = ["title"] if have_title else []
    order = [t for t in suggest if t in avail]
    rest = ["rehook", "title", "interrupt"] if out_dur >= 25 else ["title", "interrupt"]
    k = seed % (len(rest) + (1 if out_dur >= 25 else 0))   # vary from reel to reel; long reels lean towards a rehook
    rest = rest[k:] + rest[:k] if k < len(rest) else rest
    order += [t for t in ["verbal"] + rest if t in avail]
    for t in order:
        if len(picked) >= want:
            break
        if t not in picked and not (t == "rehook" and out_dur < 20):
            picked.append(t)
    return [t for t in TYPES if t in picked]
