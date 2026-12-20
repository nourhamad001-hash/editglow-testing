"""Edit orders said out loud while recording, done at the moment they are said.

"zoom in", "black and white", "write three steps", "show the trial balance", "split screen", "put it behind me",
"change the background", then "remove it" / "back to normal". Arabic (Lebanese), French and English, often mixed.

Two readers find them:
- a phrase list (fast, works without any outside service), and
- the AI, for orders said naturally ("look at this number", "خلّيني فرجيكم"), when a key is set. Its answer is
  checked: the index must exist, the action must be one we do, and its words must sit where it says.

Timing: the effect starts on the first word of the order, or on the hand gesture that goes with it (a snap, a
point, an open hand) when one is seen within a moment of the words. It stays until "remove it" / "back to normal"
(or its opposite: "zoom out" ends "zoom in"); one-off visuals (a text, a screen) last a few seconds unless an
end order follows soon after.
"""
import json, re
from .takes import norm, _w

ACTIONS = ("zoom_in", "zoom_out", "bw", "text", "show", "split", "behind", "background", "punch", "normal")
PERSIST = {"zoom_in", "bw", "background"}         # stay on until ended (or until the reel ends)
TRANSIENT = {"text": 2.6, "show": 3.2, "split": 4.0, "behind": 3.0, "punch": 0.5}
NAMES = {"zoom_in": "zoom in", "zoom_out": "zoom out", "bw": "black and white", "text": "words on screen",
         "show": "a screen or picture", "split": "split screen", "behind": "words behind you (cut-out)",
         "background": "new background (cut-out)", "punch": "quick punch-in", "normal": "back to normal"}

# phrase -> action. Written as said; matched on the spelling-tolerant form (takes.norm), word by word.
PHRASES = {
    "zoom_in": ["zoom in", "zoom on", "zoom into", "closer", "close up", "push in", "zoomer", "plus pres", "gros plan",
                "زوم ان", "زوم إن", "زوم", "زووم", "كبر الصوره", "كبري الصوره", "قرب الكاميرا", "قربي الكاميرا", "زوملي"],
    "zoom_out": ["zoom out", "pull back", "wide shot", "dezoome", "dezoomer", "plan large", "زوم اوت", "زوم آوت",
                 "بعد الكاميرا", "بعدي الكاميرا", "صغر الصوره"],
    "bw": ["black and white", "noir et blanc", "ابيض واسود", "ابيض و اسود", "اسود وابيض", "اسود و ابيض"],
    "split": ["split screen", "ecran partage", "سبليت سكرين", "قسم الشاشه", "قسمي الشاشه"],
    "behind": ["behind me", "derriere moi", "ورايي", "وراي", "خلفي"],
    "background": ["change the background", "new background", "change le fond", "nouveau fond", "غير الخلفيه",
                   "غيري الخلفيه", "خلفيه جديده"],
    "normal": ["back to normal", "remove it", "remove that", "take it off", "clear the screen", "normal again",
               "retour a la normale", "enleve ca", "enleve le", "enleve-le", "رجع عادي", "رجعي عادي", "رجعها عادي",
               "رجعو عادي", "شيلها", "شيلو", "شيليها", "رجعنا عادي"],
    "text": ["write", "text on screen", "on screen", "ecris", "ecrit a l'ecran", "اكتب", "اكتبي", "كتبلكن", "كتبلكم"],
    "show": ["let me show you", "i'll show you", "look at this", "check this out", "here is the", "je vous montre",
             "regardez", "رح فرجيكم", "رح فرجيكن", "خليني فرجيكم", "خليني فرجيكن", "شوفو هيدا", "شوفوا هيدا", "فرجيكم"],
}
# Single words that are also ordinary speech: an order only when they open a phrase (after a pause).
AMBIGUOUS = {"write", "closer", "زوم", "زووم", "regardez", "فرجيكم", "اكتب", "اكتبي", "on screen", "ecris", "شيلها", "شيلو"}
# Orders that are pure instructions (never content): these words can be cut out of the reel on request.
CUTTABLE = {"zoom_in", "zoom_out", "bw", "split", "background", "normal"}


def _toks(words):
    return [norm(_w(w)[0]) for w in words]


def _phrase_toks():
    out = []
    for act, phs in PHRASES.items():
        for ph in phs:
            t = [norm(x) for x in ph.split() if norm(x)]
            if t:
                out.append((act, t, ph))
    out.sort(key=lambda x: -len(x[1]))               # longest first: "zoom out" before "zoom"
    return out


def find_said(words):
    """Orders found by the phrase list: [{action, i0, i1, text, by}] with word indices (i1 inclusive)."""
    W = [_w(w) for w in words]
    toks = [norm(x[0]) for x in W]
    found, used = [], set()
    for act, ph, raw in _phrase_toks():
        L = len(ph)
        for i in range(len(toks) - L + 1):
            if any(k in used for k in range(i, i + L)):
                continue
            if toks[i:i + L] != ph:
                continue
            if act == "zoom_in" and L == 1 and i + 1 < len(toks) and toks[i + 1] in ("out", "اوت", "آوت"):
                continue
            if raw in AMBIGUOUS and i > 0 and W[i][1] - W[i - 1][2] < 0.25:
                continue                                   # mid-sentence: ordinary speech, not an order
            o = {"action": act, "i0": i, "i1": i + L - 1, "said": " ".join(x[0] for x in W[i:i + L]), "by": "words"}
            if act in ("text", "behind"):
                # the words to show: what follows the order, up to a pause or a sentence end (at most 5 words)
                j, txt = i + L, []
                while j < len(W) and len(txt) < 5:
                    if txt and W[j][1] - W[j - 1][2] > 0.45:
                        break
                    txt.append(W[j][0].strip())
                    if re.search(r"[.!?؟،,]$", W[j][0].strip()):
                        break
                    j += 1
                if act == "behind":
                    # "SUCCESS. Put it behind me": the words are what was said just before, back to the sentence end
                    # or the pause before them (at most 4 words), without "put it"
                    k = i
                    while k > 0 and norm(W[k - 1][0]) in ("put", "it", "this", "that", "حط", "حطو", "حطها", "mets", "le", "la"):
                        k -= 1
                    before = []
                    j = k - 1
                    while j >= 0 and len(before) < 4:
                        if before and (W[j + 1][1] - W[j][2] > 0.45 or re.search(r"[.!?؟]$", W[j][0].strip())):
                            break
                        before.insert(0, W[j][0].strip())
                        j -= 1
                    txt = before or txt
                    o["i_text"] = j + 1
                o["text"] = re.sub(r"[.!?؟،,]+$", "", " ".join(txt)).strip()[:48]
                if act == "text" and not o["text"]:
                    continue
            if act == "show":
                o["about"] = " ".join(x[0] for x in W[i + L:i + L + 8])
            found.append(o)
            used.update(range(i, i + L))
    return sorted(found, key=lambda o: o["i0"])


AI_PROMPT = """The speaker gives editing orders out loud while recording a short vertical video. Find every order,
explicit ("zoom in", "back to normal", "اكتب...", "écris...") or natural ("look at this number", "خليني فرجيكم"),
where she clearly expects something to change on screen at that moment.

Allowed actions:
- zoom_in, zoom_out, punch (a quick punch-in), bw (black and white), normal (end the effects that are on)
- text: words on screen; give "text" (2 to 5 words she says, copied from the transcript)
- show: a visual of what she talks about; give "about" (a few words) and optionally "screen", one of: {screens}
- split: split screen with a visual on top; give "about"
- behind: big words behind her (cut-out); give "text" (copied from the transcript)
- background: replace the background behind her (cut-out)
Do not invent orders: ordinary sentences are not orders. Language may be Lebanese Arabic, French or English.

Transcript, each word with its index:
{numbered}

Answer with JSON only: {{"orders": [{{"at": <index of the first word of the order>, "action": "...", "text": "...",
"about": "...", "screen": "..."}}]}}"""


def ai_prompt(words, screens=()):
    W = [_w(w) for w in words]
    numbered = " ".join(f"[{i}]{x[0].strip()}" for i, x in enumerate(W))
    return AI_PROMPT.format(numbered=numbered, screens=", ".join(screens) or "trial_balance, bank_rec, sampling")


def parse_ai(text, words, screens=()):
    """The AI's orders, kept only when well-formed and anchored in the transcript."""
    m = re.search(r"\{.*\}", str(text or ""), re.S)
    try:
        items = json.loads(m.group(0)).get("orders", []) if m else []
    except Exception:
        items = []
    W = [_w(w) for w in words]
    toks = [norm(x[0]) for x in W]
    said = set(t for t in toks if t)
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or it.get("action") not in ACTIONS:
            continue
        try:
            i = int(it.get("at"))
        except Exception:
            continue
        if not 0 <= i < len(W):
            continue
        o = {"action": it["action"], "i0": i, "i1": min(len(W) - 1, i + 1), "said": " ".join(x[0] for x in W[i:i + 3]),
             "by": "ai"}
        if it["action"] in ("text", "behind"):
            txt = " ".join(str(it.get("text") or "").split())[:48]
            # words on screen must be words she said
            if not txt or not all(norm(x) in said for x in txt.split() if norm(x)):
                continue
            o["text"] = txt
        if it["action"] in ("show", "split"):
            o["about"] = " ".join(str(it.get("about") or "").split())[:80]
            if it.get("screen") in screens:
                o["screen"] = it["screen"]
        out.append(o)
    return out


def merge(said, ai):
    """Phrase-list orders win; an AI order of the same action within 3 words of one is the same order."""
    out = list(said)
    for a in ai:
        if not any(a["action"] == s["action"] and abs(a["i0"] - s["i0"]) <= 3 for s in out):
            out.append(a)
    return sorted(out, key=lambda o: o["i0"])


def plan(orders, words, duration, gestures=(), sync_window=(-0.5, 0.6)):
    """Orders (word indices, SOURCE words) -> effects in SOURCE seconds:
    [{kind, t0, t1, said, at, sync, text?, about?, screen?, by}]"""
    W = [_w(w) for w in words]
    effects, open_ = [], {}
    gest = sorted(gestures or [], key=lambda g: g["t"])
    used_g = set()

    # a snap or a point is a deliberate signal; an open hand is also how people talk, so it must sit closer to the words
    PRIORITY = {"snap": 0.0, "point": 0.1, "victory": 0.1, "thumb_up": 0.1, "open_hand": 0.25}
    def sync(t):
        best, score = None, None
        for k, g in enumerate(gest):
            if k in used_g:
                continue
            d = g["t"] - t
            lo, hi = (max(sync_window[0], -0.35), min(sync_window[1], 0.45)) if g["kind"] == "open_hand" else sync_window
            if lo <= d <= hi:
                sc = abs(d) + PRIORITY.get(g["kind"], 0.2)
                if score is None or sc < score:
                    best, score = k, sc
        if best is None:
            return t, "word"
        used_g.add(best)
        return gest[best]["t"], "gesture:" + gest[best]["kind"]

    def close(kind, t):
        e = open_.pop(kind, None)
        if e is not None:
            e["t1"] = max(e["t0"] + 0.3, t)

    for o in orders:
        t_word = W[o["i0"]][1]
        t, how = sync(t_word)
        act = o["action"]
        base = {"said": o.get("said", ""), "at": round(t_word, 3), "sync": how, "by": o.get("by", "words"),
                "i0": o["i0"], "i1": o["i1"]}
        if act == "normal":
            for k in list(open_):
                close(k, t)
            # one-off visuals that are still on also end here
            for e in effects:
                if e["t0"] < t < e["t1"] and e["kind"] in TRANSIENT and e.get("ended_by") is None:
                    e["t1"], e["ended_by"] = t, "normal"
            effects.append(dict(base, kind="normal", t0=t, t1=t))
            continue
        if act == "zoom_out":
            close("zoom_in", t)
            effects.append(dict(base, kind="zoom_out", t0=t, t1=t))
            continue
        if act in PERSIST:
            close(act, t)                                   # the same order again restarts it
            e = dict(base, kind=act, t0=t, t1=duration)
            open_[act] = e
            effects.append(e)
            continue
        dur = TRANSIENT.get(act, 3.0)
        e = dict(base, kind=act, t0=t, t1=min(duration, t + dur))
        for k in ("text", "about", "screen"):
            if o.get(k):
                e[k] = o[k]
        effects.append(e)
    # a one-off visual followed by "remove it"/"back to normal" within 12 s stays until then
    ends = [e["t0"] for e in effects if e["kind"] == "normal"]
    for e in effects:
        if e["kind"] in TRANSIENT and e.get("ended_by") is None:
            nxt = [t for t in ends if e["t0"] < t <= e["t0"] + 12.0]
            if nxt:
                e["t1"], e["ended_by"] = nxt[0], "normal"
    return [e for e in effects]


def to_output(effects, src_to_out, kept, offset=0.0, out_dur=None):
    """SOURCE seconds -> reel seconds. An order said inside a removed part is dropped, unless only its own words were
    cut (e["after"]: the moment just after them is in the reel)."""
    out = []
    for e in effects:
        if not kept(e["at"]) and not (e.get("after") is not None and kept(e["after"])):
            continue
        ne = dict(e)
        ne["word_at"] = round(src_to_out(e["at"]) + offset, 3)       # where the order's first word is in the reel
        ne["t0"] = round(src_to_out(e["t0"]) + offset, 3)
        ne["t1"] = round(src_to_out(e["t1"]) + offset, 3) if e["t1"] > e["t0"] else ne["t0"]
        if out_dur is not None:
            ne["t1"] = min(ne["t1"], out_dur)
        out.append(ne)
    return out


def cut_spans(orders, words):
    """Source spans of the order words that are pure instructions (for 'cut my order words')."""
    W = [_w(w) for w in words]
    spans = []
    for o in orders:
        if o["action"] in CUTTABLE and o.get("by") == "words":
            a = W[o["i0"]][1] - 0.05
            b = W[o["i1"]][2] + 0.05
            spans.append((round(a, 3), round(b, 3), "spoken edit order", o.get("said", "")))
    return spans


GESTURE_NAMES = {"snap": "your snap", "point": "your pointing hand", "open_hand": "your open hand",
                 "victory": "your two fingers", "thumb_up": "your thumb up"}


def _quote(words, i, n=10):
    """Up to n words she says from index i, stopping at a sentence end."""
    W = [_w(w) for w in words]
    out = []
    for j in range(i, min(len(W), i + n)):
        out.append(W[j][0].strip())
        if re.search(r"[.!?؟]$", W[j][0].strip()):
            break
    return re.sub(r"[.!?؟،,]+$", "", " ".join(out)).strip()


def to_engine(effects, src_words, cutout_on, screen_for=None):
    """Reel-timeline effects -> what the renderer does with them.
    Returns (camera events, picture effects, visual specs, notes, rows for the edit notes)."""
    events, fx, specs, notes, rows = [], [], [], [], []
    for e in effects:
        k, t0, t1 = e["kind"], float(e["t0"]), float(e["t1"])
        did = ""
        if k == "zoom_in":
            events.append({"kind": "hold", "t": t0, "dur": round(max(0.6, t1 - t0), 3), "amt": 0.16, "order": True})
            did = "zoomed in"
        elif k == "zoom_out":
            if any(x["kind"] == "zoom_in" and abs(float(x["t1"]) - t0) < 0.05 for x in effects):
                did = "zoomed back out"
            else:
                events.append({"kind": "wide", "t": t0, "dur": 2.5, "order": True})
                did = "pulled back to the wide framing"
        elif k == "punch":
            events.append({"kind": "punch", "t": t0, "dur": 0.45, "amt": 0.12, "order": True})
            did = "quick punch-in"
        elif k == "bw":
            fx.append({"kind": "bw", "t0": t0, "t1": t1})
            did = "black and white"
        elif k == "text":
            specs.append({"type": "card", "text": e["text"], "at": round(t0, 3), "dur": round(max(1.0, t1 - t0), 2),
                          "y": 0.17, "own": True, "order": True})
            did = f'wrote "{e["text"]}" on screen'
        elif k in ("show", "split"):
            i_after = int(e.get("i1", e.get("i0", 0))) + 1
            screen = e.get("screen") or (screen_for(src_words, i_after, i_after + 8) if screen_for else None)
            sp = {"type": "screen", "at": round(t0, 3), "dur": round(max(1.2, t1 - t0), 2),
                  "layout": "split" if k == "split" else "full", "when": e.get("said", "")[:60], "order": True, "title": ""}
            if screen:
                sp["screen"] = screen
            else:                                          # no matching screen: the next words said, set big
                sp["screen"], sp["fields"] = "quote", {"text": _quote(src_words, i_after) or e.get("about", "")[:80]}
            specs.append(sp)
            did = ("split screen with " if k == "split" else "showed ") + ("a screen of your words" if sp["screen"] == "quote"
                                                                          else f'the "{sp["screen"].replace("_", " ")}" screen')
        elif k == "behind":
            if cutout_on:
                fx.append({"kind": "behind", "t0": t0, "t1": t1, "text": e.get("text", "")})
                did = f'put "{e.get("text", "")}" behind you'
            elif e.get("text"):
                specs.append({"type": "card", "text": e["text"], "at": round(t0, 3), "dur": round(max(1.0, t1 - t0), 2),
                              "y": 0.15, "own": True, "order": True})
                did = f'wrote "{e["text"]}" on screen (behind you needs the Cut-out effects option)'
                notes.append("words behind you need the Cut-out effects option, so they were written on screen instead")
        elif k == "background":
            if cutout_on:
                fx.append({"kind": "background", "t0": t0, "t1": t1})
                did = "changed the background"
            else:
                did = "not done: changing the background needs the Cut-out effects option"
                notes.append("a background change was asked for out loud; switch on Cut-out effects to have it done")
        elif k == "normal":
            did = "back to normal"
        sync = e.get("sync", "word")
        rows.append({"at": round(t0, 2), "until": round(t1, 2) if t1 > t0 else None, "said": e.get("said", ""),
                     "word_at": e.get("word_at"),
                     "did": did, "on": GESTURE_NAMES.get(sync.split(":", 1)[1], "your gesture") if sync.startswith("gesture:")
                     else "your words", "by": e.get("by", "words")})
    return events, fx, specs, notes, rows


def instruction_spans(orders, words):
    """SOURCE spans of words that are only instructions to the editor ("zoom in", "back to normal", "write",
    "put it behind me"): they stay in the sound when nothing is cut, but are not written in the captions."""
    W = [_w(w) for w in words]
    spans = []
    for o in orders:
        if o.get("by") != "words":
            continue
        a_i, b_i = o["i0"], o["i1"]
        if o["action"] in CUTTABLE or o["action"] == "text":
            pass
        elif o["action"] == "behind":
            while a_i > 0 and norm(W[a_i - 1][0]) in ("put", "it", "this", "that", "حط", "حطو", "حطها", "mets", "le", "la"):
                a_i -= 1
        else:
            continue
        spans.append((round(W[a_i][1] - 0.02, 3), round(W[b_i][2] + 0.02, 3)))
    return spans
