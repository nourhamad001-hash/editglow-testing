"""The AI director: a typed request ("make the captions bigger and yellow, cut the part about X, put a
video of a server room when I say IT") becomes a short list of edit operations.

Two ways to get the operations: a language model that sees the transcript and the current edit, or,
when no model key is configured, a small set of rules for the most common requests.
Either way the operations are DATA checked against a fixed list before anything is applied: an
operation that is not on the list, or whose values are out of range, is dropped and reported. Nothing a
user or the model writes is ever executed."""
import copy, json, re
from . import directives, llm

COLORS = {"white": "#FFFFFF", "black": "#111111", "yellow": "#FFD400", "red": "#E53935", "green": "#2ECC71", "blue": "#0087FF",
          "orange": "#FE8100", "pink": "#FF4FA3", "magenta": "#FF005E", "purple": "#8E44AD", "teal": "#0E7C66", "gold": "#F5B700"}
_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
def _color(v):
    v = str(v).strip()
    v = COLORS.get(v.lower(), v)
    return v.upper() if _HEX.match(v) else None
def _num(lo, hi):
    return lambda v: min(max(float(v), lo), hi) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
def _enum(*opts):
    return lambda v: v if v in opts else None
def _bool(v):
    return v if isinstance(v, bool) else None
def _text(n):
    return lambda v: str(v).strip()[:n] if isinstance(v, str) and str(v).strip() else None

# The only style settings a request may touch, each with its validator.
STYLE = {
    "captions.enabled": _bool, "captions.size": _num(0.025, 0.07), "captions.fill": _color, "captions.highlight": _color,
    "captions.uppercase": _bool, "captions.mode": _enum("karaoke", "phrase", "word"), "captions.y": _num(0.15, 0.80),
    "captions.max_words": lambda v: int(v) if isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 7 else None,
    "captions.box": lambda v: None if v is None else _color(v),
    "zoom.mode": _enum("none", "punch", "push"), "zoom.amount": _num(1.0, 1.25), "zoom.float": _num(0.0, 0.012),
    "transitions.cut": _enum("soft", "hard"),
    "pacing.max_pause": _num(0.15, 1.0), "pacing.trim_pauses": _bool, "pacing.keep_pause": _num(0.06, 0.6),
    "pacing.gap_max": _num(0.1, 0.8),
    "progress_bar.enabled": _bool, "progress_bar.color": _color,
    "banner.enabled": _bool, "banner.text": _text(120), "banner.box": _color, "banner.fill": _color,
    "sfx.enabled": _bool,
    "boxes.opacity": _num(0.2, 1.0),
    "music.bed": _bool, "music.energy": _enum("calm", "lively", "max"), "music.level_db": _num(-40.0, 6.0),
    "music.duck": _bool, "music.under_db": _num(-24.0, 0.0), "music.start": _num(0.0, 36000.0),
    "music.fade_in": _num(0.0, 8.0), "music.fade_out": _num(0.0, 8.0),
}

def validate(ops, n_visuals):
    """Returns (clean_ops, notes). Unknown or malformed operations are dropped, never repaired by guessing."""
    out, notes = [], []
    for op in (ops if isinstance(ops, list) else [])[:12]:
        if not isinstance(op, dict):
            continue
        k = op.get("op")
        if k == "style" and op.get("path") in STYLE:
            v = STYLE[op["path"]](op.get("value"))
            if v is not None or (op["path"] == "captions.box" and op.get("value") is None):
                out.append({"op": "style", "path": op["path"], "value": v}); continue
        elif k == "add_visual":
            src = dict(op)
            spec = {"type": src.get("type")}
            if spec["type"] not in ("image", "video", "card"):
                notes.append("skipped a visual with an unknown type"); continue
            if isinstance(src.get("when"), str) and src["when"].strip():
                spec["when"] = src["when"].strip()[:80]
            elif isinstance(src.get("at"), (int, float)) and not isinstance(src.get("at"), bool) or src.get("at") == "end":
                spec["at"] = src["at"] if src["at"] == "end" else max(0.0, float(src["at"]))
            else:
                notes.append("skipped a visual with no moment to appear at"); continue
            spec["dur"] = min(max(float(src.get("dur", 3)) if isinstance(src.get("dur", 3), (int, float)) else 3.0, 0.8), 8.0)
            if spec["type"] == "card":
                t = _text(60)(src.get("text"))
                if not t:
                    continue
                spec["text"] = t
            else:
                p = _text(300)(src.get("prompt"))
                if not p and not isinstance(src.get("asset"), int):
                    continue
                if p:
                    spec["prompt"] = p
                if isinstance(src.get("asset"), int):
                    spec["asset"] = src["asset"]
                spec["layout"] = src.get("layout") if src.get("layout") in ("full", "split") else "full"
            out.append({"op": "add_visual", "spec": spec}); continue
        elif k == "remove_visual":
            if op.get("all") is True:
                out.append({"op": "remove_visual", "all": True}); continue
            if isinstance(op.get("index"), int) and 0 <= op["index"] < n_visuals:
                out.append({"op": "remove_visual", "index": op["index"]}); continue
        elif k == "change_visual" and isinstance(op.get("index"), int) and 0 <= op["index"] < n_visuals:
            ch = {"op": "change_visual", "index": op["index"]}
            if _text(300)(op.get("prompt")): ch["prompt"] = _text(300)(op["prompt"])
            if _text(60)(op.get("text")): ch["text"] = _text(60)(op["text"])
            if op.get("layout") in ("full", "split"): ch["layout"] = op["layout"]
            if op.get("type") in ("image", "video"): ch["type"] = op["type"]
            if isinstance(op.get("dur"), (int, float)): ch["dur"] = min(max(float(op["dur"]), 0.8), 8.0)
            if len(ch) > 2:
                out.append(ch); continue
        elif k == "cut" and _text(200)(op.get("from_text")):
            out.append({"op": "cut", "from_text": _text(200)(op["from_text"]), "to_text": _text(200)(op.get("to_text")) or None}); continue
        elif k == "fix_caption" and _text(80)(op.get("find")) and isinstance(op.get("replace"), str):
            out.append({"op": "fix_caption", "find": _text(80)(op["find"]), "replace": op["replace"].strip()[:80]}); continue
        notes.append(f"ignored an instruction the editor does not support ({str(k)[:30]})")
    return out, notes

# ---------- offline rules (no language model) ----------
def rules(prompt):
    ops, left = [], []
    for raw in re.split(r"[\n;]+|(?<=[a-z\"])\.\s+", prompt or ""):
        line = raw.strip(" \t-*.")
        low = line.lower()
        if not line:
            continue
        m = re.search(r'\b(?:replace|change|correct)\s+["“](.+?)["”]\s+(?:with|to|by)\s+["“](.*?)["”]', line, re.I)
        if m and re.search(r"caption|subtitle|word|text|replace|correct", low):
            ops.append({"op": "fix_caption", "find": m.group(1), "replace": m.group(2)}); continue
        m = re.search(r'\b(?:cut|remove|delete)\b.*?\bfrom\s+["“](.+?)["”]\s+(?:to|until|till)\s+["“](.+?)["”]', line, re.I)
        if m:
            ops.append({"op": "cut", "from_text": m.group(1), "to_text": m.group(2)}); continue
        m = re.search(r'\b(?:cut|remove|delete)\b\s+(?:the\s+)?(?:part|sentence|line|words?)\s*(?:where i say|that says|saying)?\s*["“](.+?)["”]', line, re.I)
        if m:
            ops.append({"op": "cut", "from_text": m.group(1), "to_text": None}); continue
        if re.search(r"\b(remove|delete|no)\b.*\b(all\s+)?(visuals|b-?roll|pictures|images|clips)\b", low):
            ops.append({"op": "remove_visual", "all": True}); continue
        m = re.search(r"\b(?:remove|delete)\b.*\bvisual\s*#?(\d+)", low)
        if m:
            ops.append({"op": "remove_visual", "index": int(m.group(1)) - 1}); continue
        if re.search(r"caption|subtitle", low):
            hit = False
            if re.search(r"\b(remove|no|hide|without)\b", low): ops.append({"op": "style", "path": "captions.enabled", "value": False}); hit = True
            if re.search(r"\b(bigger|larger|big)\b", low): ops.append({"op": "style", "path": "captions.size", "value": 0.052}); hit = True
            if re.search(r"\b(smaller|small)\b", low): ops.append({"op": "style", "path": "captions.size", "value": 0.032}); hit = True
            if re.search(r"\b(uppercase|capitals|all caps|caps)\b", low): ops.append({"op": "style", "path": "captions.uppercase", "value": True}); hit = True
            if re.search(r"\b(lowercase|no caps)\b", low): ops.append({"op": "style", "path": "captions.uppercase", "value": False}); hit = True
            if re.search(r"\b(higher|move up|up)\b", low): ops.append({"op": "style", "path": "captions.y", "value": 0.60}); hit = True
            if re.search(r"\b(lower|move down|down)\b", low) and "lowercase" not in low: ops.append({"op": "style", "path": "captions.y", "value": 0.76}); hit = True
            if re.search(r"one word|word by word", low): ops.append({"op": "style", "path": "captions.mode", "value": "word"}); hit = True
            for name in COLORS:
                if re.search(rf"\b{name}\b", low):
                    path = "captions.highlight" if re.search(r"highlight|accent|keyword", low) else "captions.fill"
                    ops.append({"op": "style", "path": path, "value": name}); hit = True; break
            if hit:
                continue
        if re.search(r"\bzoom", low):
            if re.search(r"\b(no|remove|without|stop)\b", low): ops.append({"op": "style", "path": "zoom.mode", "value": "none"})
            elif re.search(r"\b(more|stronger|bigger)\b", low): ops += [{"op": "style", "path": "zoom.mode", "value": "punch"}, {"op": "style", "path": "zoom.amount", "value": 1.15}]
            elif re.search(r"\b(slow|smooth|push)\b", low): ops.append({"op": "style", "path": "zoom.mode", "value": "push"})
            else: ops.append({"op": "style", "path": "zoom.mode", "value": "punch"})
            continue
        if "progress bar" in low:
            ops.append({"op": "style", "path": "progress_bar.enabled", "value": not re.search(r"\b(no|remove|without|hide)\b", low)}); continue
        m = re.search(r'\b(?:title|banner|headline)\b.*?["“](.+?)["”]', line, re.I)
        if m:
            ops += [{"op": "style", "path": "banner.enabled", "value": True}, {"op": "style", "path": "banner.text", "value": m.group(1)}]; continue
        if re.search(r"\b(tighter|faster|snappier|less pause|shorter pauses)\b", low):
            ops += [{"op": "style", "path": "pacing.max_pause", "value": 0.3}, {"op": "style", "path": "pacing.keep_pause", "value": 0.14},
                    {"op": "style", "path": "pacing.gap_max", "value": 0.24}]; continue
        if re.search(r"\b(breathe|breathing|slower|more natural|longer pauses|less rushed|too rushed|too fast)\b", low):
            ops += [{"op": "style", "path": "pacing.keep_pause", "value": 0.32}, {"op": "style", "path": "pacing.gap_max", "value": 0.55}]; continue
        m = re.search(r"\buse (?:my )?(?:visual|picture|clip|asset)\s*#?(\d+)\b", low)
        beats, _ = directives.parse(re.sub(r"\buse (?:my )?(?:visual|picture|clip|asset)\s*#?\d+\b", "add b-roll of library item", line, flags=re.I) if m else line)
        if beats:
            b = beats[0]
            if m:
                b.pop("prompt", None); b["asset"] = int(m.group(1))
            ops.append({"op": "add_visual", **b}); continue
        left.append(line)
    return ops, left

SYSTEM = """You are the editing assistant inside a talking-head reel editor. Turn the user's request into edit operations.
Reply with ONLY a JSON object: {"reply": "<one short sentence to the user, in their language>", "ops": [ ... ]}.
Allowed operations (anything else is ignored):
- {"op":"style","path":P,"value":V} where P is one of: %s
  colours are #RRGGBB; captions.size 0.025-0.07 (0.04 is normal); captions.y 0.15-0.80 (higher number = lower on screen);
  zoom.mode none|punch|push; captions.mode karaoke|phrase|word; boxes.opacity 0.2-1.0 is how solid the box behind
  any writing is (0.55 normal, 1.0 solid). Writing is always kept off the speaker's face; no operation can place it there.
- {"op":"add_visual","type":"image"|"video"|"card","when":"<2-4 consecutive words copied EXACTLY from the transcript>" or "at":<seconds>|"end",
   "dur":<0.8-8>,"layout":"full"|"split","prompt":"<English description, no faces, no text>" (image/video) or "text":"<words the speaker says>" (card)}
- {"op":"remove_visual","index":<n>} or {"op":"remove_visual","all":true}
- {"op":"change_visual","index":<n>, plus any of "prompt","text","layout","type","dur"}
- {"op":"cut","from_text":"<first words to remove, copied exactly>","to_text":"<last words to remove, copied exactly, or null for one phrase>"}
- {"op":"fix_caption","find":"<words as transcribed>","replace":"<correct words>"}
If the request cannot be done with these operations, return no ops and say so in reply. Never invent transcript words.""" % ", ".join(sorted(STYLE))

def plan(prompt, transcript_lines, visuals, style_now):
    """Returns {"ops", "reply", "notes", "by"}. by = "model" or "rules"."""
    prompt = (prompt or "").strip()[:2000]
    notes = []
    if llm.available():
        try:
            user = ("Transcript (output timeline):\n" + "\n".join(transcript_lines)[:6000] +
                    "\n\nVisuals now:\n" + ("\n".join(f"{i}: {json.dumps(v, ensure_ascii=False)}" for i, v in enumerate(visuals)) or "none") +
                    "\n\nStyle now: " + json.dumps(style_now) + "\n\nUser request:\n" + prompt)
            text = llm.complete(SYSTEM, user)
            obj = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
            ops, vnotes = validate(obj.get("ops"), len(visuals))
            return {"ops": ops, "reply": str(obj.get("reply") or "")[:300], "notes": vnotes, "by": "model"}
        except Exception as e:
            notes.append(f"the AI assistant was unavailable ({type(e).__name__}); used the built-in rules instead")
    raw, left = rules(prompt)
    ops, vnotes = validate(raw, len(visuals))
    notes += vnotes + [f'not understood: "{l[:80]}"' for l in left]
    return {"ops": ops, "reply": "", "notes": notes, "by": "rules"}

def find_span(words, from_text, to_text=None):
    """Locate text in the SOURCE word list. Returns (start_s, end_s, text) or None."""
    norm = lambda t: re.sub(r"[^\w]", "", t.lower())
    toks = [norm(w["w"]) for w in words]
    def locate(text, start=0):
        ph = [norm(t) for t in text.split() if norm(t)]
        for i in range(start, len(toks) - len(ph) + 1):
            if ph and toks[i:i + len(ph)] == ph:
                return i, i + len(ph) - 1
        return None
    a = locate(from_text)
    if not a:
        return None
    b = locate(to_text, a[0]) if to_text else a
    if not b:
        return None
    i, j = a[0], b[1]
    return words[i]["s"], words[j]["e"], " ".join(w["w"] for w in words[i:j + 1])

def apply(state, ops, source_words):
    """Apply validated operations to a project state. Returns (new_state, plain-language list of what changed)."""
    st, done = copy.deepcopy(state), []
    for op in ops:
        k = op["op"]
        if k == "style":
            sec, key = op["path"].split(".")
            st["over"].setdefault(sec, {})[key] = op["value"]
            if op["path"] == "banner.text":
                st["over"]["banner"]["enabled"] = True
            done.append(f"set {op['path'].replace('.', ' ').replace('_', ' ')} to {op['value']}")
        elif k == "add_visual":
            st["visuals"].append(op["spec"])
            s = op["spec"]
            done.append(f"added a {s['type']}" + (f": {s.get('prompt') or s.get('text') or 'from your library'}"[:70]))
        elif k == "remove_visual":
            if op.get("all"):
                done.append(f"removed all {len(st['visuals'])} visuals"); st["visuals"] = []
            elif op["index"] < len(st["visuals"]):
                st["visuals"].pop(op["index"]); done.append(f"removed visual {op['index'] + 1}")
        elif k == "change_visual" and op["index"] < len(st["visuals"]):
            v = st["visuals"][op["index"]]
            for f in ("prompt", "text", "layout", "type", "dur"):
                if f in op:
                    v[f] = op[f]
            if "prompt" in op:
                v.pop("asset", None)
            done.append(f"changed visual {op['index'] + 1}")
        elif k == "cut":
            span = find_span(source_words, op["from_text"], op.get("to_text"))
            if span:
                st["cuts"].append([round(span[0], 3), round(span[1], 3), span[2]])
                done.append(f'cut: "{span[2][:70]}"')
            else:
                done.append(f'could not find "{op["from_text"][:50]}" in the transcript, nothing cut')
        elif k == "fix_caption":
            st["fixes"].append([op["find"], op["replace"]])
            done.append(f'caption fix: "{op["find"]}" becomes "{op["replace"]}"')
    return st, done
