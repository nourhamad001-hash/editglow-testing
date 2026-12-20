"""Prompt directing: plain typed instructions become visual beats.

    add b-roll of a server room with blinking lights when I say "moved to IT" for 3 seconds
    add a video of hands typing on a laptop at 0:41 for 3s, split screen
    show text "MINDSET" when I say "mindset"

One instruction per line. Each needs an anchor: the words being spoken (when I say "...") or a
time (at 0:12 / at 12s / at the start / at the end). This parser is rule-based and English-only;
free-form or Arabic instructions go through planner.py, which asks a language model for the same output."""
import re

_Q = r'["“”«»‘’\']'
_QUOTED = re.compile(_Q + r"(.+?)" + _Q)
_SAY = re.compile(r"\b(?:when|while|as|once|where)\s+(?:i|she|he|they|the speaker)?\s*(?:say|says|said|mention|mentions|talk about)\s*" + _Q + r"(.+?)" + _Q, re.I)
_TIME = re.compile(r"\bat\s+(?:(\d+):(\d\d)|(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\b)", re.I)
_DUR = re.compile(r"\bfor\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)\b", re.I)
_SPLIT = re.compile(r"\b(split(?:[ -]screen)?|top half|above me|keep me (?:visible|on screen)|picture[ -]in[ -]picture)\b", re.I)
_FULL = re.compile(r"\b(full[ -]?screen|cutaway|cut away)\b", re.I)

def parse(text):
    """Returns (beats, notes). Beats use the same fields as style['visuals']."""
    beats, notes = [], []
    for raw in re.split(r"[\n;]+", text or ""):
        line = raw.strip(" \t-*•")
        if not line:
            continue
        spec, rest = {}, line
        m = _SAY.search(rest)
        if m:
            spec["when"] = m.group(1).strip()
            rest = rest[:m.start()] + rest[m.end():]
        m = _TIME.search(rest)
        if m and "when" not in spec:
            spec["at"] = int(m.group(1)) * 60 + int(m.group(2)) if m.group(1) else float(m.group(3))
            rest = rest[:m.start()] + rest[m.end():]
        elif re.search(r"\bat the (start|beginning)\b", rest, re.I) and "when" not in spec:
            spec["at"] = 0.0
            rest = re.sub(r"\bat the (start|beginning)\b", "", rest, flags=re.I)
        elif re.search(r"\bat the end\b", rest, re.I) and "when" not in spec:
            spec["at"] = "end"
            rest = re.sub(r"\bat the end\b", "", rest, flags=re.I)
        m = _DUR.search(rest)
        if m:
            spec["dur"] = min(max(float(m.group(1)), 0.8), 8.0)
            rest = rest[:m.start()] + rest[m.end():]
        if _SPLIT.search(rest):
            spec["layout"] = "split"
            rest = _SPLIT.sub("", rest)
        elif _FULL.search(rest):
            spec["layout"] = "full"
            rest = _FULL.sub("", rest)
        quoted = _QUOTED.search(rest)
        low = rest.lower()
        if quoted and re.search(r"\b(text|card|title|keyword|word|words|label)\b", low):
            spec.update(type="card", text=quoted.group(1).strip())
            spec.setdefault("dur", 2.4)
        else:
            spec["type"] = "video" if re.search(r"\b(video|clip|footage|animation|animated|moving)\b", low) else "image"
            m = re.search(r"\b(?:of|showing|with)\s+(.+)$", rest.strip(" ,."), re.I)
            desc = (m.group(1) if m else re.sub(r"^\s*(add|insert|show|put|create|generate|make)\b", "", rest, flags=re.I))
            desc = re.sub(r"\s+", " ", desc).strip(" ,.")
            if len(desc) < 4:
                notes.append(f'instruction skipped, nothing to show: "{line}"')
                continue
            spec["prompt"] = desc
            spec.setdefault("layout", "full")
            spec.setdefault("dur", 3.0 if spec["type"] == "video" else 2.8)
        if "when" not in spec and "at" not in spec:
            notes.append(f'instruction skipped, it needs when I say "..." or at 0:12: "{line}"')
            continue
        beats.append(spec)
    return beats, notes
