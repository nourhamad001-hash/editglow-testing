"""Automatic b-roll: a language model reads the timed transcript and proposes where a picture, a short clip
or a text card helps. Its answer is treated as data: every item is checked against a closed format, the
anchor words must really be in the transcript, and counts are capped at what the customer was quoted.
Needs ANTHROPIC_API_KEY. Tested against a local stand-in only, NOT against the live service."""
import json, re
from . import llm, transcribe

LEVELS = {"screens": {"images": 0, "videos": 0, "cards": 0},     # drawn screens only: free (see autovis.py)
          "light": {"images": 3, "videos": 0, "cards": 1},        # what the customer is quoted for
          "rich": {"images": 4, "videos": 1, "cards": 2}}
CLIP_SECONDS = 3

SYSTEM = """You are a short-form video editor planning b-roll for a vertical talking-head reel.
You get the transcript as timed phrases (any language). Choose moments where a visual helps the viewer picture
what is being said. Keep the first 2 seconds and the closing call to action on the speaker. Spread the visuals
out; never place two within 3 seconds of each other.
Return ONLY a JSON array. Each item:
{"type": "image" | "video" | "card", "when": "<2-3 consecutive words copied exactly from the transcript>",
 "dur": <seconds, 2 to 3.5>, "layout": "full" | "split",
 "prompt": "<English description of the picture: concrete scene, no readable text, no recognisable people>" (image/video),
 "text": "<1-3 words the speaker actually says>" (card)}
Cards may only quote the speaker. Never invent facts, numbers or names."""

def limits(level):
    return LEVELS.get(level)

def quote_generation(level):
    """Upper bound used for the quote: (pictures, seconds of video)."""
    lv = LEVELS.get(level)
    return (lv["images"], lv["videos"] * CLIP_SECONDS) if lv else (0, 0)

def _find(words, when):
    toks = [transcribe.norm(w["w"]) for w in words]
    want = [transcribe.norm(t) for t in str(when).split() if transcribe.norm(t)]
    for i in range(len(toks) - len(want) + 1):
        if want and toks[i:i + len(want)] == want:
            return words[i]["s"]
    return None

def validate(items, words, level, duration):
    """Keep only well-formed items anchored in the transcript, within the quoted counts. Returns (specs, notes)."""
    lv, out, notes, used, times = LEVELS[level], [], [], {"image": 0, "video": 0, "card": 0}, []
    cap = {"image": lv["images"], "video": lv["videos"], "card": lv["cards"]}
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or it.get("type") not in cap or not isinstance(it.get("when"), str):
            continue
        kind, t = it["type"], _find(words, it["when"])
        if t is None or t < 2.0 or t > duration - 2.0 or any(abs(t - u) < 3.0 for u in times):
            continue
        if used[kind] >= cap[kind]:
            if kind == "video" and used["image"] < cap["image"]:
                kind = "image"                             # more clips than quoted: keep the idea as a picture
            else:
                continue
        sp = {"type": kind, "when": " ".join(it["when"].split())[:60], "auto": True,
              "layout": it.get("layout") if it.get("layout") in ("full", "split") else "full"}
        try:
            sp["dur"] = float(CLIP_SECONDS) if kind == "video" else round(min(max(float(it.get("dur", 2.5)), 2.0), 3.5), 1)
        except (TypeError, ValueError):
            sp["dur"] = 2.5
        if kind == "card":
            text = re.sub(r"\s+", " ", str(it.get("text") or "")).strip()[:40]
            said = " ".join(transcribe.norm(w["w"]) for w in words)
            if not text or " ".join(transcribe.norm(x) for x in text.split()) not in said:
                continue                                   # a card may only quote the speaker
            sp["text"] = text
        else:
            prompt = re.sub(r"[\x00-\x1f]+", " ", str(it.get("prompt") or "")).strip()[:300]
            if len(prompt) < 8:
                continue
            sp["prompt"] = prompt
        used[kind] += 1
        times.append(t)
        out.append(sp)
    if not out:
        notes.append("automatic b-roll: the planner returned nothing usable, so no visuals were added")
    return out, notes

def plan(words, level, duration, phrases, brief="", brand=""):
    if level not in LEVELS:
        return [], []
    if not llm.available():
        return [], ["automatic b-roll is not switched on for this service, so none was added (not charged)"]
    lv = LEVELS[level]
    user = (f"Plan up to {lv['images']} image(s), {lv['videos']} video(s) and {lv['cards']} card(s).\n"
            + (f"Editor's brief: {brief[:500]}\n" if brief else "")
            + (f"About the creator (their own profile; match their audience and taste, and respect what they avoid):\n{brand}\n" if brand else "")
            + "Transcript:\n" + "\n".join(f"[{a:.1f}-{b:.1f}] {t}" for a, b, t in phrases))
    try:
        text = llm.complete(SYSTEM, user, 1200)
        items = json.loads(re.search(r"\[.*\]", text, re.S).group(0))
    except Exception as e:
        return [], [f"automatic b-roll planning failed ({type(e).__name__}), so none was added (not charged)"]
    return validate(items, words, level, duration)
