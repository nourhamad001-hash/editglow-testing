"""The AI helpers around an edit. All three read what the speaker actually said; none of them changes a reel by itself.

  caption()   the post caption that goes under the reel (Instagram, TikTok, LinkedIn)
  suggest()   after an edit: a few concrete changes a good editor would make, each one a list of the same edit
              operations the change-by-typing box uses (director.validate checks them; anything else is dropped)
  draft()     before an edit: instruction lines for "Direct the edit" and a title banner, from the transcript of the
              upload; every line is re-read by the instruction parser and must point at words really said

The creator's brand profile (brand.context) is passed as their own description of themselves. The transcript is the
customer's own speech. Both are data for the model; what comes back is checked against a closed format, never run."""
import json, re
from . import directives, director, llm, transcribe

GOALS = {"reach": "reach new people", "trust": "build trust", "sales": "move warm viewers to buy or book"}

CAPTION_SYSTEM = """You write the caption that goes under a short talking-head video on Instagram, TikTok or LinkedIn.
Write for the viewer, in the language of the transcript. If the speaker mixes languages, write the way they speak.
Rules:
1. Line one is a headline that makes people tap "more": it opens a question, raises the stakes, or names something
   specific from the video. It must not repeat the video's spoken opening word for word.
2. Never open with a greeting or warm-up ("Hey guys", "In this video", "Welcome back", "Today I want to talk about").
3. Then two to four short lines with the context or the key takeaway, in plain words. Promise only what the video
   delivers. Never invent facts, numbers, names, results or quotes.
4. End with exactly one call to action that fits the goal:
   reach: send it to someone who needs it, or follow for the next one.
   trust: save it for later, or comment their answer to one simple question.
   sales: one clear next step (comment or message a keyword, or the link in bio).
   If the creator has a usual call to action that fits the goal, use it.
5. Last line: three to five relevant hashtags, starting with the creator's own hashtags if they have any.
6. Sound like a person: short sentences, no hype words (game-changer, unlock, revolutionary, ultimate), at most two
   emojis, no em dashes, no quotation marks around the caption.
7. Keep it under 600 characters before the hashtags.
Reply with the caption only."""

_CTA = {"en": {"reach": "Send this to someone who needs it.", "trust": "Save this for later.",
               "sales": "Comment INFO and I will send you the details."},
        "fr": {"reach": "Envoie-la à quelqu'un qui en a besoin.", "trust": "Enregistre-la pour plus tard.",
               "sales": "Commente INFO et je t'envoie les détails."},
        "ar": {"reach": "ابعتها لحدا بيحتاجها.", "trust": "احفظها لبعدين.", "sales": "اكتب INFO بالتعليقات وببعتلك التفاصيل."}}

def _tidy(text, limit=2200):
    t = (text or "").strip().strip('"“”').strip()
    t = re.sub(r"\s*[—–]\s*", ", ", t)                    # em and en dashes read as machine-written
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t[:limit].strip()

def _sentences(transcript):
    return [s.strip() for s in re.split(r"(?<=[.!?؟])\s+", transcript or "") if len(s.split()) >= 4]

def caption(transcript, language="en", hook_text="", goal="trust", brand_ctx="", hashtags=(), cta=""):
    """Returns {"caption": str, "by": "model" | "rules"}."""
    goal = goal if goal in GOALS else "trust"
    if llm.available():
        try:
            user = (f"Goal of this post: {goal} ({GOALS[goal]}).\n"
                    + (f"The video's spoken opening (do not repeat it word for word): {hook_text}\n" if hook_text else "")
                    + (f"About the creator (their own profile):\n{brand_ctx}\n" if brand_ctx else "")
                    + f"Language of the video: {transcribe.language_name(language)}\n\nTranscript:\n{(transcript or '')[:6000]}")
            out = _tidy(llm.complete(CAPTION_SYSTEM, user, 700))
            if len(out) >= 40:
                return {"caption": out, "by": "model"}
        except Exception as e:
            print(f"caption writer fell back to rules: {type(e).__name__}", flush=True)
    s = _sentences(transcript)
    first = next((x for x in s if x != hook_text), s[0] if s else (transcript or "")[:120])
    body = " ".join(x for x in s[1:3] if x != first)
    line_cta = cta or _CTA.get(language, _CTA["en"])[goal]
    tags = " ".join("#" + t for t in list(hashtags)[:5])
    return {"caption": _tidy("\n\n".join(x for x in (first, body, line_cta, tags) if x)), "by": "rules"}

SUGGEST_SYSTEM = """You are a senior short-form video editor reviewing a finished vertical talking-head reel.
From what is said (the transcript, timed on the reel), the visuals already in it and the current style, suggest up to
%d concrete changes that would make viewers watch longer or understand faster. Think about: a weak or slow opening,
a part that rambles and could be cut, a moment that needs a picture or a short clip, a key phrase worth a text card,
captions that are hard to read, a title banner that would frame the topic.
Respect the creator's profile and taste if given. If the creator asks a question, answer it through your suggestions.
Each suggestion must be doable with these operations only (anything else is ignored):
%s
Reply with ONLY a JSON object:
{"reply": "<one or two sentences to the creator, in their language>",
 "suggestions": [{"title": "<short label, in the creator's language>", "why": "<one sentence>", "ops": [ ... ]}]}
Never invent transcript words: copy "when", "from_text" and "to_text" exactly from the transcript."""

def _ops_doc():
    return director.SYSTEM.split("Allowed operations (anything else is ignored):", 1)[1].split("If the request cannot", 1)[0].strip()

def suggest(transcript_lines, visuals, style_now, brand_ctx="", question="", n=5):
    """Returns {"reply", "suggestions": [{"title", "why", "ops"}], "by"}. Needs the language model."""
    if not llm.available():
        return {"reply": "The AI helper is not switched on for this service.", "suggestions": [], "by": "none"}
    user = ("Transcript (reel timeline):\n" + "\n".join(transcript_lines)[:6000]
            + "\n\nVisuals now:\n" + ("\n".join(f"{i}: {json.dumps(v, ensure_ascii=False)}" for i, v in enumerate(visuals)) or "none")
            + "\n\nStyle now: " + json.dumps(style_now)
            + (f"\n\nAbout the creator (their own profile):\n{brand_ctx}" if brand_ctx else "")
            + (f"\n\nThe creator asks: {question[:500]}" if question else ""))
    try:
        text = llm.complete(SUGGEST_SYSTEM % (n, _ops_doc()), user, 1800)
        obj = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    except Exception as e:
        print(f"suggestions failed: {type(e).__name__}", flush=True)
        return {"reply": "The AI helper could not answer just now. Try again in a minute.", "suggestions": [], "by": "error"}
    out = []
    for sg in (obj.get("suggestions") if isinstance(obj.get("suggestions"), list) else [])[:n]:
        if not isinstance(sg, dict):
            continue
        ops, _ = director.validate(sg.get("ops"), len(visuals))
        title = director._text(90)(sg.get("title"))
        if ops and title:
            out.append({"title": title, "why": director._text(220)(sg.get("why")) or "", "ops": ops})
    return {"reply": director._text(400)(obj.get("reply")) or "", "suggestions": out, "by": "model"}

DRAFT_SYSTEM = """You help a creator plan the edit of their talking-head recording before it is edited.
You get the recording's transcript as timed lines, in any language. Propose:
- "banner": a title shown at the top of the reel, at most 6 words, in the transcript's language; or "" if none fits.
- "lines": up to %d edit instructions, each in exactly one of these English formats:
    add b-roll of <English description of a concrete scene, no faces, no readable text> when I say "<2 to 4 consecutive words copied exactly from the transcript>" for <2 to 4> seconds
    add a video of <English description> when I say "<words copied exactly>" for 3 seconds, split screen
    show text "<1 to 3 words the speaker actually says>" when I say "<words copied exactly>"
  Pick moments where a visual helps the viewer picture what is said. Keep the first 2 seconds and the closing call to
  action on the speaker. Never put two instructions within 3 seconds of each other.
- "tips": up to 3 short tips in the creator's language (for example which line would make the strongest opening).
Respect the creator's profile and taste if given. Never invent facts, numbers or names.
Reply with ONLY a JSON object: {"banner": "...", "lines": ["..."], "tips": ["..."]}"""

_FORMS = [re.compile(r'^add b-roll of [^"]{4,200} when I say "[^"]{2,80}"( for \d+(\.\d+)? seconds)?$', re.I),
          re.compile(r'^add a video of [^"]{4,200} when I say "[^"]{2,80}" for \d+(\.\d+)? seconds(, split screen)?$', re.I),
          re.compile(r'^show text "[^"]{1,40}" when I say "[^"]{2,80}"$', re.I)]

def _anchor_time(words, phrase):
    """Where the words are said (seconds), or None if they are not in the transcript."""
    toks = [transcribe.norm(w["w"]) for w in words]
    want = [transcribe.norm(t) for t in str(phrase).split() if transcribe.norm(t)]
    for i in range(len(toks) - len(want) + 1):
        if want and toks[i:i + len(want)] == want:
            return words[i]["s"]
    return None

def draft(words, phrases, brand_ctx="", n=4):
    """Generate a draft and report rejected directions separately from AI failures."""
    empty = {"banner": "", "lines": [], "tips": [], "warnings": []}
    if not llm.available():
        return dict(empty, by="none", error="AI drafting is not configured. You can still write your own instructions.")
    user = ("Transcript:\n" + "\n".join(f"[{a:.1f}-{b:.1f}] {t}" for a, b, t in phrases)[:7000]
            + (f"\n\nAbout the creator (their own profile):\n{brand_ctx}" if brand_ctx else ""))
    try:
        text = llm.complete(DRAFT_SYSTEM % n, user, 1200)
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError("missing JSON object")
        obj = json.loads(match.group(0))
        if not isinstance(obj, dict) or not isinstance(obj.get("lines"), list):
            raise ValueError("invalid draft structure")
        if any(not isinstance(x, str) for x in obj["lines"]):
            raise ValueError("invalid instruction structure")
    except Exception as e:
        print(f"draft failed: {type(e).__name__}", flush=True)
        message = ("AI request timed out. Please try again, or write your own instructions."
                   if isinstance(e, TimeoutError) else
                   "AI request failed or returned an unreadable draft. Please try again, or write your own instructions.")
        return dict(empty, by="error", error=message)
    lines, times, warnings = [], [], []
    first = words[0]["s"] if words else 0.0
    for index, raw in enumerate(obj["lines"][:n * 2], 1):
        ln = raw.strip().strip("\\").strip()
        reason = None
        if not ln or len(ln) > 300 or not any(f.fullmatch(ln) for f in _FORMS):
            reason = "unsupported instruction format"
        else:
            beats, notes = directives.parse(ln)
            t = _anchor_time(words, beats[0]["when"]) if len(beats) == 1 and beats[0].get("when") else None
            if t is None:
                reason = "the quoted words were not found in the speech"
            elif t < first + 2.0:
                reason = "it covers the opening two seconds"
            elif any(abs(t - u) < 3.0 for u in times):
                reason = "it overlaps another suggested moment"
            elif any(w["e"] > t and w["s"] < t + float(beats[0].get("dur", 2.4)) for w in words) is False:
                reason = "its timing is outside the speech"
        if reason:
            warnings.append(f"Suggestion {index} skipped: {reason}.")
            continue
        lines.append(ln)
        times.append(t)
        if len(lines) >= n:
            break
    tips = [t for t in (director._text(200)(x) for x in
            (obj.get("tips") if isinstance(obj.get("tips"), list) else [])[:3]) if t]
    return {"banner": director._text(60)(obj.get("banner")) or "", "lines": lines,
            "tips": tips, "warnings": warnings, "by": "model"}
