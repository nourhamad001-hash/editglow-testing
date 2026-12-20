"""What an edit costs, in credits. The price follows the work: how long the recording is, which
speech model it needs, whether a reference reel is analysed, and how many seconds of AI picture and
video are generated. Cutting, captions, banner, callouts and text cards are included in the edit price.

One table drives the quote shown before the edit and the final charge after it. Override any number
with REELFORGE_PRICING='{"video_per_second": 4}'. Defaults assume 1 credit is worth about 0.10 USD
at retail; they are starting points to be tuned once real generation costs are measured."""
import json, math, os

DEFAULTS = {
    "edit_per_minute": 5,          # per started minute of the uploaded recording
    "multilingual_per_minute": 2,  # extra per started minute for Arabic/French (much heavier speech model)
    "minimum": 5,                  # smallest charge for any edit
    "style_match": 3,              # analysing a reference reel
    "image": 2,                    # per generated picture
    "video_per_second": 3,         # per second of generated video clip
    "revision": 1,                 # re-editing a finished reel by prompt (no new transcription)
    "hook": 0,                     # hooks (verbal, title, pattern interrupt, rehook): included in every edit
    "cutout_per_minute": 3,        # cut-out effects (words behind you, new background), per started minute; first edit only,
                                   # and only charged when a cut-out effect was actually made
}

def table():
    t = dict(DEFAULTS)
    try:
        t.update({k: int(v) for k, v in json.loads(os.environ.get("REELFORGE_PRICING", "{}")).items() if k in DEFAULTS})
    except (ValueError, TypeError):
        pass
    return t

def planned_generation(specs):
    """Count what the instructions ask to generate: (pictures, seconds of video)."""
    images = sum(1 for s in specs if s.get("prompt") and s.get("type") == "image")
    clips = [s for s in specs if s.get("prompt") and s.get("type") == "video"]
    return images, sum(int(min(max(round(float(s.get("dur", 3))), 2), 15)) for s in clips)

def cost(duration_s, language="en", style_match=False, images=0, video_seconds=0, revision=False, hook=False,
         hook_version=False, cutout=False):
    """Returns {"total": int, "lines": [{"label", "credits"}]}.
    hook: hooks are part of this render (included unless REELFORGE_PRICING sets a hook price). hook_version: this
    render is only another opening of a finished reel, so it costs what any change to a finished reel costs."""
    t, minutes = table(), max(1, math.ceil(max(float(duration_s or 0), 1) / 60))
    if hook_version:
        lines = [{"label": "Another opening version", "credits": t["revision"]}]
        if images:
            lines.append({"label": f"{images} generated picture(s)", "credits": t["image"] * images})
        if video_seconds:
            lines.append({"label": f"{video_seconds} s of generated video", "credits": t["video_per_second"] * video_seconds})
        return {"total": int(sum(l["credits"] for l in lines)), "lines": lines}
    if revision:
        lines = [{"label": "Change to an existing reel", "credits": t["revision"]}]
    else:
        lines = [{"label": f"Edit, {minutes} min of recording", "credits": t["edit_per_minute"] * minutes}]
    if language == "auto" and not revision:               # reserved; returned if the recording turns out to be English
        lines.append({"label": f"Arabic or French speech if that is what we hear, {minutes} min",
                      "credits": t["multilingual_per_minute"] * minutes})
    elif language != "en" and not revision:
        lines.append({"label": f"{'Arabic' if language == 'ar' else 'French'} speech, {minutes} min",
                      "credits": t["multilingual_per_minute"] * minutes})
    if style_match:
        lines.append({"label": "Match a reference reel", "credits": t["style_match"]})
    if hook and not revision and t["hook"]:
        lines.append({"label": "Hooks", "credits": t["hook"]})
    if cutout and not revision and t["cutout_per_minute"]:
        lines.append({"label": f"Cut-out effects, {minutes} min", "credits": t["cutout_per_minute"] * minutes})
    if images:
        lines.append({"label": f"{images} generated picture(s)", "credits": t["image"] * images})
    if video_seconds:
        lines.append({"label": f"{video_seconds} s of generated video", "credits": t["video_per_second"] * video_seconds})
    total = sum(l["credits"] for l in lines)
    if total < t["minimum"] and not revision:
        lines.append({"label": "Minimum charge", "credits": t["minimum"] - total})
        total = t["minimum"]
    return {"total": int(total), "lines": lines}
