"""What a human editor takes out before the creative edit, for every language.

Joins three checks to the engine:
- takes.py: repeated lines (last take kept), false starts, cut-off words, hesitation sounds, speech the
  transcript has no words for, and set-up talk at the ends ("ok", "يلا", "خلص"); optionally an AI read
  of the transcript for restarts that use different words, accepted only when the transcript backs it up
- shotcheck.py: blur, face out of frame, looking away or down, reaching for the phone, shake, dark frames
- the speech regions the engine already found

Returns removals in the engine's format [(start, end, reason, text)] in SOURCE seconds, plus the bad
camera moments that happen while the speaker talks (to be covered by a visual)."""
import json, os, re, threading
from . import llm, shotcheck, takes
from .cuts import RESTARTS
from .transcribe import norm

REASONS = {
    "retake": "repeated line, last take kept",
    "false_start": "false start, later take kept",
    "stutter": "stutter",
    "cutoff": "cut-off word",
    "filler": "hesitation",
    "unworded": "stumble the transcript left out",
    "setup_head": "set-up before the first line",
    "setup_tail": "set-up after the last line",
}
SHOT_REASONS = {"blur": "blurry moment", "no_face": "moment without your face", "face_edge": "face cut off by the frame",
                "look_away": "looking away", "look_down": "looking down", "motion": "big movement (reaching, adjusting)",
                "shake": "shaky camera", "dark": "dark picture"}


def enabled(name, default="1"):
    return os.environ.get(name, default) not in ("0", "false", "off", "")


# ---------------------------------------------------------------- picture check, in the background

def start_shot_check(src_path, workdir, reuse_dir=None, face_model=None, track_hands=True):
    """Starts the picture check in a thread and returns wait() -> {"spans": [shotcheck.Span], "hands": [(t, [hand])]}.
    Hands (where they are, and gestures) are tracked in the same pass when the gesture model is installed.
    The result is saved as workdir/shots.json, so later versions of the reel reuse it."""
    os.makedirs(workdir, exist_ok=True)
    cache = os.path.join(workdir, "shots.json")
    for p in [cache] + ([os.path.join(reuse_dir, "shots.json")] if reuse_dir else []):
        if os.path.exists(p):
            try:
                with open(p) as f:
                    saved = json.load(f)
                res = {"spans": [shotcheck.Span(**s) for s in saved.get("spans", [])],
                       "hands": [(t, hs) for t, hs in saved.get("hands", [])]}
                if p != cache:
                    with open(cache, "w") as f:
                        json.dump(saved, f)
                return lambda timeout=None: res
            except Exception:
                pass
    if not enabled("REELFORGE_SHOT_CHECK"):
        return lambda timeout=None: {"spans": [], "hands": []}
    box = {}

    def run():
        rec = None
        try:
            fm = face_model if face_model and os.path.exists(face_model) else None
            if track_hands and enabled("REELFORGE_HANDS"):
                from . import hands as handslib
                rec = handslib.Recognizer()
            rep = shotcheck.analyze(src_path, fps=6.0, width=480, yunet_path=fm, hands=rec)
            box["spans"], box["hands"] = rep.spans, getattr(rep, "hands", [])
            with open(cache, "w") as f:
                json.dump({"spans": [s.dict() for s in rep.spans], "faces_checked": bool(rep.faces_checked),
                           "hands": box["hands"], "hands_checked": bool(rec and rec.available),
                           "summary": rep.summary()}, f)
        except Exception as e:                         # the edit goes on without it
            print(f"picture check failed: {type(e).__name__}: {e}", flush=True)
            box["spans"], box["hands"] = [], []
        finally:
            if rec is not None:
                rec.close()

    th = threading.Thread(target=run, daemon=True)
    th.start()

    def wait(timeout=300):
        th.join(timeout)
        return {"spans": box.get("spans", []), "hands": box.get("hands", [])}
    return wait


# ---------------------------------------------------------------- removals

def _snap(cut, regions, tol=0.7):
    """Word times that are estimated (local Arabic/French model) are only good to a few tenths of a second.
    A cut is kept only if both ends sit near a pause, and is then moved onto that pause."""
    starts = [s for s, _ in regions]
    ends = [e for _, e in regions]
    a = min((s for s in starts if abs(s - cut.start) <= tol), key=lambda s: abs(s - cut.start), default=None)
    b = min((s for s in starts if abs(s - cut.end) <= tol and s > (a or 0) + 0.15), key=lambda s: abs(s - cut.end), default=None)
    if a is None or b is None:
        return None
    # end the cut at the end of the speech just before the new take, leaving the pause in front of it
    prev_end = max((e for e in ends if e <= b + 1e-6), default=b)
    cut.start, cut.end = a, max(a + 0.1, min(b - 0.04, prev_end + 0.15))
    return cut


def _pad(cut, words):
    """Measured word times: take the cut a little before the first removed word (its onset) and stop
    just before the new take, so neither a clipped syllable nor the next take's onset is lost."""
    if cut.i0 > 0:
        prev_end = float(words[cut.i0 - 1]["e"])
        cut.start = max(prev_end + 0.02, cut.start - 0.10)
    if 0 <= cut.i1 < len(words) and cut.reason not in ("setup_tail",):
        cut.end = max(cut.start + 0.08, float(words[cut.i1]["s"]) - 0.05)
    return cut


def _ai_ranges(words, log, cache_dirs=()):
    """The AI's read of the transcript for restarts. Asked once per recording: later versions reuse the answer."""
    if not (llm.available() and enabled("REELFORGE_AI_RETAKES")) or len(words) < 8:
        return None
    for d in cache_dirs:
        p = os.path.join(d, "ai_retakes.json") if d else ""
        if p and os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as f:
                    saved = json.load(f)
                if saved.get("n") == len(words):
                    return saved.get("remove") or []
            except Exception:
                pass
    try:
        text = llm.complete("You return JSON only.", takes.llm_prompt(words)[:24000], 500)
        m = re.search(r"\{.*\}", text, re.S)
        out = (json.loads(m.group(0)).get("remove") if m else None) or []
    except Exception as e:
        log(f"AI check for restarts skipped ({type(e).__name__})")
        return None
    if cache_dirs and cache_dirs[0]:
        try:
            with open(os.path.join(cache_dirs[0], "ai_retakes.json"), "w", encoding="utf-8") as f:
                json.dump({"n": len(words), "remove": out}, f)
        except OSError:
            pass
    return out


def find_removals(words, regions, audio, sr, duration, timed, pacing, shot_spans=(), language="en", log=print, cache_dirs=()):
    """Returns (removals, covers, notes, stats).
    removals: [(start, end, reason, text)] SOURCE seconds; covers: [(start, end, kind)] bad moments while talking."""
    removals, notes, stats = [], [], {}
    if not words:
        return removals, [], notes, stats
    motion = [(s.start, s.end) for s in shot_spans if s.kind in ("motion", "shake")]
    retakes_on = pacing.get("remove_retakes", True)
    fillers_on = pacing.get("remove_fillers", True)

    plan = None
    if retakes_on or fillers_on:
        ai = _ai_ranges(words, log, cache_dirs) if retakes_on else None
        plan = takes.plan_cleanup(words, duration, audio if audio is not None and len(audio) else None, sr,
                                  motion_spikes=motion, llm_ranges=ai, use_unworded=timed and retakes_on,
                                  use_acoustic=retakes_on)
        for c in plan.cuts:
            if c.reason == "filler" and not fillers_on:
                continue
            if c.reason not in ("filler",) and not retakes_on:
                continue
            if c.reason in ("setup_head", "setup_tail") and c.i0 < 0:
                continue
            if timed:
                if c.i0 >= 0:
                    c = _pad(c, words)
            else:
                if c.reason in ("retake", "false_start", "stutter", "cutoff", "setup_head", "setup_tail"):
                    if c.i0 >= 0:
                        c = _snap(c, regions)
                        if c is None:
                            continue
                elif c.reason in ("filler", "unworded"):
                    continue                           # needs measured word times
            if c.end - c.start < 0.06:
                continue
            text = " ".join(w["w"] for w in words[c.i0:c.i1]) if c.i0 >= 0 else c.detail
            removals.append((round(c.start, 3), round(c.end, 3), REASONS.get(c.reason, c.reason), text[:200]))
        stats["takes"] = plan.stats
    # spoken restart phrases ("okay again", "one more time"): English only, as before
    if retakes_on and language == "en" and timed:
        toks = [norm(w["w"]) for w in words]
        for i in range(len(words)):
            for ph in RESTARTS:
                if toks[i:i + len(ph)] == ph:
                    removals.append((words[i]["s"], words[i + len(ph) - 1]["e"], "restart phrase", " ".join(ph)))

    # the picture: cut bad moments in pauses, cover the ones while talking
    covers = []
    if shot_spans:
        acts = shotcheck.actions(shot_spans, [{"start": w["s"], "end": w["e"]} for w in words])
        for a, b, kind in acts["cuts"]:
            removals.append((round(a, 3), round(b, 3), SHOT_REASONS.get(kind, kind), ""))
        covers = acts["cover"]
        notes += acts["notes"]
        stats["shots"] = {"cut": len(acts["cuts"]), "covered": len(covers)}
    removals = _merge(removals)
    if plan and plan.notes:
        notes += [n for n in plan.notes if not n.startswith("Removed ")]
    return removals, covers, notes, stats


def _merge(rem):
    rem = sorted(rem, key=lambda r: (r[0], -r[1]))
    out = []
    for a, b, why, txt in rem:
        if out and a < out[-1][1] - 1e-6:
            pa, pb, pw, pt = out[-1]
            out[-1] = (pa, max(pb, b), pw, (pt + " " + txt).strip()[:200] if txt and txt not in pt else pt)
        else:
            out.append((a, b, why, txt))
    return out


def summary(removals):
    """Plain sentence for the reel notes: what was taken out."""
    counts = {}
    for _, _, why, _ in removals:
        counts[why] = counts.get(why, 0) + 1
    if not counts:
        return ""
    return "Taken out: " + ", ".join(f"{n} × {why}" for why, n in counts.items()) + "."
