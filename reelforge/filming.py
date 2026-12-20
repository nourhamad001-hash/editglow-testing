"""Filming Assistant: the B-roll Bank's shot plans, and the checks run on an uploaded take.

A location (a place the creator films in, such as "Desk" or "Kitchen") has nine shots: the three
stages (Problem, Pursuit, Payoff) each filmed wide, medium and close. A built-in location already
has its nine instructions written; a custom one asks the language model for them, in the same shape,
and falls back to a generic set if the model is unavailable or answers oddly.

Clip checks reuse the project's own cross-platform tools (media.probe for the file's own facts,
face.detect for where the speaker sits in frame) rather than the platform-specific vision frameworks
a desktop app could assume were present. They are deliberately simple and documented in place; a
close-up with no face in it (hands, an object) is not failed for that, per the brief."""
from __future__ import annotations

import json
import re
import subprocess
import uuid

import numpy as np

from . import face, llm, media

STAGES = ("problem", "pursuit", "payoff")
FRAMINGS = ("wide", "medium", "close")
STAGE_LABEL = {"problem": "Problem", "pursuit": "Pursuit", "payoff": "Payoff"}
FRAMING_LABEL = {"wide": "Wide", "medium": "Medium", "close": "Close-up"}
STAGE_BLURB = {
    "problem": "the difficulty or frustration before the fix",
    "pursuit": "the effort of working toward a solution",
    "payoff": "the improvement or small win at the end",
}

MIN_BROLL_SECONDS = 10.0
MIN_FPS, MAX_FPS = 23.0, 61.0           # a little slack either side of the 24-60 fps range phones actually report
DARK_LIMIT = 40.0                        # mean luma (0-255) below this is "too dark"
BRIGHT_LIMIT = 215.0                     # mean luma above this is "blown out"
HEADROOM_MIN = 0.12                      # top of head must be at least this far from the top of frame (talking)
FACE_TOO_FAR = 0.04                      # a face box shorter than this (as a fraction of frame height) reads as "too far"
CENTER_BAND = (0.18, 0.82)               # face centre must land inside this band on x, for safe zones


def slugify(name):
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").strip().lower()).strip("-")
    return s or uuid.uuid4().hex[:8]


def _shot(action, camera, duration, lighting):
    return {"action": action, "camera": camera, "duration": duration, "lighting": lighting}


# Five ready-made locations. Written fresh for this product; not copied from any reference material.
DEFAULT_LOCATIONS = {
    "desk": {
        "name": "Desk",
        "setup": "Face a window, or put a lamp to one side of you so your face is lit evenly.",
        "shots": {
            "problem": {
                "wide": _shot("Sit at your desk, shoulders dropped, staring at the screen without typing.",
                              "Camera at desk height, the whole desk and your upper body in frame.", "10-15s", "Side light, even on your face"),
                "medium": _shot("Rub your eyes or rest your head in one hand for a moment.",
                                "Chest-up, camera level with your face.", "10-15s", "Side light, even on your face"),
                "close": _shot("Your hand hovering over the keyboard, not typing.",
                               "Close on hand and keyboard corner.", "10-12s", "Even light, no harsh shadow on the hand"),
            },
            "pursuit": {
                "wide": _shot("Sit forward, pick up a pen or open a notebook, and start working.",
                              "Camera at desk height, whole desk in frame.", "10-15s", "Side light, even on your face"),
                "medium": _shot("Type steadily, pause to think, then keep going.",
                                "Chest-up, camera level with your face.", "10-15s", "Side light, even on your face"),
                "close": _shot("Your hands typing, steady and unhurried.",
                               "Close on hands and keyboard.", "10-12s", "Even light on the hands"),
            },
            "payoff": {
                "wide": _shot("Lean back, stretch, and let out a breath.",
                              "Camera at desk height, whole desk in frame.", "10-15s", "Side light, even on your face"),
                "medium": _shot("Read something on the screen and smile slightly.",
                                "Chest-up, camera level with your face.", "10-15s", "Side light, even on your face"),
                "close": _shot("Your hand closing the laptop or ticking a box on a list.",
                               "Close on the hand and the desk surface.", "10-12s", "Even light on the hand"),
            },
        },
    },
    "kitchen": {
        "name": "Kitchen",
        "setup": "Keep a window in front of you or to the side; never with it behind you.",
        "shots": {
            "problem": {
                "wide": _shot("Stand at the counter, phone in hand, looking tired.",
                              "Full counter in frame, camera at chest height.", "10-15s", "Window light on the face"),
                "medium": _shot("Lean on the counter and rub the back of your neck.",
                                "Chest-up, camera level with your face.", "10-15s", "Window light on the face"),
                "close": _shot("Your hand turning a cold, untouched cup.",
                               "Close on the hand and cup.", "10-12s", "Even counter light"),
            },
            "pursuit": {
                "wide": _shot("Walk in, fill the kettle, and set it to boil.",
                              "Full counter in frame, camera at chest height.", "10-15s", "Window light on the face"),
                "medium": _shot("Chop something on a board, eyes on your hands.",
                                "Chest-up, camera level with your face.", "10-15s", "Window light on the face"),
                "close": _shot("Your hands making coffee or tea, slow and steady.",
                               "Close on the hands and the counter.", "10-12s", "Even counter light"),
            },
            "payoff": {
                "wide": _shot("Open the blinds and let the light in.",
                              "Full counter in frame, camera at chest height.", "10-15s", "Window light on the face"),
                "medium": _shot("Sip your drink by the window, not looking at the lens.",
                                "Chest-up, camera level with your face.", "10-15s", "Window light on the face"),
                "close": _shot("Your hands plating food, then picking up a fork.",
                               "Close on the hands and the plate.", "10-12s", "Even counter light"),
            },
        },
    },
    "gym": {
        "name": "Gym",
        "setup": "Ask before filming anyone else. Put the phone where the light falls on your face.",
        "shots": {
            "problem": {
                "wide": _shot("Walk in slowly, hood up, dragging your feet.",
                              "Full body in frame, camera at chest height.", "10-15s", "Gym's overhead light, face toward it"),
                "medium": _shot("Sit on a bench scrolling your phone instead of training.",
                                "Chest-up, camera level with your face.", "10-15s", "Gym's overhead light, face toward it"),
                "close": _shot("Your hands resting on your knees, chest heaving after a set.",
                               "Close on the hands.", "10-12s", "Even overhead light"),
            },
            "pursuit": {
                "wide": _shot("Do a controlled set, eyes forward, full movement visible.",
                              "Full body in frame, camera at chest height.", "10-15s", "Gym's overhead light, face toward it"),
                "medium": _shot("Steady reps on a machine, jaw set with effort.",
                                "Chest-up, camera level with your face.", "10-15s", "Gym's overhead light, face toward it"),
                "close": _shot("Your hands gripping the bar just before a lift.",
                               "Close on the hands and bar.", "10-12s", "Even overhead light"),
            },
            "payoff": {
                "wide": _shot("Rack the weight, stand tall, and breathe out.",
                              "Full body in frame, camera at chest height.", "10-15s", "Gym's overhead light, face toward it"),
                "medium": _shot("Check your training log on your phone and smile.",
                                "Chest-up, camera level with your face.", "10-15s", "Gym's overhead light, face toward it"),
                "close": _shot("Your hands taking off lifting straps, done for the day.",
                               "Close on the hands.", "10-12s", "Even overhead light"),
            },
        },
    },
    "bedroom": {
        "name": "Bedroom",
        "setup": "By day, face the window. At night, let your phone or a lamp light your face.",
        "shots": {
            "problem": {
                "wide": _shot("Lie in bed, face lit by your phone, scrolling.",
                              "Full bed in frame, camera at bed height.", "10-15s", "Phone or lamp light on the face"),
                "medium": _shot("Sit on the edge of the bed, elbows on knees, looking down.",
                                "Chest-up, camera level with your face.", "10-15s", "Phone or lamp light on the face"),
                "close": _shot("Your thumb scrolling in the dark, then stopping.",
                               "Close on the hand and phone screen.", "10-12s", "Phone's own light is enough"),
            },
            "pursuit": {
                "wide": _shot("Get up, stand, and stretch.",
                              "Full bed and room in frame, camera at bed height.", "10-15s", "Window or lamp light on the face"),
                "medium": _shot("Make the bed, pulling the cover straight.",
                                "Chest-up, camera level with your face.", "10-15s", "Window or lamp light on the face"),
                "close": _shot("Your hand switching off the alarm and pushing back the covers.",
                               "Close on the hand and nightstand.", "10-12s", "Even lamp light"),
            },
            "payoff": {
                "wide": _shot("Open the curtains and let the light in.",
                              "Full room in frame, camera at bed height.", "10-15s", "Window light on the face"),
                "medium": _shot("Sit on the made bed, calm, looking out the window.",
                                "Chest-up, camera level with your face.", "10-15s", "Window light on the face"),
                "close": _shot("Your hand smoothing the cover flat, finished.",
                               "Close on the hand and bedcover.", "10-12s", "Even window light"),
            },
        },
    },
    "office": {
        "name": "Office",
        "setup": "Sit with a window or a lamp in front of you, not behind you.",
        "shots": {
            "problem": {
                "wide": _shot("Sit back from a cluttered desk, arms crossed, staring at a screen full of tabs.",
                              "Camera at desk height, whole desk in frame.", "10-15s", "Front light on the face"),
                "medium": _shot("Pinch the bridge of your nose, looking at a long to-do list.",
                                "Chest-up, camera level with your face.", "10-15s", "Front light on the face"),
                "close": _shot("Your hand clicking through a cluttered inbox.",
                               "Close on the hand and screen edge.", "10-12s", "Even desk light"),
            },
            "pursuit": {
                "wide": _shot("Sit up, clear a space, and start on one task at a time.",
                              "Camera at desk height, whole desk in frame.", "10-15s", "Front light on the face"),
                "medium": _shot("Write on a whiteboard or notepad, focused.",
                                "Chest-up, camera level with your face.", "10-15s", "Front light on the face"),
                "close": _shot("Your hand ticking items off a list, one by one.",
                               "Close on the hand and list.", "10-12s", "Even desk light"),
            },
            "payoff": {
                "wide": _shot("Stand, stretch, and look at a tidy desk.",
                              "Camera at desk height, whole desk in frame.", "10-15s", "Front light on the face"),
                "medium": _shot("Close the laptop and sit back, satisfied.",
                                "Chest-up, camera level with your face.", "10-15s", "Front light on the face"),
                "close": _shot("Your hand placing a pen down on a finished page.",
                               "Close on the hand and page.", "10-12s", "Even desk light"),
            },
        },
    },
}

_GENERIC_SHOTS = {
    "problem": {
        "wide": _shot("Show the whole scene before anything changes: a moment of friction or frustration.",
                      "Full scene in frame, camera at chest height.", "10-15s", "Even, front-facing light on your face"),
        "medium": _shot("A closer, chest-up moment of the same frustration.",
                        "Chest-up, camera level with your face.", "10-15s", "Even, front-facing light on your face"),
        "close": _shot("A detail shot of hands or an object that sums up the problem.",
                       "Close on hands or the object.", "10-12s", "Even light, no harsh shadow"),
    },
    "pursuit": {
        "wide": _shot("Show the whole scene as you start working toward the fix.",
                      "Full scene in frame, camera at chest height.", "10-15s", "Even, front-facing light on your face"),
        "medium": _shot("A closer, chest-up moment of the effort.",
                        "Chest-up, camera level with your face.", "10-15s", "Even, front-facing light on your face"),
        "close": _shot("A detail shot of hands doing the work.",
                       "Close on the hands.", "10-12s", "Even light, no harsh shadow"),
    },
    "payoff": {
        "wide": _shot("Show the whole scene once the fix has landed: relief, or a small win.",
                      "Full scene in frame, camera at chest height.", "10-15s", "Even, front-facing light on your face"),
        "medium": _shot("A closer, chest-up moment of that relief.",
                        "Chest-up, camera level with your face.", "10-15s", "Even, front-facing light on your face"),
        "close": _shot("A detail shot of hands or an object that sums up the win.",
                       "Close on hands or the object.", "10-12s", "Even light, no harsh shadow"),
    },
}


def _valid_plan(plan):
    try:
        for stage in STAGES:
            for framing in FRAMINGS:
                s = plan[stage][framing]
                if not all(isinstance(s.get(k), str) and s[k].strip() for k in ("action", "camera", "duration", "lighting")):
                    return False
        return True
    except (KeyError, TypeError, AttributeError):
        return False


def generate_custom_plan(name):
    """Nine shot instructions for a location the creator typed themselves. Asks the language model for
    structured JSON; validated, and replaced with a generic (not location-specific) set on any failure,
    so adding a custom location never blocks on the model being unavailable or answering oddly."""
    if llm.available():
        system = ("You write short, physical filming instructions for a solo creator's B-roll bank. "
                  "For the place named by the user, write nine shots: the stages problem, pursuit and payoff, "
                  "each filmed wide, medium and close. Each shot needs: action (one or two plain sentences of what "
                  "to do, no feelings or acting notes), camera (placement and framing), duration (like '10-15s'), "
                  "and lighting (one short, practical line). Reply with JSON only, no prose: "
                  '{"problem": {"wide": {...}, "medium": {...}, "close": {...}}, "pursuit": {...}, "payoff": {...}}, '
                  "each shot an object with the four keys above.")
        try:
            text = llm.complete(system, f"Place: {name}", max_tokens=1200)
            m = re.search(r"\{.*\}", text, re.S)
            plan = json.loads(m.group(0) if m else text)
            if _valid_plan(plan):
                return plan
        except Exception:
            pass
    return json.loads(json.dumps(_GENERIC_SHOTS))  # a plain deep copy


def plan_for(name, custom=False):
    """The nine-shot plan for a new location: a built-in's own plan when the name matches one, otherwise
    (or when the creator asked for a custom one) a language-model-written or generic plan."""
    slug = slugify(name)
    if not custom and slug in DEFAULT_LOCATIONS:
        return DEFAULT_LOCATIONS[slug]["shots"]
    return generate_custom_plan(name)


def all_shot_pairs():
    return [(s, f) for s in STAGES for f in FRAMINGS]


# ---------------- clip checks ----------------
# Movement is judged the way the frame-level checks in the reference material describe it (and the way a human
# editor actually sees "nothing is happening"): not by how much a frame's *average* brightness drifts — a sensor's
# own grain on a perfectly still scene moves that number around as much as a hand typing does, calibration below —
# but by what *fraction of the picture* changes by a real amount, frame to frame.
MIN_FRAMES_FOR_VERDICT = 8        # fewer decoded frames than this and the picture can't be judged reliably
MOVEMENT_PIXEL_LEVELS = 20        # a pixel must change by this many brightness levels (0-255) to count as "changed"
MOVEMENT_AREA_FRACTION = 0.003    # a frame pair counts as "moving" once at least this share of the frame changed
MOVEMENT_PAIR_RATIO = 0.2         # the clip passes once at least this share of sampled frame pairs count as moving


def _sample_frames(path, info, seconds, fps=6.0, width=240):
    """Up to `seconds` of small greyscale frames from the start of the clip, decoded as one ffmpeg stream at a
    fixed rate — real, evenly-spaced, sequential frames, not a handful of independent `-ss` seeks (which can each
    land on a different nearby keyframe and so aren't safely comparable frame to frame for movement). Returns a
    list of 2D uint8 arrays; empty if the file couldn't be read as video at all."""
    w, h = info.get("width") or 0, info.get("height") or 0
    dur = min(info.get("duration") or 0, seconds)
    if not w or not h or dur <= 0:
        return []
    ow = width
    oh = max(2, int(round(h * ow / w / 2)) * 2)
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-t", f"{dur:.3f}",
          "-vf", f"fps={fps},scale={ow}:{oh}:flags=area,format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    try:
        buf = subprocess.run(cmd, capture_output=True, timeout=30).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    n = ow * oh
    if n <= 0:
        return []
    return [np.frombuffer(buf[i:i + n], np.uint8).reshape(oh, ow) for i in range(0, len(buf) - n + 1, n)]


def _movement_fraction(frames):
    """Share of sampled frame pairs where at least MOVEMENT_AREA_FRACTION of the picture moved. None when there
    aren't enough frames to say anything (the caller should treat that as "could not assess", not "static")."""
    if len(frames) < MIN_FRAMES_FOR_VERDICT:
        return None
    moved = 0
    for i in range(1, len(frames)):
        changed = (np.abs(frames[i].astype(np.int16) - frames[i - 1].astype(np.int16)) > MOVEMENT_PIXEL_LEVELS).mean()
        if changed > MOVEMENT_AREA_FRACTION:
            moved += 1
    return moved / (len(frames) - 1)


def _closeness(face_box):
    """A rough wide/medium/close label from a face box's height fraction. Informational only."""
    if not face_box:
        return None
    h = face_box["h"]
    if h >= 0.12:
        return "close"
    if h < 0.065:
        return "wide"
    return "medium"


def check_clip(path, kind):
    """kind: 'broll' or 'talking'. Returns {'result': 'accepted'|'needs_retake'|'could_not_assess',
    'reason': str or None, 'closeness': 'wide'|'medium'|'close'|None, 'facts': {...}}.

    What "could not assess" vs. "judged on what's there" means for a partial/truncated upload (this
    matters for an interrupted recording or upload, not just a deliberately short take): media.probe()
    needs the container's own metadata (duration, dimensions, frame rate) to even start, which for an
    MP4/MOV lives in the moov box -- if that never arrived (cut off early, or a build that writes moov
    last and never finished), probe() raises and this is reported as could_not_assess below, since
    there is then no reliable duration to sample frames from at all. If the metadata did arrive, frames
    are only ever sampled from the clip's own start (_sample_frames reads sequentially from t=0, up to
    8s for broll / 4s for talking) -- so a clip that has that much real footage physically present is
    judged on it, however much more was cut off after. The threshold is "is there usable container
    metadata and enough of a decodable prefix", not "what percentage of the file survived"."""
    try:
        info = media.probe(path)
    except Exception:
        return {"result": "could_not_assess", "reason": "Could not read this file. Try a different export of the clip.",
               "closeness": None, "facts": {}}

    w, h, dur, fps = info["width"], info["height"], info["duration"], info["fps"]
    facts = {"width": w, "height": h, "duration": round(dur, 1), "fps": round(fps, 1)}

    if w >= h:
        return {"result": "needs_retake", "reason": "Turn the phone upright and film vertically.", "closeness": None, "facts": facts}

    if kind == "broll" and dur < MIN_BROLL_SECONDS:
        return {"result": "needs_retake",
               "reason": "Too short. Hold the action for at least 10 seconds and do it again.",
               "closeness": None, "facts": facts}

    if fps and not (MIN_FPS <= fps <= MAX_FPS):
        return {"result": "needs_retake", "reason": "Set your camera to a normal frame rate (24 to 60 fps) and refilm.",
               "closeness": None, "facts": facts}

    frames = _sample_frames(path, info, seconds=8.0 if kind == "broll" else 4.0)
    if len(frames) < MIN_FRAMES_FOR_VERDICT:
        return {"result": "could_not_assess",
               "reason": "Could not analyze the picture in this clip clearly enough. Try again, or upload a different export of the file.",
               "closeness": None, "facts": facts}

    mean_luma = float(np.mean([f.mean() for f in frames]))
    facts["brightness"] = round(mean_luma, 1)
    if mean_luma < DARK_LIMIT:
        return {"result": "needs_retake", "reason": "Too dark. Face a window or add a light and try again.",
               "closeness": None, "facts": facts}
    if mean_luma > BRIGHT_LIMIT:
        return {"result": "needs_retake", "reason": "Blown out. Move out of direct light and try again.",
               "closeness": None, "facts": facts}

    # face.detect()'s contract is explicit (see face.py): it either returns a box, returns None after
    # running cleanly and finding no usable face, or raises FaceDetectionUnavailable when the detector
    # itself could not be run or kept failing -- those are never the same thing, and must not collapse
    # into one here either. A broken model file or a missing OpenCV install is not the user's fault,
    # and is not evidence that there's no face in the clip.
    face_box, face_unavailable = None, False
    try:
        face_box = face.detect(path, dur, samples=6)
    except face.FaceDetectionUnavailable as e:
        face_unavailable = True
        facts["face_detector_error"] = str(e)
    closeness = _closeness(face_box)

    if kind == "broll":
        moved = _movement_fraction(frames)
        facts["moving_frame_share"] = round(moved, 3) if moved is not None else None
        if moved is not None and moved < MOVEMENT_PAIR_RATIO:
            return {"result": "needs_retake",
                   "reason": "Nothing moves. Start the action as soon as you hit record and keep it going.",
                   "closeness": closeness, "facts": facts}
        # A close-up with no face (hands, an object) is not failed for that: the brief is explicit about
        # this, and broll never required a face in the first place -- so this holds whether the detector
        # found none or could not even run; either way it doesn't change a broll clip's outcome.
        return {"result": "accepted", "reason": None, "closeness": closeness, "facts": facts}

    # talking (Framing Check): a face is required, and must be well placed. Here the three outcomes do
    # need to be kept apart: a detector that couldn't run is "could not assess reliably", not a framing
    # problem, and must not be silently passed through as if a clean run simply found no face.
    if face_unavailable:
        return {"result": "could_not_assess",
               "reason": "Could not analyze faces in this clip reliably. Try again, or upload a different export of the file.",
               "closeness": None, "facts": facts}
    if face_box is None:
        return {"result": "needs_retake", "reason": "Make sure your face is visible through the whole clip, and try again.",
               "closeness": None, "facts": facts}
    facts["face"] = face_box
    top = face_box["cy"] - face_box["h"] / 2
    if top < HEADROOM_MIN:
        return {"result": "needs_retake",
               "reason": "Too tight. There's no room above your head for text. Step back and film again.",
               "closeness": closeness, "facts": facts}
    if face_box["h"] < FACE_TOO_FAR:
        return {"result": "needs_retake", "reason": "Too far from the camera. Move closer and try again.",
               "closeness": closeness, "facts": facts}
    if not (CENTER_BAND[0] <= face_box["cx"] <= CENTER_BAND[1]):
        return {"result": "needs_retake", "reason": "Your face is too far to one side. Move toward the centre and try again.",
               "closeness": closeness, "facts": facts}
    return {"result": "accepted", "reason": None, "closeness": closeness, "facts": facts}
