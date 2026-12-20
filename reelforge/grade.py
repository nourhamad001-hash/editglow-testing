"""A very light colour grade that makes the speaker look good and natural.

What it does: measures the skin on the face (YuNet finds it) and, if a screen or an LED strip has tinted it
(blue, magenta, green), turns that colour back towards a healthy, warm skin tone. It also adds a touch of warmth.
What it never does: push contrast or saturation, crush shadows, smooth skin, add a vignette.

The correction is a colour table (a .cube 3D LUT) applied by FFmpeg to the recording before anything is drawn on
it, so screens, captions and pictures keep their own colours. It acts on colours close to the measured skin only,
by 80% of how far the skin sits outside the natural band and never more than 18 degrees."""
from .media import ffmpeg_cmd
import math, os, subprocess
import numpy as np

NATURAL_HUE = 55.0          # degrees in CIELAB (a*, b*): typical skin across tones sits around 45 to 65
GOOD_BAND = (44.0, 66.0)


def _frames(path, n=10, width=640):
    import json
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True)
    dur = float(json.loads(p.stdout or "{}").get("format", {}).get("duration", 0) or 0)
    out = []
    for i in range(n):
        t = dur * (i + 0.5) / n
        r = subprocess.run(ffmpeg_cmd(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1", "-vf",
                            f"scale={width}:-2", "-f", "image2pipe", "-vcodec", "png", "-"]), capture_output=True)
        if r.stdout:
            import cv2
            img = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                out.append(img)
    return out


def measure_skin(path, face_model):
    """Mean skin colour of the face in CIELAB: {L, a, b, hue, chroma, n} or None when no face or too little skin."""
    import cv2
    if not face_model or not os.path.exists(face_model):
        return None
    det = None
    px = []
    for img in _frames(path):
        h, w = img.shape[:2]
        if det is None:
            det = cv2.FaceDetectorYN.create(face_model, "", (w, h), 0.7)
        det.setInputSize((w, h))
        _, faces = det.detect(img)
        if faces is None or not len(faces):
            continue
        f = max(faces, key=lambda r: r[2] * r[3])
        x, y, fw, fh = [int(v) for v in f[:4]]
        # cheeks and forehead: an inner ellipse of the face box, away from hair, eyes and mouth edges
        mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(mask, (x + fw // 2, y + int(fh * 0.52)), (int(fw * 0.32), int(fh * 0.36)), 0, 0, 360, 255, -1)
        ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        skin = (ycc[..., 1] > 128) & (ycc[..., 1] < 182) & (ycc[..., 2] > 72) & (ycc[..., 2] < 138) & \
               (ycc[..., 0] > 45) & (ycc[..., 0] < 245)
        sel = (mask > 0) & skin
        if sel.sum() < 200:
            sel = mask > 0                              # a strong tint can push skin outside the usual range
        lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
        px.append(lab[sel])
    if not px:
        return None
    allp = np.concatenate(px)
    if len(allp) < 300:
        return None
    L, a, b = [float(np.median(allp[:, k])) for k in range(3)]
    return {"L": L, "a": a, "b": b, "hue": math.degrees(math.atan2(b, a)) % 360, "chroma": math.hypot(a, b), "n": int(len(allp))}


def plan(skin, strength=0.8, max_turn=18.0, warmth=1.2):
    """How much to turn skin hue, and the warmth to add. {turn, warmth, why}
    Inside the natural band nothing turns; outside it the turn grows smoothly with the distance past the band
    edge, so two nearly identical recordings never get very different corrections."""
    if skin is None:
        return None
    h = skin["hue"]
    if h > 180:
        h -= 360
    turn = 0.0
    why = "skin looks natural"
    if h < GOOD_BAND[0]:
        turn = min(max_turn, (GOOD_BAND[0] - h) * strength)
        why = "a magenta or blue tint on the skin was turned back towards a natural skin tone"
    elif h > GOOD_BAND[1]:
        turn = -min(max_turn, (h - GOOD_BAND[1]) * strength)
        why = "a green or yellow tint on the skin was turned back towards a natural skin tone"
    if abs(turn) < 1.0:
        turn, why = 0.0, "skin looks natural"
    return {"turn": round(turn, 2), "warmth": warmth, "hue": round(h, 1), "chroma": round(skin["chroma"], 1), "why": why}


def build_cube(p, skin, out_path, size=33):
    """Write the .cube colour table: colours near the measured skin hue turn by p['turn'] degrees (fading out
    with distance in hue and chroma), and get p['warmth'] a little more yellow-red. Everything else is untouched."""
    import cv2
    g = np.linspace(0, 1, size, dtype=np.float32)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")              # .cube order: red fastest, then green, then blue
    rgb = np.stack([r, gg, b], -1).reshape(-1, 1, 3)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab).reshape(-1, 3)
    L, A, B = lab[:, 0], lab[:, 1], lab[:, 2]
    C = np.hypot(A, B)
    H = np.degrees(np.arctan2(B, A))
    h0 = p["hue"]
    dh = (H - h0 + 180) % 360 - 180
    w = np.exp(-0.5 * (dh / 22.0) ** 2)                         # close to the skin hue
    w *= np.clip((C - 4.0) / 8.0, 0, 1) * np.clip((70.0 - C) / 20.0, 0, 1)   # not greys, not loud colours
    w *= np.clip((L - 12.0) / 12.0, 0, 1) * np.clip((97.0 - L) / 8.0, 0, 1)   # not black, not white
    Hn = np.radians(H + w * p["turn"])
    A2, B2 = C * np.cos(Hn), C * np.sin(Hn)
    B2 = B2 + w * p["warmth"]
    A2 = A2 + w * p["warmth"] * 0.35
    lab2 = np.stack([L, A2, B2], -1).astype(np.float32).reshape(-1, 1, 3)
    out = np.clip(cv2.cvtColor(lab2, cv2.COLOR_Lab2RGB).reshape(-1, 3), 0, 1)
    with open(out_path, "w") as f:
        f.write("TITLE \"EditGlow natural skin\"\nLUT_3D_SIZE %d\n" % size)
        for row in out:
            f.write("%.6f %.6f %.6f\n" % (row[0], row[1], row[2]))
    return out_path


def prepare(path, workdir, face_model, mode="natural"):
    """-> (cube path or None, note). Cached in workdir."""
    if mode != "natural":
        return None, ""
    out = os.path.join(workdir, "grade.cube")
    skin = measure_skin(path, face_model)
    p = plan(skin)
    if p is None:
        return None, "no face found to measure skin, so the colours were left as recorded"
    build_cube(p, skin, out)
    return out, ("colour: " + p["why"] + (f" (skin hue {p['hue']}°, turned {p['turn']:+.0f}°)" if p["turn"] else "")
                 + "; a touch of warmth, nothing else")
