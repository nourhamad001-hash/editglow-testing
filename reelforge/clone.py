"""Style cloning: measure a reference reel and write a style spec the editor can apply to other footage.
What is measured: cut rhythm, caption system (position, size, case, words on screen, colours, box,
highlight), persistent banner, progress bar, pause pacing, music bed, loudness. Each value carries a
confidence note; anything that cannot be measured is listed as not determined instead of guessed."""
from .media import ffmpeg_cmd
import collections, json, os, re, subprocess, numpy as np
from . import cuts as cutlib, fetch as fetchlib, media, style as stylelib

def _hex(c):
    return "#%02X%02X%02X" % tuple(int(v) for v in c)

def _dist(a, b):
    return float(np.linalg.norm(np.array(a, float) - np.array(b, float)))

def _frames(path, duration, w=540, h=960, max_frames=90):
    fps = min(3.0, max_frames / max(duration, 1))
    p = subprocess.run(ffmpeg_cmd(["ffmpeg", "-v", "error", "-i", str(path), "-vf",
                        f"fps={fps:.4f},scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]), capture_output=True)
    a = np.frombuffer(p.stdout, np.uint8)
    return a[:len(a) // (w * h * 3) * (w * h * 3)].reshape(-1, h, w, 3), fps

def _ocr_lines(rgb):
    """Text lines from three views of the frame: as is, light-text mask, dark-text mask."""
    import pytesseract
    views = [rgb, np.where(rgb.min(axis=2) > 195, 0, 255).astype(np.uint8),
             np.where(rgb.max(axis=2) < 70, 0, 255).astype(np.uint8)]
    lines = []
    for v in views:
        d = pytesseract.image_to_data(v, config="--psm 11", output_type=pytesseract.Output.DICT)
        grp = collections.defaultdict(list)
        for i, t in enumerate(d["text"]):
            t = t.strip()
            if len(re.sub(r"[^A-Za-z0-9]", "", t)) >= 2 and float(d["conf"][i]) >= 70 and d["height"][i] >= 12:
                grp[(d["block_num"][i], d["par_num"][i], d["line_num"][i])].append(i)
        for idx in grp.values():
            x0 = min(d["left"][i] for i in idx); y0 = min(d["top"][i] for i in idx)
            x1 = max(d["left"][i] + d["width"][i] for i in idx); y1 = max(d["top"][i] + d["height"][i] for i in idx)
            ln = {"text": " ".join(d["text"][i].strip() for i in idx), "box": (x0, y0, x1, y1),
                  "words": [(d["left"][i], d["top"][i], d["left"][i] + d["width"][i], d["top"][i] + d["height"][i])
                            for i in idx]}
            dup = next((k for k, o in enumerate(lines) if abs(ln["box"][1] - o["box"][1]) < 14 and
                        min(ln["box"][2], o["box"][2]) - max(ln["box"][0], o["box"][0]) > 0), None)
            if dup is None:
                lines.append(ln)
            elif len(ln["text"]) > len(lines[dup]["text"]):     # same line seen in two views: keep the fuller read
                lines[dup] = ln
    return lines

def _word_colours(rgb, box):
    """(fill, has_dark_stroke, surround) for one word box, by clustering its pixels."""
    import cv2
    x0, y0, x1, y1 = box
    H, W = rgb.shape[:2]
    px = rgb[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    if len(px) < 30:
        return None
    ring = np.concatenate([rgb[max(0, y0 - 7):max(1, y0 - 3), x0:x1].reshape(-1, 3),
                           rgb[min(H - 1, y1 + 3):min(H, y1 + 7), x0:x1].reshape(-1, 3)])
    surround = np.median(ring, axis=0) if len(ring) else np.array([0, 0, 0])
    _, lab, cen = cv2.kmeans(px, 3, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0), 2,
                             cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lab.ravel(), minlength=3) / len(px)
    cand = [i for i in range(3) if _dist(cen[i], surround) > 60 and share[i] > 0.10]
    if not cand:
        return None
    lum = lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
    dark = [i for i in cand if lum(cen[i]) < 55]
    fills = [i for i in cand if i not in dark] or cand
    fill = max(fills, key=lambda i: share[i])
    return cen[fill], bool(dark and fill not in dark), surround, float(np.std(ring, axis=0).mean()) if len(ring) else 99

def _mode_colour(cols, tol=40):
    """Most common colour among near-duplicates; returns [(colour, share)] sorted."""
    groups = []
    for c in cols:
        for g in groups:
            if _dist(g[0], c) < tol:
                g[1].append(c); break
        else:
            groups.append([c, [c]])
    groups.sort(key=lambda g: -len(g[1]))
    return [(np.median(np.array(g[1]), axis=0), len(g[1]) / max(1, len(cols))) for g in groups]

def _grab(path, t):
    import cv2
    p = subprocess.run(ffmpeg_cmd(["ffmpeg", "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", str(path), "-frames:v", "1",
                        "-vf", "scale=540:-2", "-f", "image2pipe", "-vcodec", "png", "-"]), capture_output=True)
    return cv2.imdecode(np.frombuffer(p.stdout, np.uint8), cv2.IMREAD_GRAYSCALE) if p.stdout else None

def _cut_scale(path, t, fps):
    """Scale change across a cut from matched features (a punch-in shows up as about 1.05 to 1.25)."""
    import cv2
    a, b = _grab(path, t - 2 / fps), _grab(path, t + 1 / fps)
    if a is None or b is None:
        return None
    orb = cv2.ORB_create(800)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 15:
        return None
    M, inl = cv2.estimateAffinePartial2D(np.float32([ka[x.queryIdx].pt for x in m]),
                                         np.float32([kb[x.trainIdx].pt for x in m]), ransacReprojThreshold=3)
    if M is None or inl is None or inl.sum() < 12:
        return None
    sc = float(np.hypot(M[0, 0], M[0, 1]))
    sc = sc if sc >= 1 else 1 / sc
    return sc if 1.03 <= sc <= 1.35 else None

def analyse(path, workdir):
    os.makedirs(workdir, exist_ok=True)
    src = media.probe(path)
    dur, conf, unknown = src["duration"], {}, []
    out = {"name": "cloned"}

    # --- on-screen text ---
    frames, fps = _frames(path, dur)
    H, W = frames.shape[1:3]
    per = [_ocr_lines(f) for f in frames]
    n = len(frames)
    seen = collections.Counter()
    for lines in per:
        for t in {re.sub(r"[^A-Z0-9 ]", "", l["text"].upper()).strip() for l in lines}:
            seen[t] += 1
    persistent = {t for t, c in seen.items() if c >= 0.5 * n and len(t) >= 3}
    ban_lines, cap_frames = [], []
    for fi, lines in enumerate(per):
        caps = []
        for l in lines:
            key = re.sub(r"[^A-Z0-9 ]", "", l["text"].upper()).strip()
            (ban_lines if key in persistent else caps).append((fi, l))
        cap_frames.append(caps)

    def colour_stats(items):
        fills, strokes, surr, flat = [], 0, [], []
        for fi, l in items:
            for wb in l["words"]:
                r = _word_colours(frames[fi], wb)
                if r:
                    fills.append(r[0]); strokes += r[1]; surr.append(r[2]); flat.append(r[3])
        return fills, strokes, surr, flat

    if ban_lines:
        ys = [(l["box"][1] + l["box"][3]) / 2 / H for _, l in ban_lines]
        hs = [(l["box"][3] - l["box"][1]) / H for _, l in ban_lines]
        fills, _, surr, flat = colour_stats(ban_lines[:60])
        order = sorted(persistent, key=lambda t: np.mean([(l["box"][1]) for _, l in ban_lines
                       if re.sub(r"[^A-Z0-9 ]", "", l["text"].upper()).strip() == t] or [0]))
        ban = {"enabled": True, "text": "", "reference_text": " / ".join(order), "y": round(float(np.mean(ys)), 3),
               "size": round(float(np.median(hs)) / 0.72, 4), "uppercase": True}
        if fills:
            ban["fill"] = _hex(_mode_colour(fills)[0][0])
        if surr and np.median(flat) < 14:
            ban["box"] = _hex(_mode_colour(surr)[0][0])
        out["banner"] = ban
        conf["banner"] = f"persistent text on {max(seen[t] for t in persistent)}/{n} sampled frames; " \
                         "banner look copied; its wording is NOT copied, supply your own title"
    else:
        out["banner"] = {"enabled": False}
        conf["banner"] = "no text stayed on screen for half the video"

    caps = [(fi, l) for cf in cap_frames for fi, l in cf]
    if len(caps) >= max(4, 0.15 * n):
        ys = np.array([(l["box"][1] + l["box"][3]) / 2 / H for _, l in caps])
        band = np.median(ys)
        caps = [c for c, y in zip(caps, ys) if abs(y - band) < 0.05]       # main caption band only
        by_frame = collections.defaultdict(list)
        for fi, l in caps:
            by_frame[fi].append(l)
        words_on_screen = [sum(len(l["text"].split()) for l in ls) for ls in by_frame.values()]
        ycen = [np.mean([(l["box"][1] + l["box"][3]) / 2 for l in ls]) / H for ls in by_frame.values()]
        letters = "".join(re.sub(r"[^A-Za-z]", "", l["text"]) for _, l in caps)
        upper = sum(ch.isupper() for ch in letters) / max(1, len(letters)) > 0.85
        lh = float(np.median([(l["box"][3] - l["box"][1]) / H for _, l in caps]))
        fills, strokes, surr, flat = colour_stats(caps)
        cm = _mode_colour(fills) if fills else []
        cap = {"enabled": True, "y": round(float(np.median(ycen)), 3), "uppercase": bool(upper),
               "size": round(lh / (0.72 if upper else 0.95), 4),
               "max_words": int(max(1, round(float(np.percentile(words_on_screen, 85))))),
               "font": "Poppins-Black" if upper else "Poppins-ExtraBold"}
        cap["max_chars"] = int(np.percentile([len(" ".join(l["text"] for l in ls)) for ls in by_frame.values()], 90) + 2)
        if cm:
            cap["fill"] = _hex(cm[0][0])
            second = next((c for c, s in cm[1:] if s >= 0.08 and _dist(c, cm[0][0]) > 90), None)
            if second is not None:
                cap["highlight"], cap["mode"] = _hex(second), "karaoke"
            else:
                cap["highlight"] = cap["fill"]
                cap["mode"] = "word" if np.median(words_on_screen) <= 1.3 else "phrase"
            has_stroke = strokes / max(1, len(fills)) > 0.4
            cap["stroke_width"] = 0.12 if has_stroke else 0.0
            sm = _mode_colour(surr)
            if np.median(flat) < 10 and sm[0][1] > 0.7 and not has_stroke:
                cap["box"] = _hex(sm[0][0])
        out["captions"] = cap
        conf["captions"] = (f"read on {len(by_frame)}/{n} sampled frames; position and case are reliable, size is "
                            "within about 15%, typeface is NOT identified (closest bundled weight used)")
        unknown.append("caption typeface")
    else:
        out["captions"] = {"enabled": False}
        conf["captions"] = "no changing text found (captions may be absent, tiny, or in a script the reader cannot read)"

    # --- full-screen cards: frames that are mostly one flat colour with writing on them ---
    full = []
    for fi, f in enumerate(frames):
        q = (f[::4, ::4] // 24).reshape(-1, 3)
        keys, counts = np.unique(q[:, 0].astype(np.int32) * 10000 + q[:, 1] * 100 + q[:, 2], return_counts=True)
        k = int(np.argmax(counts))
        if counts[k] / len(q) > 0.55 and per[fi]:
            sel = (q[:, 0].astype(np.int32) * 10000 + q[:, 1] * 100 + q[:, 2]) == keys[k]
            bg = tuple(int(v) for v in f[::4, ::4].reshape(-1, 3)[sel].mean(0))
            fills, _, _, _ = colour_stats([(fi, l) for l in per[fi]])
            full.append((bg, _mode_colour(fills)[0][0] if fills else None))
    if len(full) >= max(2, 0.03 * n):
        bgs = _mode_colour([b for b, _ in full])
        inks = [i for _, i in full if i is not None]
        out["full_cards"] = {"enabled": True, "bg": _hex(bgs[0][0]), "ink": _hex(_mode_colour(inks)[0][0]) if inks else "#FFFFFF",
                             "share": round(len(full) / n, 2)}
        conf["full_cards"] = f"full-screen text cards on {len(full)}/{n} sampled frames; their colour is copied"

    # --- palette: the colours of the graphics (caption highlight, banner box, full-screen cards), not of the scene ---
    pal = []
    for c in (out.get("full_cards", {}).get("bg"), out.get("captions", {}).get("highlight"), out.get("banner", {}).get("box")):
        if c and c not in pal:
            r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
            if max(r, g, b) - min(r, g, b) > 40:              # a real colour, not white, black or grey
                pal.append(c)
    if pal:
        out["palette"] = pal[:3]
        out["cards"] = {"accent": pal[0]}
        out["cta"] = {"fill": pal[0]}
        out["intro"] = {"accent": pal[0]}
        conf["palette"] = "colours of the reel's graphics copied: " + ", ".join(pal[:3])

    # --- progress bar: a flat colour run from the left edge on the last rows that grows with time ---
    runs = []
    for f in frames[[n // 5, n // 2, (4 * n) // 5]]:
        row = f[-3].astype(int)
        same = np.abs(row - row[0]).sum(axis=1) < 40
        runs.append((int(np.argmin(same)) if not same.all() else W, tuple(row[0])))
    if runs[0][0] < runs[1][0] < runs[2][0] and runs[2][0] > 0.5 * W and _dist(runs[0][1], runs[2][1]) < 40:
        out["progress_bar"] = {"enabled": True, "color": _hex(runs[1][1])}
        conf["progress_bar"] = "bar along the bottom edge grows with time"
    else:
        out["progress_bar"] = {"enabled": False}

    # text changes are not cuts: black out the banner and caption bands before scoring
    mask = ""
    for blk in (out.get("banner", {}), out.get("captions", {})):
        if blk.get("enabled"):
            y0 = max(0.0, blk["y"] - 0.07)
            mask += f"drawbox=x=0:y=ih*{y0:.3f}:w=iw:h=ih*0.14:color=black:t=fill,"
    if out.get("progress_bar", {}).get("enabled"):
        mask += "drawbox=x=0:y=ih*0.98:w=iw:h=ih*0.02:color=black:t=fill,"
    # --- cut rhythm: per-frame scene scores, cuts are spikes far above the clip's own baseline ---
    sc = media.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vf",
                    "scale=270:480," + mask + "select='gte(scene,0)',metadata=print:file=-", "-an", "-f", "null", "-"],
                   check=False).stdout
    ts = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", sc)]
    ss = np.array([float(m) for m in re.findall(r"scene_score=([0-9.]+)", sc)])
    ts = ts[:len(ss)]
    base = float(np.median(ss)) if len(ss) else 0.0
    thr = max(0.035, 6 * base)
    cut_t = [t for i, t in enumerate(ts) if ss[i] > thr and ss[i] == ss[max(0, i - 3):i + 4].max() and t > 0.2]
    shots = np.diff([0.0] + cut_t + [dur])
    rhythm = {"hard_cuts": len(cut_t), "cuts_per_10s": round(len(cut_t) / dur * 10, 2),
              "median_shot_s": round(float(np.median(shots)), 2), "cut_times": [round(t, 2) for t in cut_t]}
    zooms = [z for z in (_cut_scale(path, t, src["fps"]) for t in cut_t[:12]) if z]

    # --- zoom: a cut where the picture stays the same scene but changes scale is a punch-in ---
    if zooms:
        out["zoom"] = {"mode": "punch", "amount": round(float(np.median(zooms)), 2)}
        conf["zoom"] = f"punch-in measured on {len(zooms)} of {len(cut_t)} cuts"
    elif cut_t:
        out["zoom"] = {"mode": "punch", "amount": 1.08}
        conf["zoom"] = f"{len(cut_t)} cuts found but their scale change could not be measured; 1.08 is a default"
        unknown.append("punch-in zoom amount")
    else:
        out["zoom"] = {"mode": "none"}
        conf["zoom"] = "no cuts found"

    # --- pacing and sound ---
    sound = {}
    if src["has_audio"]:
        x = media.load_audio(path, 16000)
        regs, info = cutlib.speech_regions(x, 16000)
        ld = media.loudness(path)
        sound = {"loudness_lufs": ld["lufs"], "dynamic_range_db": info["dynamic_range_db"]}
        if info["dynamic_range_db"] >= 18 and len(regs) > 3:
            gaps = np.array([b[0] - a[1] for a, b in zip(regs, regs[1:])])
            gaps = gaps[gaps > 0.03]
            if len(gaps):
                out["pacing"] = {"trim_pauses": True, "max_pause": round(float(min(0.6, max(0.2, np.percentile(gaps, 90)))), 2),
                                 "keep_pause": round(float(min(0.3, max(0.06, np.median(gaps)))), 2),
                                 "gap_max": round(float(min(0.5, max(min(0.3, max(0.06, np.median(gaps))) * 1.4,
                                                                     np.percentile(gaps, 75)))), 2)}
                sound["median_pause_s"] = round(float(np.median(gaps)), 2)
                conf["pacing"] = f"measured from {len(gaps)} pauses between phrases"
            sound["music_bed"] = False
        else:
            sound["music_bed"] = True
            conf["pacing"] = "music or noise under the voice: pauses could not be measured, defaults kept"
            unknown.append("pause lengths (music bed present)")
    unknown += ["sound effects and their timing", "B-roll / cutaway content", "colour grade"]

    sheet = os.path.join(workdir, "reference_sheet.jpg")
    media.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-vf",
               f"fps=12/{max(dur, 1):.3f},scale=180:320:force_original_aspect_ratio=increase,crop=180:320,tile=6x2",
               "-frames:v", "1", "-update", "1", sheet], check=False)
    return {"style": out, "summary": {"reference": {"duration": round(dur, 2), "size": f'{src["width"]}x{src["height"]}'},
            "rhythm": rhythm, "sound": sound, "confidence": conf, "not_determined": unknown}, "evidence": sheet}

def clone(reference, out_path, workdir=None):
    workdir = workdir or os.path.splitext(out_path)[0] + "_clone"
    path = fetchlib.fetch(reference, workdir) if fetchlib.is_url(reference) else reference
    res = analyse(path, workdir)
    with open(out_path, "w") as f:
        json.dump(res["style"], f, indent=2)
    with open(os.path.join(workdir, "clone_report.json"), "w") as f:
        json.dump(res["summary"], f, indent=2)
    return res
