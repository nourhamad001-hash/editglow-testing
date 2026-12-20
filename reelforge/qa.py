"""Checks on the RENDERED file, not on the plan: format, loudness, leftover pauses, clicks at joins,
black frames, and a fresh transcription compared with the words the edit meant to keep."""
import difflib, numpy as np
from . import cuts, media, transcribe, cloud_asr

def run(out_path, style, planned_words, seams, layout_notes, sheet_path=None, verify_words=True):
    c, checks = style["canvas"], []
    def add(name, ok, detail, level="fail"):
        checks.append({"check": name, "status": "pass" if ok else level, "detail": detail})
    p = media.probe(out_path)
    add("format", (p["width"], p["height"]) == (c["width"], c["height"]) and abs(p["fps"] - c["fps"]) < 0.01,
        f'{p["width"]}x{p["height"]} at {p["fps"]:.2f} fps, {p["duration"]:.2f} s')
    ld = media.loudness(out_path)
    tgt = style["audio"]["target_lufs"]
    add("loudness", ld["lufs"] is not None and abs(ld["lufs"] - tgt) <= 1.5 and (ld["true_peak"] or 0) <= -0.3,
        f'{ld["lufs"]} LUFS (target {tgt} +/- 1.5), true peak {ld["true_peak"]} dBFS', "warn")
    x = media.load_audio(out_path, 16000)
    regs, _ = cuts.speech_regions(x, 16000)
    limit = style["pacing"]["max_pause"] + 0.30
    gaps = [(round(a[1], 2), round(b[0] - a[1], 2)) for a, b in zip(regs, regs[1:]) if b[0] - a[1] > limit]
    if style["pacing"]["trim_pauses"]:
        add("leftover pauses", not gaps, f"{len(gaps)} pause(s) longer than {limit:.2f} s: {gaps[:5]}" if gaps
            else f"no pause longer than {limit:.2f} s", "warn")
    hi = media.load_audio(out_path, 48000)
    worst = 0.0
    for t in seams:
        i = int(t * 48000)
        w = hi[max(0, i - 480):i + 480]
        if len(w) > 1:
            worst = max(worst, float(np.max(np.abs(np.diff(w)))))
    # a click is a jump far bigger than the voice itself makes: the limit follows the loudness and the voice's own sharpest sounds
    d = np.abs(np.diff(hi)) if len(hi) > 1 else np.zeros(1)
    lim = max(0.15 * 10 ** ((float(style["audio"]["target_lufs"]) + 16.0) / 20), 1.15 * float(np.percentile(d, 99.95)))
    add("clicks at joins", worst < lim, f"{len(seams)} joins, largest sample jump {worst:.3f} (limit {lim:.3f})", "warn")
    bd = media.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(out_path), "-vf",
                    "blackdetect=d=0.1:pix_th=0.05", "-an", "-f", "null", "-"], check=False).stderr
    nb = bd.count("black_start")
    add("black frames", nb == 0, f"{nb} black segment(s)")
    heard = []
    if verify_words:
        try:
            if transcribe.cloud_only():
                heard = cloud_asr.transcribe(out_path, None)["words"]
            else:
                heard = transcribe.transcribe_chunks(x, 16000, cuts.chunks_for_asr(regs))
            a = [transcribe.norm(w["w"]) for w in planned_words]
            b = [transcribe.norm(w["w"]) for w in heard]
            sm = difflib.SequenceMatcher(None, a, b)
            diffs = [f'{tag}: planned "{" ".join(a[i1:i2])}" / heard "{" ".join(b[j1:j2])}"'
                     for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]
            add("words survive the cut", sm.ratio() >= 0.95,
                f"{sm.ratio() * 100:.1f}% match between planned and re-transcribed words"
                + (f"; differences: {diffs[:6]}" if diffs else ""), "warn")
        except cloud_asr.CloudASRError:
            checks.append({"check": "words survive the cut", "status": "warn",
                           "detail": "Cloud speech verification was unavailable; listen to the exported video. No local model was loaded."})
    else:
        checks.append({"check": "words survive the cut", "status": "skipped",
                       "detail": "not re-transcribed for this language backend; check by listening"})
    add("captions in safe area", not [n for n in layout_notes if "outside" in n],
        "; ".join(n for n in layout_notes if "outside" in n) or "all captions inside the safe area", "warn")
    stuck = [n for n in layout_notes if ("no clear spot" in n and "call to action" not in n) or "face fills" in n]
    moved = [n for n in layout_notes if "moved off the face" in n or "to clear the face" in n]
    add("writing kept off the face", not stuck,
        "; ".join(stuck) if stuck else ("; ".join(moved) if moved else "nothing needed moving"), "warn")
    if sheet_path:
        n = 12
        media.run(["ffmpeg", "-y", "-v", "error", "-i", str(out_path), "-vf",
                   f"fps={n}/{max(p['duration'], 1):.3f},scale=180:320,tile=6x2", "-frames:v", "1",
                   "-update", "1", str(sheet_path)], check=False)
    worst_status = "fail" if any(k["status"] == "fail" for k in checks) else (
        "warn" if any(k["status"] == "warn" for k in checks) else "pass")
    return {"verdict": worst_status, "checks": checks, "heard_text": " ".join(w["w"] for w in heard)}


# ---------------------------------------------------------------- the stricter checks (plan, then the file)

def _verdict(checks):
    return "fail" if any(k["status"] == "fail" for k in checks) else (
        "warn" if any(k["status"] == "warn" for k in checks) else "pass")


def merge(result, *more):
    """Add the plan checks and the final file checks to a QA result (same check name: the later one is dropped)."""
    result = dict(result or {"checks": []})
    have = {c["check"] for c in result.get("checks", [])}
    checks = list(result.get("checks", []))
    for m in more:
        for c in (m or {}).get("checks", []) if isinstance(m, dict) else (m or []):
            if c["check"] not in have:
                checks.append(c)
                have.add(c["check"])
    result["checks"] = checks
    result["verdict"] = _verdict(checks)
    return result


_CMAPS = {}


def missing_glyphs(text, font_name):
    """Characters of `text` the font cannot draw (they would show as empty boxes)."""
    import os
    from . import render
    path = font_name if os.path.isabs(str(font_name)) else os.path.join(render.FONT_DIR, str(font_name) + ".ttf")
    if not os.path.exists(path):
        return []
    try:
        if path not in _CMAPS:
            from fontTools.ttLib import TTFont
            _CMAPS[path] = set(TTFont(path, lazy=True).getBestCmap() or {})
        cmap = _CMAPS[path]
    except Exception:
        return []
    return sorted({ch for ch in text if not ch.isspace() and ord(ch) not in cmap and ch not in "‌‍‎‏"})


def text_problems(text):
    """Typing slips in on-screen writing: a word written twice in a row, a space before punctuation, broken quotes."""
    import re
    out = []
    ws = [w.lower().strip(".,!?؟،:;\"'«»") for w in str(text).split()]
    for a, b in zip(ws, ws[1:]):
        if a and a == b and not a.isdigit():
            out.append(f'"{a} {b}" written twice')
    if re.search(r"\s[,.!?؟،:;]", str(text)):
        out.append("a space before punctuation")
    if str(text).count('"') % 2:
        out.append("a quote mark is not closed")
    return out


def plan_checks(style, overlays, hands, rows, out_dur, words=(), face_zone=None, face=None, src=None, zoom_at=None):
    """Checks on the plan, before the picture is made: spoken orders on time, writing off the face and the hands,
    no missing letters or typing slips in what is written on screen."""
    from . import render
    W, H = style["canvas"]["width"], style["canvas"]["height"]
    checks = []
    def add(name, ok, detail, level="fail"):
        checks.append({"check": name, "status": "pass" if ok else level, "detail": detail})
    if rows:
        late = [r for r in rows if r.get("word_at") is not None and not (-0.55 <= float(r["at"]) - float(r["word_at"]) <= 0.65)]
        undone = [r for r in rows if str(r.get("did", "")).startswith("not done")]
        add("spoken orders on time", not late,
            f"{len(rows)} order(s): every effect starts on your words or on the gesture that goes with them"
            if not late else f"{len(late)} effect(s) start too early or too late: " +
            ", ".join(f'"{r["said"]}" at {r["word_at"]:.2f} s, effect at {r["at"]:.2f} s' for r in late[:4]))
        if undone:
            add("spoken orders done", False, "; ".join(f'"{r["said"]}": {r["did"]}' for r in undone[:4]), "warn")
    on_hands = render.text_on_hands(overlays, hands, W, H) if hands else []
    add("writing kept off the hands", not on_hands,
        "hands tracked; no writing over them" if hands and not on_hands else
        ("hands not seen or not tracked in this recording" if not hands else
         f"{len(on_hands)} piece(s) of writing touch a hand: " + ", ".join(f"{k} at {t:.1f} s" for k, t in on_hands[:5])), "warn")
    if face_zone:
        on_face = []
        for o in overlays:
            if o.kind in ("caption", "card", "callout", "intro"):
                zz = face_zone
                if zoom_at is not None and face:           # where the face really is while this is on screen
                    z = max(zoom_at(t) for t in np.arange(o.t0, max(o.t1, o.t0 + 0.01), 0.1))
                    zz = render.face_zone(face, src, style["canvas"], {"mode": "none", "peak": z})
                fz = (zz["x0"] * W, zz["x1"] * W, zz["y0"] * H, zz["y1"] * H)
                h, w = o.img.shape[:2]
                if not (o.cx + w / 2 <= fz[0] or o.cx - w / 2 >= fz[1] or o.cy + h / 2 <= fz[2] or o.cy - h / 2 >= fz[3]):
                    on_face.append((o.kind, o.t0))
        add("writing kept off the face (plan)", not on_face,
            "nothing written over the face" if not on_face else
            f"{len(on_face)} piece(s) over the face (see-through): " + ", ".join(f"{k} at {t:.1f} s" for k, t in on_face[:4]), "warn")
    texts = []
    cf = (style.get("cards") or {}).get("font", style["captions"]["font"])
    for sp in style.get("visuals") or []:
        if sp.get("type") == "card" and sp.get("text"):
            texts.append((sp["text"], cf, "card"))
    ban = style.get("banner") or {}
    if ban.get("enabled") and str(ban.get("text") or "").strip():
        texts.append((ban["text"], ban.get("font", "Poppins-Black"), "title banner"))
    it = style.get("intro") or {}
    if it.get("enabled") and str(it.get("name") or "").strip():
        texts.append((f'{it["name"]} {it.get("tagline") or ""}', it.get("font") or style["callouts"]["font"], "intro"))
    for e in style.get("fx") or []:
        if e.get("kind") == "behind" and e.get("text"):
            texts.append((e["text"], cf, "words behind you"))
    cta = render.find_cta(list(words), style.get("_language", "en")) if words and (style.get("cta") or {}).get("enabled", True) else None
    if cta:
        texts.append((cta["text"], (style.get("cta") or {}).get("font") or style["callouts"]["font"], "call to action"))
    cap_font = style["captions"]["font"]
    cap_chars = "".join(sorted({c for w in words for c in str(w.get("w", ""))}))
    if cap_chars:
        texts.append((cap_chars, cap_font, "captions"))
    probs = []
    for t, fnt, label in texts:
        miss = missing_glyphs(t, fnt)
        if miss:
            probs.append(f"{label}: the font cannot draw {''.join(miss[:8])}")
        if label != "captions":
            probs += [f"{label}: {p}" for p in text_problems(t)]
    add("spelling and letters on screen", not probs,
        f"{len(texts)} piece(s) of writing checked: no missing letters, no doubled words" if not probs else "; ".join(probs[:6]),
        "warn")
    return {"checks": checks}


def _stream_durations(path):
    import json, subprocess
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration,start_time,nb_frames",
                        "-of", "json", str(path)], capture_output=True, text=True)
    out = {}
    for s in json.loads(p.stdout or "{}").get("streams", []):
        out[s.get("codec_type")] = {"duration": float(s.get("duration") or 0), "start": float(s.get("start_time") or 0),
                                    "frames": int(s["nb_frames"]) if str(s.get("nb_frames", "")).isdigit() else None}
    return out


def _lag(a, b, sr, max_lag):
    """Lag (seconds) of b against a from their loudness envelopes; positive: b is late."""
    hop = int(sr * 0.005)
    def env(x):
        n = len(x) // hop
        return np.sqrt(np.mean(x[:n * hop].reshape(n, hop) ** 2, axis=1) + 1e-9) if n else np.zeros(1)
    ea, eb = env(a), env(b)
    n = min(len(ea), len(eb))
    if n < 50:
        return 0.0
    ea, eb = ea[:n] - ea[:n].mean(), eb[:n] - eb[:n].mean()
    L = int(max_lag / 0.005)
    best, bl = -1e18, 0
    for l in range(-L, L + 1):
        v = float(np.dot(ea[max(0, -l):n - max(0, l)], eb[max(0, l):n - max(0, -l)]))
        if v > best:
            best, bl = v, l
    return bl * 0.005


def final_checks(out_path, style, keep_src_path=None, keep_src=None, rstats=None, rows=(), static=(), second=False):
    """Checks on the finished file, before it is handed over. Returns {"checks", "fix", "fix_why"}: fix is
    "loudness" (re-level the sound and rebuild the file) or "rerender" (make the picture again), or None."""
    c, checks, fix, why = style["canvas"], [], None, []
    rstats = rstats or {}
    def add(name, ok, detail, level="fail"):
        checks.append({"check": name, "status": "pass" if ok else level, "detail": detail})
    p = media.probe(out_path)
    fps = float(c["fps"])
    st = _stream_durations(out_path)
    v, a = st.get("video") or {}, st.get("audio") or {}
    nframes = v.get("frames") or p.get("frames")
    add("size and frame rate", (p["width"], p["height"]) == (c["width"], c["height"]) and abs(p["fps"] - fps) < 0.01,
        f'{p["width"]}x{p["height"]} at {p.get("fps_str") or round(p["fps"], 3)} fps, H.264')
    if keep_src:
        want = int(keep_src.get("frames") or round(keep_src["video_duration"] * fps))
        same = nframes == want or (nframes is not None and abs(nframes - want) <= 1 and keep_src.get("frames") is None)
        add("same length as your recording", same and abs(p["duration"] - keep_src["duration"]) <= max(1.5 / fps, 0.05),
            f"{nframes} frames, {p['duration']:.3f} s (recording: {want} frames, {keep_src['duration']:.3f} s)")
        if not same and not second:
            fix, why = fix or "rerender", why + ["the frame count differs from your recording"]
    ld = media.loudness(out_path)
    tgt = float(style["audio"]["target_lufs"])
    ok_ld = ld["lufs"] is not None and abs(ld["lufs"] - tgt) <= 1.0 and (ld["true_peak"] if ld["true_peak"] is not None else -9) <= -0.5
    add("loudness", ok_ld, f'{ld["lufs"]} LUFS (target {tgt:g} +/- 1), true peak {ld["true_peak"]} dBTP', "warn" if second else "fail")
    if not ok_ld and not second and ld["lufs"] is not None:
        fix = fix or "loudness"
        why.append(f'the loudness is {ld["lufs"]} LUFS instead of {tgt:g}')
    bd = media.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(out_path), "-vf",
                    "blackdetect=d=0.1:pix_th=0.05,freezedetect=n=-55dB:d=1.6", "-an", "-f", "null", "-"], check=False).stderr
    import re
    nb = bd.count("black_start")
    frz = [(float(x), float(y)) for x, y in re.findall(r"freeze_start: ([\d.]+).*?freeze_end: ([\d.]+)", bd, re.S)]
    frz += [(float(x), p["duration"]) for x in re.findall(r"freeze_start: ([\d.]+)(?![\s\S]*freeze_end)", bd)][:1]
    frz = [f for f in frz if not any(f[0] >= s0 - 0.3 and f[1] <= s1 + 0.3 for s0, s1 in static)]
    add("no blank frames", nb == 0, f"{nb} blank stretch(es)" if nb else "no blank frames")
    add("no frozen picture", not frz, "the picture never freezes" if not frz else
        "frozen: " + ", ".join(f"{a:.1f} s to {b:.1f} s" for a, b in frz[:4]), "warn")
    sync_ok = True
    dv, da = v.get("duration") or p["duration"], a.get("duration") or p["duration"]
    gap = abs(dv - da)
    if gap > max(1.5 / fps, 0.05) or abs((a.get("start") or 0) - (v.get("start") or 0)) > 0.03:
        sync_ok = False
    detail = f"sound and picture are {gap * 1000:.0f} ms apart in length"
    if keep_src_path:                                      # the sound must sit exactly where it did in the recording
        try:
            x = media.load_audio(keep_src_path, 8000)[:8000 * 30]
            y = media.load_audio(out_path, 8000)[:8000 * 30]
            lag = _lag(x, y, 8000, 0.3)
            detail += f"; your voice is {lag * 1000:+.0f} ms from where it was recorded"
            if abs(lag) > 1.0 / fps + 0.005:
                sync_ok = False
        except Exception:
            pass
    add("sound in sync", sync_ok, detail)
    if not sync_ok and not second:
        fix, why = fix or "rerender", why + ["the sound is out of sync"]
    bw = [e for e in style.get("fx") or [] if e.get("kind") == "bw" and float(e["t1"]) - float(e["t0"]) > 0.6]
    if bw:
        import subprocess, cv2
        bad = []
        for e in bw[:6]:
            t = (float(e["t0"]) + float(e["t1"])) / 2
            r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(out_path), "-frames:v", "1", "-vf",
                                "scale=270:-2", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
            img = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR) if r.stdout else None
            if img is None:
                continue
            sat = float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1]))    # writing on top is coloured: median
            beats = [sp for sp in style.get("visuals") or [] if sp.get("_t0") is not None and sp.get("type") != "card"
                     and float(sp["_t0"]) <= t < float(sp["_t0"]) + float(sp.get("dur", 2.5))]
            if sat > 14 and not beats:
                bad.append(f"{t:.1f} s")
        add("effects visible", not bad, f"black and white checked on {len(bw)} stretch(es)" if not bad else
            "black and white not seen at " + ", ".join(bad))
        if bad and not second:
            fix, why = fix or "rerender", why + ["an effect did not show"]
    if rstats.get("cutout_frames"):
        nf, npf, fl = rstats["cutout_frames"], rstats.get("no_person_frames", 0), rstats.get("flicker_frames", 0)
        good = npf <= 0.05 * nf and fl <= 0.03 * nf
        add("cut-out edges", good, f"{nf} frame(s) cut out; {npf} without a person found (left as recorded), "
            f"{fl} with a jumpy edge (smoothed); steadiest overlap {rstats.get('min_iou', 1.0):.2f}", "warn")
    return {"checks": checks, "fix": fix, "fix_why": why}


def relevel(out_path, wav, target):
    """Bring the finished file to the loudness target: re-level the mix and put it back without touching the picture."""
    import os, shutil, soundfile as sf
    from . import render
    m = media.loudness(out_path)
    if m["lufs"] is None:
        return False
    x, sr = sf.read(wav, dtype="float32")
    g = target - m["lufs"]
    x = render._soft_limit(np.asarray(x, np.float32) * 10 ** (g / 20))
    x = np.clip(x, -0.89, 0.89)
    sf.write(wav, x, sr)
    tmp = str(out_path) + ".relevel.mp4"
    media.run(["ffmpeg", "-y", "-v", "error", "-i", str(out_path), "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
               "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-movflags", "+faststart", "-shortest", tmp])
    shutil.move(tmp, out_path)
    return True
