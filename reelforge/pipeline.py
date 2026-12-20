"""edit(): raw talking-head recording in, finished vertical reel + edit report out."""
import copy, hashlib, json, os, re, shutil, time
from . import assets, cuts, hooks, directives as directives_mod, face as facelib, media, planner, qa, render, transcribe, visuals
from . import autovis, cleanup, cloud_asr, llm, vplan, style as stylelib

def transcribe_source(src_path, style, workdir, log=print, transcript=None):
    """Speech regions and timed words for a recording; also saved as workdir/asr.json so later changes and the
    edit after an AI draft reuse it. style["asr"]: {"backend": "whisper", "language": "ar"|"fr"|"auto"}, or none
    for English. "auto": Whisper names the language from the first seconds of speech (transcribe.detect_and_transcribe)."""
    os.makedirs(workdir, exist_ok=True)
    warnings = []
    x = media.load_audio(src_path, 16000)
    regions, ainfo = cuts.speech_regions(x, 16000)
    if ainfo["dynamic_range_db"] < 18:
        warnings.append("noisy recording or music under the voice: pause trimming is unreliable on this source")
    asr = style.get("asr", {})
    chunks, language, words, heard = None, "en", None, None
    timed = True                                           # word times measured (not spread over the phrase)
    wanted = asr.get("language") if asr.get("backend") == "whisper" or asr.get("language") == "auto" else None
    require_cloud = transcribe.cloud_only()
    if require_cloud and not transcript and not cloud_asr.available():
        raise cloud_asr.CloudASRError("Cloud transcription is required. Configure GROQ_API_KEY and REELFORGE_CLOUD_ASR=1.")
    if not transcript and cloud_asr.available() and (require_cloud or wanted):
        try:
            t0 = time.time()
            r = cloud_asr.transcribe(src_path, None if wanted == "auto" else (wanted or "en"))
            raw = r.get("language_raw") or ""
            heard = r["language"] or (wanted if wanted != "auto" else "" if raw else transcribe.guess_language(r["words"]))
            name = transcribe.language_name(heard) if heard else raw.title()
            log(f"speech to text by the fast service in {time.time() - t0:.0f} s" + (f"; language: {name}" if wanted == "auto" else ""))
            if heard not in transcribe.SUPPORTED:
                raise ValueError(f"This recording sounds like {name}, which EditGlow does not edit yet. "
                                 "Choose English, Arabic or French and try again.")
            if require_cloud or heard != "en":             # cloud-only also keeps measured English words
                language, words = heard, cuts.clamp_words_to_speech(r["words"], regions)
        except cloud_asr.CloudASRError as e:
            if require_cloud:
                raise cloud_asr.CloudASRError("Cloud transcription failed; no local speech model was loaded. " + str(e)) from None
            print(f"cloud speech to text unavailable, using the local model: {e}", flush=True)
            warnings.append("the fast speech service did not answer, so this reel was transcribed on our server (slower)")
    if words is not None:
        estimated = language != "en"                      # conservative multilingual cuts; measured English words
    else:
        if transcript:                                     # a saved (possibly hand-corrected) transcript
            chunks = json.load(open(transcript, encoding="utf-8"))
            language = asr.get("language", "en")
        elif wanted in ("ar", "fr"):
            language = wanted
            chunks = transcribe.whisper_chunks(x, 16000, regions, language)
        elif wanted == "auto" and heard != "en":           # the fast service was not used: Whisper on this server finds it
            language, chunks = transcribe.detect_and_transcribe(x, 16000, regions, log=log)
        if chunks is not None:
            with open(os.path.join(workdir, "transcript.json"), "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False, indent=1)
        estimated = chunks is not None
        if estimated:
            fixed = []
            for a, b, t in chunks:
                t2, looped = transcribe.collapse_loops(t)
                if looped:
                    warnings.append(f"the speech model stuttered between {a:.0f} s and {b:.0f} s: check the captions there")
                fixed.append([a, b, t2])
            words = transcribe.words_from_chunks(fixed, regions)
            timed = False
            warnings.append("word times are estimated from phrase times, not measured, so only clear retakes "
                            "(ones with a pause around them) were removed")
        else:
            language = "en"
            words = transcribe.transcribe_chunks(x, 16000, cuts.chunks_for_asr(regions))
            words = cuts.clamp_words_to_speech(words, regions)
    log(f"transcribed {len(words)} words in {len(regions)} speech regions")
    saved = {"words": words, "regions": regions, "ainfo": ainfo, "estimated": estimated, "timed": timed, "language": language,
             "warnings": warnings}
    with open(os.path.join(workdir, "asr.json"), "w", encoding="utf-8") as f:      # for later re-edits
        json.dump(saved, f, ensure_ascii=False)
    return saved

def finish_qa(out_path, workdir):
    """The quality checks for a reel rendered with qa_later=True. Updates workdir/report.json and returns the result."""
    with open(os.path.join(workdir, "qa_input.json"), encoding="utf-8") as f:
        qi = json.load(f)
    with open(os.path.join(workdir, "report.json"), encoding="utf-8") as f:
        report = json.load(f)
    with open(os.path.join(workdir, "style.json"), encoding="utf-8") as f:
        style = json.load(f)
    result = qa.run(out_path, style, report["words"], qi["seams"], qi["notes"], os.path.join(workdir, "contact.jpg"),
                    verify_words=qi["verify"])
    result = qa.merge(result, report.get("plan_checks"), report.get("final_checks"))
    report["qa"] = result
    with open(os.path.join(workdir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    try:
        from . import notes as noteslib
        noteslib.write(report, os.path.join(workdir, "EDIT-NOTES.md"))
    except Exception as e:
        print(f"edit notes failed: {type(e).__name__}: {e}", flush=True)
    return result

KEEP_MAX_SIDE = int(os.environ.get("REELFORGE_KEEP_MAX_SIDE", "1920"))


def keep_canvas(style, src, warnings):
    """Keep my timing: the reel has the recording's own size and frame rate. Above KEEP_MAX_SIDE pixels on the long
    side (4K), the picture is brought down to that size, same shape, to keep editing time reasonable."""
    w, h = int(src["width"]), int(src["height"])
    big = max(w, h)
    if big > KEEP_MAX_SIDE:
        k = KEEP_MAX_SIDE / big
        w, h = int(round(w * k / 2)) * 2, int(round(h * k / 2)) * 2
        warnings.append(f"the recording is {src['width']}x{src['height']}; the reel is {w}x{h} (same shape) "
                        "to keep the edit time reasonable")
    w, h = w // 2 * 2, h // 2 * 2
    fps = src["fps"] if abs(src["fps"] - round(src["fps"])) > 0.01 else int(round(src["fps"]))
    return stylelib.merge(style, {"canvas": {"width": w, "height": h, "fps": fps, "fps_str": src.get("fps_str") or str(fps)},
                                  "pacing": {"trim_pauses": False}})


def _orders(words, style, log, warnings):
    """Edit orders said out loud: the phrase list, then the AI for natural ones (when a key is set)."""
    from . import orders as orderlib
    from .screens import TEMPLATES
    found = orderlib.find_said(words)
    ai = []
    if llm.available() and words:
        try:
            ai = orderlib.parse_ai(llm.complete("You find spoken editing orders and answer with JSON only.",
                                                orderlib.ai_prompt(words, sorted(TEMPLATES)), 1500), words, sorted(TEMPLATES))
        except Exception as e:
            warnings.append(f"the AI could not read your spoken orders this time ({type(e).__name__}); the usual phrases were used")
    merged = orderlib.merge(found, ai)
    if merged:
        log(f"spoken orders: {len(merged)} ({', '.join(orderlib.NAMES[o['action']] for o in merged[:6])}"
            + (", ..." if len(merged) > 6 else "") + ")")
    return merged


def edit(src_path, out_path, style, workdir=None, log=print, transcript=None, directives=None,
         assets_dir=None, auto_broll=False, max_generations=None, reuse=None, extra_cuts=None, caption_fixes=None, brief="",
         word_edits=None, restores=None, hook=None, brand="", qa_later=False):
    """reuse: path of an earlier run's asr.json, so a re-edit skips transcription.
    extra_cuts: [[start, end, text]] in SOURCE seconds, removed on the user's request.
    caption_fixes: [[find, replace]] applied to the transcript words (captions and anchors follow).
    word_edits: {source word index: new text}, from the hand editor.
    restores: [[start, end]] SOURCE seconds the user wants kept even if the engine would remove them.
    hook: None (no hooks), or {"pick": n, "candidates": [...] or None, "warmup": [...], "types": "auto" or [...],
          "extras": {...} or None} (see hooks.py). With nothing saved the hook finder runs once; later versions reuse it.
          types "auto": about two of verbal / title / interrupt / rehook, chosen for the recording.
    style["timing"] "keep": nothing is cut and the reel has the recording's length, size and frame rate.
    style["orders"]["enabled"]: edit orders said out loud are done at the moment they are said (orders.py)."""
    from . import grade as gradelib, hands as handslib, notes as noteslib, orders as orderlib
    t0 = time.time()
    workdir = workdir or os.path.splitext(out_path)[0] + "_work"
    os.makedirs(workdir, exist_ok=True)
    src = media.probe(src_path)
    if not src["has_audio"]:
        raise ValueError("the recording has no audio track")
    log(f"source: {src['width']}x{src['height']} {src['fps']:.2f} fps {src['duration']:.1f} s")
    warnings = []
    keep = (style.get("timing") or "cut") == "keep"
    if keep:
        style = keep_canvas(style, src, warnings)
        if (style.get("end_card") or {}).get("image"):
            style = dict(style, end_card=None)
            warnings.append("keep my timing: the closing card was left out so the reel keeps your length")
    style = stylelib.with_energy(style)
    cap = style.get("captions") or {}
    if int(cap.get("max_words", 3)) > 3:                   # house rule: 1 to 3 words on screen at a time
        style = stylelib.merge(style, {"captions": {"max_words": 3}})
    fps = style["canvas"]["fps"]
    reuse_dir = os.path.dirname(reuse) if reuse else None
    # the picture check (blur, looking away, reaching for the phone, hands) runs while the sound is worked on
    wait_shots = cleanup.start_shot_check(src_path, workdir, reuse_dir, facelib.MODEL)

    log("Reading speech")
    language = None
    if reuse and os.path.exists(reuse):
        saved = json.load(open(reuse, encoding="utf-8"))
        words, regions, ainfo, estimated = saved["words"], saved["regions"], saved["ainfo"], saved["estimated"]
        language = saved.get("language")
        warnings += saved.get("warnings") or []
        log(f"reusing the transcript: {len(words)} words")
        with open(os.path.join(workdir, "asr.json"), "w", encoding="utf-8") as f:      # for later re-edits
            json.dump(saved, f, ensure_ascii=False)
    else:
        saved = transcribe_source(src_path, style, workdir, log, transcript)
        words, regions, ainfo, estimated, language = (saved[k] for k in ("words", "regions", "ainfo", "estimated", "language"))
        warnings += saved["warnings"]
    log("Writing suggestions")
    timed = saved.get("timed", not estimated)
    warnings = [w for w in warnings if "false starts and fillers is switched off" not in w]
    if language and style.get("asr", {}).get("language") == "auto":     # found while transcribing: fonts follow the language
        style = stylelib.for_language(style, language)
    words = copy.deepcopy(words)
    for i, txt in (word_edits or {}).items():              # one word retyped in the editor
        i = int(i)
        if 0 <= i < len(words) and str(txt).strip():
            words[i]["w"] = str(txt).strip()[:40]
    for find, repl in caption_fixes or []:                # user-corrected wording
        ft = [transcribe.norm(t) for t in find.split() if transcribe.norm(t)]
        toks, i = [transcribe.norm(w["w"]) for w in words], 0
        while ft and i <= len(words) - len(ft):
            if toks[i:i + len(ft)] == ft:
                words[i]["w"] = repl
                words[i]["e"] = words[i + len(ft) - 1]["e"]
                del words[i + 1:i + len(ft)]; del toks[i + 1:i + len(ft)]
                toks[i] = ""
            i += 1
        words = [w for w in words if w["w"].strip()]

    spoken = _orders(words, style, log, warnings) if (style.get("orders") or {}).get("enabled") else []

    hook_info, hook_c = None, None
    if hook is not None:
        found = hook if hook.get("candidates") is not None else hooks.find(words, brand=brand)
        cands = found.get("candidates") or []
        pick = int(hook.get("pick") or 0)
        hook_c = cands[pick] if 0 <= pick < len(cands) else None
        hook_info = {"candidates": cands, "warmup": found.get("warmup") or [], "by": found.get("by", "saved"), "pick": pick,
                     "reused": hook.get("candidates") is not None,
                     "mode": "none", "used": hook_c}
        if not cands:
            warnings.append("no line in this recording works as a hook on its own: the opening was left as recorded")
        if estimated and cands:
            warnings.append("word times are estimated for this language: check that the opening line starts and ends cleanly")
        log(f"hook: {len(cands)} candidate(s) by {hook_info['by']}" + (f', using "{hook_c["text"][:60]}"' if hook_c else ""))
        seed = int(hashlib.md5(" ".join(w["w"] for w in words).encode()).hexdigest()[:6], 16)
        hook_info["extras"] = hook.get("extras") or hooks.extras(words, language or "en", brand, seed)
        hook_info["types_requested"] = hook.get("types", "auto")

    pc = dict(style["pacing"])
    if keep:                                               # nothing is cut: no need to look for retakes
        pc.update(remove_retakes=False, remove_fillers=False)
    shots = wait_shots()
    shot_spans, hand_samples = shots["spans"], shots["hands"]
    x16 = media.load_audio(src_path, 16000)
    removals, covers_src, cnotes, cstats = cleanup.find_removals(
        words, regions, x16, 16000, src["duration"], timed, pc, shot_spans,
        language or "en", log, cache_dirs=(workdir, reuse_dir))
    warnings += cnotes
    if keep:
        # a bad camera moment cannot be cut: it is covered with a visual instead (when visuals are on)
        covers_src = sorted(list(covers_src) + [(a, b, "shot") for a, b, why, txt in removals if not txt])
        removals = []
        if extra_cuts:
            warnings.append("keep my timing is on, so the cuts you asked for were not made")
        if hook_info and hook_info.get("warmup"):
            hook_info["warmup"] = []
    else:
        if removals:
            log(cleanup.summary(removals))
        if restores:                                       # the user put these words back
            removals = [r for r in removals if not any(r[0] < b and a < r[1] for a, b in restores)]
        order_cuts = []
        if spoken and (style.get("orders") or {}).get("cut_words", True):
            order_cuts = [r for r in orderlib.cut_spans(spoken, words)
                          if not any(r[0] < b and a < r[1] for a, b in (restores or []))]
        removals = sorted(removals + [(float(a), float(b), "removed on your request", t) for a, b, t in (extra_cuts or [])]
                          + [(float(a), float(b), "warm-up removed for a stronger opening",
                              " ".join(w["w"] for w in words if a <= w["s"] < b)) for a, b in (hook_info or {}).get("warmup", [])]
                          + order_cuts)
    ends = [w["e"] for w in words if re.search(r"[.!?؟…]$", w["w"].strip())]
    if keep:
        n_src = int(src["frames"]) if src.get("frames") else int(round(src["video_duration"] * fps))
        keeps = [(0, n_src)]
    else:
        keeps = cuts.build_keeps(regions, removals, src["duration"], fps, pc["max_pause"], pc["keep_pause"],
                                 pc["trim_pauses"], pc.get("gap_max"), ends)
    if not keeps:
        raise ValueError("no speech found in the recording")
    teaser, offset, chosen = None, 0.0, []
    if hook_info is not None:                              # which hook types this reel gets (about two)
        ex = hook_info["extras"]
        def kept(t):
            return any(a / fps <= t < b / fps for a, b in keeps)
        rk = ex.get("rehook") if ex.get("rehook") and kept(float(ex["rehook"]["s"]) + 0.05) else None
        avail = {"interrupt"} | ({"verbal"} if hook_c else set()) | ({"title"} if ex.get("title") else set()) | ({"rehook"} if rk else set())
        req = hook_info["types_requested"]
        have_title = bool(style.get("banner", {}).get("enabled") and str(style["banner"].get("text", "")).strip())
        chosen = hooks.choose(avail, ex.get("suggest") or [], sum(b - a for a, b in keeps) / fps,
                              int(hashlib.md5(" ".join(w["w"] for w in words).encode()).hexdigest()[:6], 16),
                              None if req == "auto" else list(req or []), have_title)
        if "verbal" not in chosen:
            hook_c = hook_info["used"] = None
        hook_info.update(types=chosen, names=[hooks.NAMES[t] for t in chosen], title_from="banner" if have_title else "ai",
                         rehook=rk if "rehook" in chosen else None)
        log("hooks: " + (", ".join(hooks.NAMES[t] for t in chosen) or "none"))
    if hook_c:                                             # front: already opens the reel; teaser: play it first
        mid = (hook_c["s"] + hook_c["e"]) / 2
        if not any(a / fps <= mid < b / fps for a, b in keeps):
            warnings.append("the chosen opening line was cut from the reel, so it was not used")
            hook_c = hook_info["used"] = None
        elif cuts.src_to_out(hook_c["s"], keeps, fps) < 1.0:
            hook_info["mode"] = "front"
        elif keep:                                         # a teaser would add time: not with keep my timing
            warnings.append("keep my timing: your strongest line was not repeated at the start, so the length stays the same")
            hook_c = hook_info["used"] = None
        else:
            ts = max(0, int((hook_c["s"] - 0.04) * fps)); te = min(int(src["duration"] * fps), int((hook_c["e"] + 0.15) * fps) + 1)
            teaser, offset = (ts, te), (te - ts) / fps
            hook_info["mode"] = "teaser"
    all_keeps = ([teaser] if teaser else []) + keeps
    out_words, out_dur = cuts.remap_words(words, all_keeps, fps)
    main_words = [w for w in out_words if w["s"] >= offset - 0.01]
    seams = cuts.seam_times(all_keeps, fps)
    log(f"cut plan: {src['duration']:.1f} s -> {out_dur:.1f} s, {len(keeps)} segments, {len(removals)} removal(s)"
        + (" (keep my timing)" if keep else ""))

    def kept_src(t):
        return any(a / fps <= t < b / fps for a, b in keeps)
    def to_out(t):
        return cuts.src_to_out(t, keeps, fps) + offset if kept_src(t) else None
    cap_words = out_words                                  # what is written on screen: without the words that were only
    if spoken:                                             # instructions to the editor ("zoom in", "back to normal")
        instr = [(to_out(a + 0.03), to_out(b - 0.03)) for a, b in orderlib.instruction_spans(spoken, words)]
        instr = [(a - 0.03, b + 0.03) for a, b in instr if a is not None and b is not None]
        cap_words = [w for w in out_words if not any(a <= (w["s"] + w["e"]) / 2 <= b for a, b in instr)]
        main_words = [w for w in cap_words if w["s"] >= offset - 0.01]

    # spoken orders: when they were said (or the gesture that went with them) -> what happens on screen
    order_rows, order_events, order_fx, order_specs = [], [], [], []
    if spoken:
        gest = handslib.events(hand_samples) + handslib.snaps(x16, 16000, hand_samples)
        eff = orderlib.plan(spoken, words, src["duration"], gest)
        for e in eff:                                      # when only the order's own words were cut, the effect starts
            if not keep and e.get("by") == "words":        # where the reel picks up again
                nxt = e["i1"] + 1                          # (the next words may be another order, cut too)
                while nxt < len(words) and not kept_src(float(words[nxt]["s"]) + 0.02) and \
                        float(words[nxt]["s"]) - float(words[e["i1"]]["e"]) < 4.0:
                    nxt += 1
                e["after"] = round(float(words[nxt]["s"]) + 0.02 if nxt < len(words) else float(words[e["i1"]]["e"]) + 0.12, 3)
        out_eff = orderlib.to_output(eff, lambda t: cuts.src_to_out(t, keeps, fps), kept_src, offset, out_dur)
        cut_on = bool((style.get("cutout") or {}).get("enabled"))
        if cut_on and any(e["kind"] in ("behind", "background") for e in out_eff):
            from . import fx as fxlib
            if not fxlib.cutout_available():
                cut_on = False
                warnings.append("cut-out effects are not installed on this service right now, so they were left out")
        order_events, order_fx, order_specs, onotes, order_rows = orderlib.to_engine(
            out_eff, words, cut_on, lambda ws, a, b: vplan.keyword_screen_for(ws, a, b, default=None))
        warnings += onotes
        if len(out_eff) < len(eff):
            warnings.append(f"{len(eff) - len(out_eff)} spoken order(s) were in a part that was cut, so they were not done")

    try:
        fc = facelib.detect(src_path, src["duration"])
    except facelib.FaceDetectionUnavailable:
        fc = None                                           # the detector itself couldn't run (model missing, etc);
                                                              # same centre-crop fallback as "ran fine, no face found"
    if fc is None:
        warnings.append("no face tracking for this run (model missing or no face found): centre crop used")
    grade_note = ""
    if (style.get("colour") or "natural") == "natural":
        try:
            cube = os.path.join(workdir, "grade.cube")
            if reuse_dir and os.path.exists(os.path.join(reuse_dir, "grade.cube")) and not os.path.exists(cube):
                shutil.copy(os.path.join(reuse_dir, "grade.cube"), cube)
                grade_note = "colour: the same natural skin correction as before"
            if not os.path.exists(cube):
                c, grade_note = gradelib.prepare(src_path, workdir, facelib.MODEL)
            if os.path.exists(cube):
                grade_note = grade_note or "colour: natural skin correction, a touch of warmth"
                # a bare job-local filename, not the full path: a path with spaces, parentheses or a drive-letter
                # colon has been unreliable inside an ffmpeg filter option on some builds even quoted; the renderer
                # instead runs its decoder with this directory as its working folder, so "grade.cube" always
                # resolves, whatever the folder it actually lives in is called.
                style = dict(style, grade={"filter": "lut3d=file=grade.cube", "dir": workdir, "note": grade_note})
        except Exception as e:
            print(f"colour step failed: {type(e).__name__}: {e}", flush=True)
            grade_note = "colour: left as recorded this time"
    specs = copy.deepcopy(list(style.get("visuals", [])))
    if directives:
        parsed, dnotes = directives_mod.parse(directives)
        specs += parsed
        warnings += dnotes
    specs += order_specs
    covers = []                                            # weak camera moments while talking, on the output timeline
    for a, b, kind in covers_src:
        mid = (a + b) / 2
        if any(ka / fps <= mid < kb / fps for ka, kb in keeps):
            oa, ob = cuts.src_to_out(a, keeps, fps) + offset, cuts.src_to_out(b, keeps, fps) + offset
            if ob - oa >= 0.4:
                covers.append((round(oa, 3), round(ob, 3), kind))
    avoid = [(round(max(0.0, out_dur - 3.0), 2), round(out_dur + 1, 2))]   # the closing call to action stays on the speaker
                                                           # and the hooks stay visible: no b-roll over them
    if "title" in chosen or hook_c:
        avoid.append((0.0, round(max(offset + 0.4, 2.8), 2)))
    if hook_info and hook_info.get("rehook"):
        t_r = cuts.src_to_out(float(hook_info["rehook"]["s"]), keeps, fps) + offset
        avoid.append((round(t_r - 0.4, 2), round(t_r + 2.3, 2)))
    intro0 = dict(style.get("intro") or {})
    if intro0.get("enabled") and str(intro0.get("name") or "").strip() and out_dur > 4.0:
        at = 0.5 if not ("title" in chosen or (hook_c and hook_c.get("screen_text"))) else 2.8
        intro0["at"] = at
        style = dict(style, intro=intro0)
        avoid.append((0.0, round(at + float(intro0.get("dur", 3.2)) + 1.0, 2)))   # the intro name stays on the speaker
    for sp in order_specs:                                 # what she asked for out loud wins over automatic b-roll
        avoid.append((round(float(sp["at"]) - 0.6, 2), round(float(sp["at"]) + float(sp.get("dur", 3)) + 0.6, 2)))
    n_before = len(avoid)
    for e in order_fx:                                     # an effect she asked for stays visible: no b-roll over it
        avoid.append((round(e["t0"] - 0.6, 2), round(e["t1"] + 0.6, 2)))
    for e in order_events:
        avoid.append((round(e["t"] - 0.6, 2), round(e["t"] + float(e.get("dur", 0.5)) + 0.6, 2)))
    asked = avoid[n_before - len(order_specs):] if order_specs else avoid[n_before:]
    covers = [c for c in covers if not any(c[0] < b and c[1] > a for a, b in asked)]   # what was asked out loud wins over covers
    auto_specs = []
    if auto_broll:                                         # "screens" | "light" | "rich"
        auto_specs, pnotes = autovis.plan(main_words, auto_broll, out_dur, keeps, fps, offset, covers,
                                          brief=brief or directives or "", brand=brand, language=language or "en", log=log,
                                          avoid=avoid, every=float(style.get("visual_every") or 7.0))
        fc_ref = style.get("full_cards") or {}
        if fc_ref.get("enabled"):                          # the copied style uses full-screen text cards: some visuals
            k = 0                                          # become her words, big, on that card colour
            for sp in auto_specs:
                if sp.get("type") == "screen" and sp.get("layout", "full") == "full" and sp.get("why") != "cover" and sp.get("when"):
                    if k % 2 == 0 and sp.get("screen") != "quote":
                        sp.update(screen="quote", fields={"text": " ".join(str(sp["when"]).split()[:12])}, title="")
                    k += 1
        specs += auto_specs
        warnings += pnotes
    elif covers:
        warnings.append(f"{len(covers)} moment(s) of the recording look weak (blur, looking away or movement); "
                        "turn on visuals to cover them")
    adir = assets_dir or os.path.join(workdir, "assets")
    try:
        img_p, vid_p = assets.providers_from_env()
    except Exception as e:
        img_p = vid_p = None
        warnings.append(f"generation switched off for this run: {e}")
    if max_generations is not None and hasattr(img_p, "budget"):
        img_p.budget = min(img_p.budget, max(0, int(max_generations)))      # never generate more than the user can pay for
    sc = style.get("screens") or {}
    screen_ctx = {"W": style["canvas"]["width"], "H": style["canvas"]["height"],
                  "lang": (language if language in ("en", "ar", "fr") else None) or "en",
                  "doc_lang": sc.get("doc_lang"), "initials": sc.get("initials", ""),
                  "accent": sc.get("accent") or (style.get("captions") or {}).get("highlight") or "#7c4dff",
                  "caption_top": (round(float(style["captions"]["y"]) - float(style["captions"].get("size", 0.05)) * 1.4, 3)
                                  if (style.get("captions") or {}).get("enabled", True) else None)}
    needed, anotes = assets.resolve(specs, adir, img_p, vid_p, log=log, screen_ctx=screen_ctx)
    if getattr(img_p, "spent", 0):
        warnings.append(f"{img_p.spent} paid generation(s) were requested from Higgsfield in this run")
    warnings += anotes
    for sp in specs:                                       # editor anchors: SOURCE seconds -> output seconds
        if "src_at" in sp:
            sp["at"] = round(cuts.src_to_out(float(sp["src_at"]), keeps, fps) + offset, 3)
    hook_specs, events, hook_hits = [], [], []
    ban_on = bool(style.get("banner", {}).get("enabled") and str(style["banner"].get("text", "")).strip())
    if "title" in chosen and not ban_on:                   # title hook: a short title over the first seconds
        hook_specs.append({"type": "card", "text": hook_info["extras"]["title"], "at": 0.0, "hook": "title", "own": False,
                           "dur": round(min(max(offset + 0.4, 2.6), 3.4), 2), "y": 0.15})
    elif hook_c and hook_c.get("screen_text"):             # verbal hook alone: the line, written big while it is said
        hook_specs.append({"type": "card", "text": hook_c["screen_text"].upper(), "at": 0.0, "hook": "verbal",
                           "dur": round(min(max(offset, 1.8), 3.0) if teaser else 2.4, 2),
                           "y": 0.30 if ban_on else 0.17})
    if "rehook" in chosen and hook_info.get("rehook"):     # rehook: a short line and a slow lean in, mid-reel
        rk = hook_info["rehook"]
        t_r = round(cuts.src_to_out(float(rk["s"]), keeps, fps) + offset, 3)
        hook_specs.append({"type": "card", "text": rk["text"], "at": t_r, "hook": "rehook", "own": False, "dur": 2.0,
                           "y": 0.15})
        events.append({"kind": "rehook", "t": t_r, "dur": 1.6})
        hook_info["rehook_at"] = t_r
    if "interrupt" in chosen:                              # pattern interrupt: a quick deliberate punch-in early on
        if teaser:
            t_i = offset + 0.03                            # right on the hand-over from the teaser
        else:
            early = [p[0]["s"] for p in render.build_phrases(out_words, 8, 60) if 1.4 <= p[0]["s"] <= 4.5]
            t_i = early[0] if early else min(2.0, max(out_dur - 1.0, 0.5))
        events.append({"kind": "interrupt", "t": round(t_i, 3), "dur": 0.45})
        hook_hits.append((t_i, "hit"))
        hook_info["interrupt_at"] = round(t_i, 3)
    events += order_events
    intro = dict(style.get("intro") or {})
    if intro.get("enabled") and str(intro.get("name") or "").strip():
        intro.setdefault("accent", screen_ctx["accent"])
    style = dict(style, visuals=hook_specs + specs, hook_events=events, fx=order_fx, intro=intro)
    zm = style.get("zoom") or {}
    if zm.get("mode") == "punch":                          # rhythm: punch-ins on the phrases, not only at cuts
        every = float(zm.get("every") or 0)
        size = {"lively": 5, "max": 3}.get(style.get("energy") or "calm", 8)   # livelier: more places to change the framing
        starts = [p[0]["s"] for p in render.build_phrases(out_words, size, 60)] if every > 0 else []
        style = dict(style, zoom=dict(zm, beats=render.zoom_beats(seams, starts, every or 1e9)))
    zt, _, _ = render.camera_track(style["zoom"], all_keeps, fps, events, seams)
    if events and ((style.get("zoom") or {}).get("mode", "none") != "none" or order_events):
        style = dict(style, zoom=dict(style["zoom"], peak=round(float(zt.max()), 4)))   # text must clear the face at the tightest framing
    def zoom_at(t):
        return float(zt[min(len(zt) - 1, max(0, int(t * fps)))]) if len(zt) else 1.0
    fz = render.face_zone(fc, src, style["canvas"])
    if fz:                                                 # split-screen b-roll keeps the face in the lower panel
        style = dict(style, focus_y=fz["cy"])
    log("Preparing visuals")
    beats, cards, vnotes = visuals.plan(style, main_words if teaser else cap_words, fps, out_dur)
    warnings += vnotes
    it = style.get("intro") or {}
    if it.get("enabled") and str(it.get("name") or "").strip():
        # the intro name goes on the speaker: after a hook line written at the start, and never under a full-screen visual
        dur_i = float(it.get("dur", 3.2))
        t_i = max(float(it.get("at", 0.5)), max([c["t1"] + 0.2 for c in cards if c.get("hook") and c["t0"] < 0.3] or [0.0]))
        fulls = [(b.t0, b.t1) for b in beats if b.layout == "full"]
        for _ in range(12):
            clash = [f for f in fulls if f[0] < t_i + dur_i and f[1] > t_i]
            if not clash:
                break
            t_i = max(f[1] for f in clash) + 0.2
        if t_i > min(12.0, out_dur - dur_i - 1.0):
            style = dict(style, intro=dict(it, enabled=False))
            warnings.append("the intro name had no free moment at the start (visuals or hooks there), so it was left out")
        else:
            style = dict(style, intro=dict(it, at=round(t_i, 3)))
    quiet = [(float(sp["_t0"]), float(sp["_t0"]) + float(sp.get("dur", 2.5))) for sp in style.get("visuals", [])
             if sp.get("type") == "screen" and sp.get("screen") == "quote" and sp.get("_t0") is not None and sp.get("src")]
    quiet += [(float(sp["_t0"]), float(sp["_t0"]) + float(sp.get("dur", 2.5))) for sp in style.get("visuals", [])
              if sp.get("type") == "card" and sp.get("order") and sp.get("_t0") is not None]   # "write ...": the card says it
    if quiet:                                              # a screen that shows the spoken words: no captions on top of it
        style = dict(style, captions_pause=quiet)
    hands_out = render.hand_zones(hand_samples, src, style["canvas"], fc, style.get("zoom"), to_out, zoom_at)
    log("Preparing captions")
    overlays, hits, notes = render.plan_overlays(style, cap_words, out_dur, fc, cards, src, hands_out, language or "en", zoom_at)
    n_hook = sum(1 for c in cards if c.get("hook"))         # hook lines are reported apart from the creator's own cards
    hits += [(b.t0, "whoosh") for b in beats] + hook_hits
    if hook_c and not any(sp.get("at") == 0.0 for sp in hook_specs):
        hits.append((0.0, "pop"))
    if teaser:
        hits.append((offset, "whoosh"))
        style = dict(style, flash_at=[offset])
    mus = dict(style.get("music") or {})
    if mus.get("bed"):
        mus.setdefault("energy", style.get("energy") or "calm")
        mus.setdefault("seed", int(hashlib.md5(" ".join(w["w"] for w in words).encode()).hexdigest()[:4], 16))
        style = dict(style, music=mus)
    plan_checks = qa.plan_checks(dict(style, _language=language or "en"), overlays, hands_out, order_rows, out_dur,
                                 cap_words, render.face_zone(fc, src, style["canvas"], style.get("zoom")), fc, src, zoom_at)
    wav = os.path.join(workdir, "mix.wav")
    n_frames = keeps[0][1] if keep else None
    log("Preparing audio")
    placed = render.build_audio(src_path, all_keeps, fps, style, hits, wav, keep_timing=keep, frames=n_frames)
    rstats = {}
    log("Creating video")
    n = render.render(src_path, src, out_path, all_keeps, style, overlays, fc, wav, beats, stats=rstats)
    log(f"rendered {n} frames in {time.time() - t0:.0f} s")
    final = qa.final_checks(out_path, style, src_path if keep else None, src if keep else None, rstats, order_rows,
                            static=[(out_dur, out_dur + 30.0)])
    if final.get("fix"):                                   # one automatic repair, then the checks again
        log("final check: " + "; ".join(final["fix_why"]) + ", fixing it")
        if final["fix"] == "loudness":
            qa.relevel(out_path, wav, float(style["audio"]["target_lufs"]))
        else:
            rstats = {}
            n = render.render(src_path, src, out_path, all_keeps, style, overlays, fc, wav, beats, stats=rstats)
        final = qa.final_checks(out_path, style, src_path if keep else None, src if keep else None, rstats, order_rows,
                                static=[(out_dur, out_dur + 30.0)], second=True)

    report = {
        "source": {"file": os.path.basename(str(src_path)), **src},
        "output": {"file": os.path.basename(str(out_path)), "duration": round(out_dur, 2),
                   "time_removed": round(src["duration"] - out_dur, 2) if not keep else 0.0,
                   "width": style["canvas"]["width"], "height": style["canvas"]["height"],
                   "fps": style["canvas"].get("fps_str") or style["canvas"]["fps"], "frames": n},
        "style": style["name"],
        "timing": "keep" if keep else "cut",
        "energy": style.get("energy") or "calm",
        "audio_analysis": ainfo,
        "removed": [{"from": round(a, 2), "to": round(b, 2), "reason": r, "text": t} for a, b, r, t in removals],
        "cleanup": cstats, "covers": covers,
        "shots": [s.dict() for s in shot_spans],
        "hands_tracked": bool(hand_samples),
        "keeps_source_seconds": [[round(a / fps, 3), round(b / fps, 3)] for a, b in keeps],
        "teaser_source_seconds": [round(teaser[0] / fps, 3), round(teaser[1] / fps, 3)] if teaser else None,
        "hook": hook_info,
        "language": language,
        "end_card_seconds": float((style.get("end_card") or {}).get("dur", 0)) if (style.get("end_card") or {}).get("image") else 0.0,
        "transcript": " ".join(w["w"] for w in out_words),
        "words": out_words,
        "orders": order_rows,
        "effects": {"camera": [e for e in events if e.get("order")], "picture": order_fx, "stats": rstats},
        "colour": (style.get("grade") or {}).get("note") or grade_note or ("colour left as recorded" if style.get("colour") == "none" else ""),
        "sound": {"voice": (style.get("voice") or {}).get("clean", "clean"), "target_lufs": style["audio"]["target_lufs"],
                  "music": "your file" if (style.get("music") or {}).get("path") else ("soft bed" if (style.get("music") or {}).get("bed") else "none")},
        "graphics": [{"kind": k, "count": sum(1 for o in overlays if o.kind == k) - (n_hook if k == "card" else 0)}
                     for k in ("banner", "caption", "callout", "card", "intro")] + [{"kind": "hook text", "count": n_hook}] +
                    [{"kind": f"{b.kind} ({b.layout})", "from": round(b.t0, 2), "to": round(b.t1, 2)} for b in beats],
        "sfx": placed, "face": fc, "face_zone": render.face_zone(fc, src, style["canvas"], style.get("zoom")),
        "zoom_beats": (style.get("zoom") or {}).get("beats"),
        "warnings": warnings, "assets_needed": needed, "paid_generations": int(getattr(img_p, "spent", 0) or 0),
        "generation": dict(getattr(img_p, "usage", None) or {"images": 0, "video_seconds": 0, "usd": 0.0, "usd_known": True}),
        "cutout_used": bool(rstats.get("cutout_used")),
        "style_matched": bool(style.get("name") == "cloned" or style.get("_cloned")),
        "auto_visuals": auto_specs,
        "visual_plan": [{k: v for k, v in sp.items()} for sp in specs],
        "plan_checks": plan_checks,
        "final_checks": final,
        "qa": {"verdict": "pending", "checks": [], "pending": True} if qa_later else
              qa.run(out_path, style, out_words, seams, notes, os.path.join(workdir, "contact.jpg"), verify_words=not estimated),
        "render_seconds": round(time.time() - t0, 1),
    }
    if not qa_later:
        report["qa"] = qa.merge(report["qa"], plan_checks, final)
    if qa_later:                                           # the reel is shown first; finish_qa() runs the checks afterwards
        with open(os.path.join(workdir, "qa_input.json"), "w", encoding="utf-8") as f:
            json.dump({"seams": seams, "notes": notes, "verify": not estimated}, f)
    with open(os.path.join(workdir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(os.path.join(workdir, "style.json"), "w", encoding="utf-8") as f:
        json.dump(style, f, indent=2)
    try:
        noteslib.write(report, os.path.join(workdir, "EDIT-NOTES.md"))
    except Exception as e:
        print(f"edit notes failed: {type(e).__name__}: {e}", flush=True)
    return report
