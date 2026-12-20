"""Turns prompted beats into files. Each prompt maps to a stable file name, so a clip is generated
once and reused on every re-render. If generation is unavailable or fails, the beat is listed in
assets_needed.json; drop a file with that name into the assets folder (or retry later) and re-render.
A video beat whose clip is missing falls back to its still image with a camera move."""
import glob, hashlib, json, os

STYLE_SUFFIX = ", vertical 9:16 composition, photographic, natural light, shallow depth of field, no text, no logos"

def key(spec):
    return hashlib.sha1((spec["type"] + "|" + spec["prompt"].lower().strip()).encode()).hexdigest()[:12]

def _find(assets_dir, stem, exts):
    for e in exts:
        hits = glob.glob(os.path.join(assets_dir, stem + e))
        if hits:
            try:
                os.utime(hits[0])                       # used again: the clean-up keeps files that reels still use
            except OSError:
                pass
            return hits[0]
    return None

IMG, VID = (".webp", ".png", ".jpg", ".jpeg"), (".mp4", ".mov", ".webm")

def _make(spec, assets_dir, image_provider, video_provider, log):
    """Generate what one prompted beat needs (its picture, then its clip). Returns (still, clip, notes)."""
    notes, stem = [], key(spec)
    still_stem = hashlib.sha1(("image|" + spec["prompt"].lower().strip()).encode()).hexdigest()[:12]
    still = _find(assets_dir, still_stem, IMG)
    if still is None and image_provider is not None:
        try:
            log(f"generating image: {spec['prompt'][:60]}")
            still = image_provider.image(spec["prompt"] + STYLE_SUFFIX, os.path.join(assets_dir, still_stem + ".webp"))
            if spec["type"] == "video" and hasattr(image_provider, "usage"):
                with getattr(image_provider, "lock", _NOLOCK):
                    image_provider.usage["images"] -= 1   # a clip's own still is part of the clip, not billed as a picture
        except Exception as e:
            print(f"image generation failed: {type(e).__name__}: {e}", flush=True)
            notes.append(f"a picture could not be made for \"{spec['prompt'][:50]}\" (not charged)")
    clip = None
    if spec["type"] == "video":
        clip = _find(assets_dir, stem, VID)
        if clip is None and video_provider is not None and still is not None:
            try:
                log(f"generating clip: {spec['prompt'][:60]}")
                clip = video_provider.video(spec["prompt"], os.path.join(assets_dir, stem + ".mp4"), still,
                                            seconds=spec.get("dur", 3.0))
            except Exception as e:
                print(f"video generation failed: {type(e).__name__}: {e}", flush=True)
                notes.append(f"a clip could not be made for \"{spec['prompt'][:50]}\" (not charged)")
    return still, clip, notes

class _NoLock:
    def __enter__(self): return self
    def __exit__(self, *a): return False
_NOLOCK = _NoLock()

def screen_key(spec, size, ctx):
    k = json.dumps([spec.get("screen"), spec.get("title", ""), spec.get("fields") or {}, ctx.get("lang"), ctx.get("doc_lang"),
                    ctx.get("accent"), ctx.get("initials"), list(size), round(float(spec.get("dur", 3.0)), 2),
                    _cap_top(spec, ctx)],
                   sort_keys=True, ensure_ascii=False)
    return "screen-" + hashlib.sha1(k.encode()).hexdigest()[:14]

def _cap_top(spec, ctx):
    """Full-screen screens stay above the captions; a screen of the spoken words pauses the captions instead."""
    if spec.get("layout", "full") != "full" or spec.get("screen") == "quote":
        return None
    return ctx.get("caption_top")

def _screen_job(args):
    kind, params, out, dur, size, cap_top = args
    from .screens import render_clip
    tmp = out + ".part.mp4"
    render_clip(kind, params, tmp, dur, size, caption_top=cap_top)
    os.replace(tmp, out)
    return out

def render_screens(beats, assets_dir, ctx, log=print):
    """Draw the finance/audit screens (screens.py) that beats ask for. Free: no outside service.
    ctx: {"W", "H", "lang", "doc_lang", "accent", "initials"}. Fills in 'src'. Returns notes."""
    from .screens import TEMPLATES
    jobs, notes = {}, []
    for sp in beats:
        if sp.get("type") != "screen" or sp.get("src"):
            continue
        if sp.get("screen") not in TEMPLATES:
            sp["missing"] = True
            notes.append(f"unknown screen \"{str(sp.get('screen'))[:30]}\" left out")
            continue
        W, H = int(ctx["W"]), int(ctx["H"])
        size = (W, H) if sp.get("layout", "full") == "full" else (W, int(H * float(sp.get("split", 0.44))) // 2 * 2)
        stem = screen_key(sp, size, ctx)
        out = os.path.join(assets_dir, stem + ".mp4")
        sp["src"] = out
        if os.path.exists(out):
            try:
                os.utime(out)
            except OSError:
                pass
            continue
        seed = int(hashlib.sha1((stem + str(sp.get("when", ""))).encode()).hexdigest()[:6], 16) % 997
        params = dict(sp.get("fields") or {}, title=sp.get("title", ""), lang=ctx.get("lang", "en"),
                      doc_lang=ctx.get("doc_lang"), accent=ctx.get("accent"), initials=ctx.get("initials", ""), seed=seed)
        jobs[out] = (sp["screen"], params, out, float(sp.get("dur", 3.0)) + 0.4, size, _cap_top(sp, ctx))
    if not jobs:
        return notes
    log(f"drawing {len(jobs)} screen(s)")
    workers = max(1, min(len(jobs), int(os.environ.get("REELFORGE_SCREEN_WORKERS", "3")), os.cpu_count() or 1))
    failed = set()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {out: ex.submit(_screen_job, a) for out, a in jobs.items()}
            for out, f in futs.items():
                try:
                    f.result()
                except Exception as e:
                    print(f"screen failed: {type(e).__name__}: {e}", flush=True)
                    failed.add(out)
    else:
        for out, a in jobs.items():
            try:
                _screen_job(a)
            except Exception as e:
                print(f"screen failed: {type(e).__name__}: {e}", flush=True)
                failed.add(out)
    for sp in beats:
        if sp.get("type") == "screen" and sp.get("src") in failed:
            sp.pop("src", None)
            sp["missing"] = True
    if failed:
        notes.append(f"{len(failed)} screen(s) could not be drawn and were left out")
    return notes

def _to_screen(spec, why, notes):
    """A picture or clip that could not be made becomes the drawn screen the planner chose for that moment."""
    if not spec.get("alt_screen"):
        return False
    spec.update(type="screen", screen=spec["alt_screen"], title=spec.get("alt_title", ""), fields=spec.get("alt_fields") or {},
                fallback=why)
    spec.pop("prompt", None)
    return True

def resolve(beats, assets_dir, image_provider=None, video_provider=None, log=print, screen_ctx=None):
    """Fill in 'src' for prompted beats. Returns (needed, notes).
    Pictures and clips are requested at the same time when the provider allows it (Higgsfield does), so a reel with
    several visuals waits about as long as the slowest one, not for all of them in a row.
    With screen_ctx, drawn screens are made too, and a picture that cannot be made falls back to its screen."""
    os.makedirs(assets_dir, exist_ok=True)
    needed, notes = [], []
    if screen_ctx is not None and image_provider is None:
        n = sum(1 for sp in beats if not sp.get("src") and "prompt" in sp and _to_screen(sp, "AI pictures are off", notes))
        if n:
            notes.append(f"AI pictures are not switched on, so {n} drawn screen(s) were used instead")
    todo, seen = [], set()
    for spec in beats:
        if spec.get("src") or "prompt" not in spec:
            continue
        k = (spec["type"], spec["prompt"].lower().strip())
        if k not in seen:                                  # the same prompt twice is made once
            seen.add(k); todo.append(spec)
    made = {}
    workers = max(1, int(os.environ.get("REELFORGE_GEN_PARALLEL", "4")))
    if todo and workers > 1 and getattr(image_provider, "parallel_ok", False):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, len(todo))) as ex:
            futs = {(sp["type"], sp["prompt"].lower().strip()): ex.submit(_make, sp, assets_dir, image_provider, video_provider, log)
                    for sp in todo}
            made = {k: f.result() for k, f in futs.items()}
    else:
        made = {(sp["type"], sp["prompt"].lower().strip()): _make(sp, assets_dir, image_provider, video_provider, log) for sp in todo}
    for r in made.values():
        notes += r[2]
    for spec in beats:
        if spec.get("src") or "prompt" not in spec:
            continue
        still, clip, _ = made[(spec["type"], spec["prompt"].lower().strip())]
        stem = key(spec)
        still_stem = hashlib.sha1(("image|" + spec["prompt"].lower().strip()).encode()).hexdigest()[:12]
        if spec["type"] == "video":
            if clip:
                spec["src"] = clip
                continue
            needed.append({"file": stem + ".mp4", "type": "video", "prompt": spec["prompt"]})
            if still:                                     # honest fallback: moving camera over the still
                spec.update(src=still, type="image", motion="push_in", fallback="still used in place of the video clip")
                notes.append(f"no video clip for \"{spec['prompt'][:50]}\": used its still image with a camera move")
                continue
        elif still:
            spec["src"] = still
            continue
        if screen_ctx is not None and _to_screen(spec, "the AI picture could not be made", notes):
            notes.append("an AI picture could not be made, so a drawn screen took its place (not charged)")
            continue
        needed.append({"file": still_stem + ".webp", "type": "image", "prompt": spec["prompt"] + STYLE_SUFFIX})
        notes.append(f"no asset yet for \"{spec['prompt'][:50]}\": beat left out of this render")
    if screen_ctx is not None:
        notes += render_screens(beats, assets_dir, screen_ctx, log)
    with open(os.path.join(assets_dir, "assets_needed.json"), "w") as f:
        json.dump(needed, f, indent=1, ensure_ascii=False)
    return needed, notes

def providers_from_env():
    """Generation is off unless switched on, so a render never spends money or hangs by surprise.
    REELFORGE_PROVIDER=higgsfield (paid, needs HF_API_KEY_ID / HF_API_KEY_SECRET) or huggingface (free, unreliable)."""
    name = os.environ.get("REELFORGE_PROVIDER", "").lower()
    if name == "higgsfield":
        from .higgsfield import Higgsfield
        h = Higgsfield()
        return h, h
    if name == "huggingface" or os.environ.get("REELFORGE_GENERATE") == "1":
        from .providers import HuggingFaceSpace, HuggingFaceVideoSpace
        return HuggingFaceSpace(), HuggingFaceVideoSpace()
    return None, None
