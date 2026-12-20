"""Split Screen / Contrast: two clips stacked top and bottom into one format, your own choice of music
under them (the same music system used elsewhere: your own track or the server-made bed, a starting
point, fades, ducking), an optional line of text, rendered to one MP4.

This is its own two-clip format -- independent of the per-visual "split" layout already used elsewhere
in a hand-edited reel, which places one visual over the top half of the base recording. Nothing here
touches that code path.

No looping: the usable length is whichever of the two clips runs out first. That is a documented scope
choice for this version, not an oversight -- looping a shorter clip to match a longer one is a real
feature that could be added later, but isn't here."""
import os, shutil, subprocess, tempfile
import numpy as np
from PIL import Image

from . import media, render

W, H = 1080, 1920
HALF = H // 2
SPLIT_MAX_PAIRS = 6                      # an explicit, validated ceiling on how many clip-pairs one sequence can hold
MAX_CROP_ZOOM = 3.0                      # how far a per-clip crop may zoom in past the default cover-fit


def clip_duration(path):
    return float(media.probe(path).get("duration") or 0.0)


def clamp_duration(top_path, bottom_path, requested):
    cap = min(clip_duration(top_path), clip_duration(bottom_path))
    if cap <= 0:
        raise ValueError("Could not read a duration from one of these clips.")
    return max(0.5, min(float(requested) if requested else cap, cap))


def _text_png(text, path):
    text = (text or "").strip()
    if not text:
        return None
    fnt = render.text_font("Poppins-Bold", 0.038 * H, text)
    ws = text.split()[:24]
    lines_idx = render.wrap(ws, fnt, W * 0.86)
    lines = [[(ws[i], "#FFFFFF") for i in ln] for ln in lines_idx]
    arr = render.text_image(lines, fnt, box="#111111", pad=(int(H * 0.026), int(H * 0.015)), radius=int(H * 0.026), box_alpha=0.86)
    img = Image.fromarray(arr[..., [2, 1, 0, 3]], "RGBA")
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    canvas.paste(img, ((W - img.width) // 2, int(H * 0.88) - img.height), img)
    canvas.save(path, "PNG")
    return path


def render_video(top_path, bottom_path, swap, text, music, duration, out_path, sr=48000):
    """top_path/bottom_path: real, already ownership-checked file paths. swap: true draws bottom_path on
    top and vice versa. music: a style-shaped dict, e.g. {"music": {...}, "energy": "calm"} -- the same
    fields the Editor's music controls write, run through the exact same mixing code (render.apply_music)
    reels use, so a track behaves identically here and there. Returns out_path."""
    if swap:
        top_path, bottom_path = bottom_path, top_path
    duration = clamp_duration(top_path, bottom_path, duration)
    tmp = tempfile.mkdtemp(prefix="rf_split_")
    try:
        n = int(round(duration * sr))
        v = np.zeros(n, np.float32)                        # no voice in this format: music sits at its own level
        mix = render.apply_music(v.copy(), v, sr, music.get("music") or {}, music.get("energy") or "calm")
        tgt = float((music.get("audio") or {}).get("target_lufs", -14.0))
        mix = render.master(mix, sr, tgt, os.path.join(tmp, "measure.wav"))
        audio_wav = os.path.join(tmp, "audio.wav")
        import soundfile as sf
        sf.write(audio_wav, mix, sr)

        text_png = _text_png(text, os.path.join(tmp, "text.png"))
        inputs = ["-i", top_path, "-i", bottom_path, "-i", audio_wav]
        filt = (f"[0:v]scale={W}:{HALF}:force_original_aspect_ratio=increase,crop={W}:{HALF},setsar=1[t];"
               f"[1:v]scale={W}:{HALF}:force_original_aspect_ratio=increase,crop={W}:{HALF},setsar=1[b];"
               "[t][b]vstack=inputs=2[v0]")
        vout = "[v0]"
        if text_png:
            inputs += ["-i", text_png]
            filt += ";[v0][3:v]overlay=0:0[v1]"
            vout = "[v1]"
        cmd = (["ffmpeg", "-v", "error", "-y"] + inputs + ["-filter_complex", filt, "-map", vout, "-map", "2:a",
               "-t", f"{duration:.3f}", "-r", "30", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset",
               render.PRESET, "-c:a", "aac", "-b:a", "160k", "-shortest", out_path])
        subprocess.run(cmd, check=True, timeout=180)
    finally:
        for name in ("measure.wav", "audio.wav", "text.png"):
            p = os.path.join(tmp, name)
            if os.path.exists(p):
                os.remove(p)
        os.rmdir(tmp)
    return out_path


def clamp_crop(crop):
    """A per-clip crop is {'cx','cy','zoom'}: cx/cy are the pan centre as a 0-1 fraction of the clip
    (0.5, 0.5 is the plain centre crop render_video has always used), zoom is how far in past the
    default cover-fit to go (1.0 is that same default, unchanged). Defaults and clamping live here so
    every caller (the API validating a save, and this module rendering it) agrees on the same bounds."""
    crop = crop if isinstance(crop, dict) else {}
    def f(key, lo, hi, default):
        try:
            v = float(crop.get(key, default))
        except (TypeError, ValueError):
            v = default
        return min(max(v, lo), hi)
    return {"cx": f("cx", 0.0, 1.0, 0.5), "cy": f("cy", 0.0, 1.0, 0.5), "zoom": f("zoom", 1.0, MAX_CROP_ZOOM, 1.0)}


def _crop_filter(label_in, label_out, crop):
    """scale-to-cover (exactly render_video's own default), an optional further zoom, then a crop whose
    pan position is the clip's own crop setting -- with zoom=1.0, cx=cy=0.5 (the defaults) this reduces
    to exactly the same plain centre crop render_video has always produced, so a pair with no crop set
    looks identical to the original single-pair format."""
    c = clamp_crop(crop)
    return (f"[{label_in}]scale={W}:{HALF}:force_original_aspect_ratio=increase,"
           f"scale=trunc(iw*{c['zoom']}/2)*2:trunc(ih*{c['zoom']}/2)*2,"
           f"crop={W}:{HALF}:x='(in_w-{W})*{c['cx']}':y='(in_h-{HALF})*{c['cy']}',setsar=1[{label_out}]")


def render_pairs(pairs, text, music, out_path, sr=48000):
    """The multi-pair sequence renderer: Add Pair / Remove Pair / reordering in the API all operate on
    a list of pairs like this one, each independently cropped and independently timed. Music and text
    are sequence-wide, exactly as in the original single-pair format (render_video above, which this
    function does not touch or depend on) -- that format is simply the one-pair case of this one, just
    kept on its own original, unmodified, already-tested code path for zero regression risk.

    pairs: a non-empty list of dicts, each {'top_path', 'bottom_path', 'swap', 'duration', 'crop_top',
    'crop_bottom'} -- paths already resolved and ownership-checked by the caller, same as render_video's
    top_path/bottom_path. Returns out_path."""
    if not pairs:
        raise ValueError("No clip pairs to render.")
    if len(pairs) > SPLIT_MAX_PAIRS:
        raise ValueError(f"Too many pairs in one Split Screen (max {SPLIT_MAX_PAIRS}).")
    tmp = tempfile.mkdtemp(prefix="rf_split_seq_")
    try:
        seg_paths, total = [], 0.0
        for i, pr in enumerate(pairs):
            top_path, bottom_path = pr["top_path"], pr["bottom_path"]
            crop_top, crop_bottom = pr.get("crop_top"), pr.get("crop_bottom")
            if pr.get("swap"):
                top_path, bottom_path = bottom_path, top_path
                crop_top, crop_bottom = crop_bottom, crop_top
            dur = min(clamp_duration(top_path, bottom_path, pr.get("duration")), 30.0)
            seg = os.path.join(tmp, f"seg{i}.mp4")
            filt = _crop_filter("0:v", "t", crop_top) + ";" + _crop_filter("1:v", "b", crop_bottom) + ";[t][b]vstack=inputs=2[v0]"
            cmd = ["ffmpeg", "-v", "error", "-y", "-i", top_path, "-i", bottom_path, "-filter_complex", filt,
                  "-map", "[v0]", "-t", f"{dur:.3f}", "-r", "30", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                  "-preset", render.PRESET, "-an", seg]
            subprocess.run(cmd, check=True, timeout=180)
            seg_paths.append(seg)
            total += dur

        concat_list = os.path.join(tmp, "concat.txt")
        with open(concat_list, "w") as f:
            for sp in seg_paths:
                f.write(f"file '{sp}'\n")
        silent_full = os.path.join(tmp, "silent.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", concat_list,
                       "-c", "copy", silent_full], check=True, timeout=180)

        n = int(round(total * sr))
        v = np.zeros(n, np.float32)
        mix = render.apply_music(v.copy(), v, sr, music.get("music") or {}, music.get("energy") or "calm")
        tgt = float((music.get("audio") or {}).get("target_lufs", -14.0))
        mix = render.master(mix, sr, tgt, os.path.join(tmp, "measure.wav"))
        audio_wav = os.path.join(tmp, "audio.wav")
        import soundfile as sf
        sf.write(audio_wav, mix, sr)

        text_png = _text_png(text, os.path.join(tmp, "text.png"))
        inputs = ["-i", silent_full, "-i", audio_wav]
        maps = ["-map", "0:v"]
        filt2 = None
        if text_png:
            inputs += ["-i", text_png]
            filt2 = "[0:v][2:v]overlay=0:0[v1]"
            maps = ["-map", "[v1]"]
        cmd2 = ["ffmpeg", "-v", "error", "-y"] + inputs
        if filt2:
            cmd2 += ["-filter_complex", filt2]
        cmd2 += maps + ["-map", "1:a", "-t", f"{total:.3f}", "-r", "30", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                "-preset", render.PRESET, "-c:a", "aac", "-b:a", "160k", "-shortest", out_path]
        subprocess.run(cmd2, check=True, timeout=180)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out_path
