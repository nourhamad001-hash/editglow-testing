"""ffmpeg/ffprobe helpers and audio envelope utilities."""
import json, os, subprocess, numpy as np

def ffmpeg_cmd(cmd):
    """Bound video codec/filter threads when configured for a small server."""
    raw = os.environ.get("REELFORGE_FFMPEG_THREADS", "").strip()
    if not raw or not cmd or os.path.basename(str(cmd[0])) not in ("ffmpeg", "ffmpeg.exe"):
        return cmd
    try:
        threads = str(max(1, min(int(raw), 8)))
    except ValueError:
        raise ValueError("REELFORGE_FFMPEG_THREADS must be an integer") from None
    if len(cmd) < 3 or (str(cmd[-1]).startswith("-") and cmd[-1] != "-"):
        return cmd
    # First -threads governs the input decoder; last governs the output encoder.
    return [cmd[0], "-threads", threads, "-filter_threads", threads,
            "-filter_complex_threads", threads, *cmd[1:-1], "-threads", threads, cmd[-1]]

def run(cmd, check=True):
    p = subprocess.run(ffmpeg_cmd(cmd), capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(map(str, cmd))[:300]}\n{p.stderr[-1500:]}")
    return p

VIDEO_BOXES = (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot")   # MP4 / MOV / 3GP family

def is_video_container(path):
    """True only for MP4/MOV/3GP (an ISO media box at byte 4) or Matroska/WebM (EBML header).
    Text files dressed as video (HLS playlists, ffconcat lists) and other containers are refused before any
    tool opens them, so a crafted upload cannot make ffmpeg read other files on the server."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
    except OSError:
        return False
    return len(head) >= 8 and (head[4:8] in VIDEO_BOXES or head[:4] == b"\x1a\x45\xdf\xa3")

def is_picture(path):
    """PNG, JPEG or WebP by their first bytes."""
    try:
        with open(path, "rb") as f:
            head = f.read(12)
    except OSError:
        return False
    return head[:8] == b"\x89PNG\r\n\x1a\n" or head[:3] == b"\xff\xd8\xff" or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")

def probe(path):
    p = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)])
    j = json.loads(p.stdout)
    v = next((s for s in j["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    if v is None:
        raise ValueError("no video stream found")
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if abs(rot) % 180 == 90:
        w, h = h, w
    def _q(r):
        try:
            n, d = str(r).split("/")
            return float(n) / float(d) if float(d) else 0.0
        except Exception:
            return 0.0
    avg, real = v.get("avg_frame_rate") or "", v.get("r_frame_rate") or ""
    rate = avg if _q(avg) > 0 else (real if _q(real) > 0 else "30/1")
    if _q(real) > 0 and abs(_q(real) - _q(rate)) / _q(rate) < 0.01:
        rate = real                                       # the clean nominal rate (30/1, 30000/1001) when it agrees
    fps = _q(rate)
    vdur = float(v.get("duration") or j["format"]["duration"])
    frames = int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else int(round(vdur * fps))
    return {"width": w, "height": h, "fps": fps, "fps_str": rate, "frames": frames, "video_duration": vdur,
            "duration": float(j["format"]["duration"]), "has_audio": a is not None}

def load_audio(path, sr=48000, af=None):
    """Decode to mono float32 at sr. af: an ffmpeg audio filter chain applied on the way (voice clean-up)."""
    p = subprocess.run(ffmpeg_cmd(["ffmpeg", "-v", "error", "-i", str(path), "-vn"] + (["-af", af] if af else []) +
                       ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]), capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[-800:])
    return np.frombuffer(p.stdout, dtype=np.float32).copy()

def rms_db(x, sr, hop=0.01, win=0.02):
    """RMS envelope in dBFS, one value per hop."""
    h, w = int(sr * hop), int(sr * win)
    n = max(1, (len(x) - w) // h + 1)
    # Bound temporary sample/index matrices for long recordings. Previously
    # a ten-minute recording allocated all sliding windows at once.
    result = None
    offsets = np.arange(w)[None, :]
    for start in range(0, n, 1024):
        end = min(n, start + 1024)
        idx = np.arange(start, end)[:, None] * h + offsets
        idx = np.clip(idx, 0, len(x) - 1)
        r = np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-12)
        values = 20 * np.log10(r + 1e-9)
        if result is None:
            result = np.empty(n, dtype=values.dtype)
        result[start:end] = values
    return result

def loudness(path):
    """Integrated LUFS and true peak via ffmpeg ebur128."""
    p = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af", "ebur128=peak=true",
             "-f", "null", "-"], check=False)
    tail = p.stderr[p.stderr.rfind("Summary:"):]
    out = {"lufs": None, "true_peak": None}
    for line in tail.splitlines():
        s = line.strip()
        if s.startswith("I:"):
            out["lufs"] = float(s.split()[1])
        if s.startswith("Peak:"):
            out["true_peak"] = float(s.split()[1])
    return out
