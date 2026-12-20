"""Build a single MP4 from the accepted recordings in filming-plan order."""
import json
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile

from fastapi import HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

log = logging.getLogger(__name__)


def accepted_clips(session):
    indices = getattr(session, "export_step_indices", None)
    if indices is None:
        if not session.steps_runtime or not all(step.completed for step in session.steps_runtime):
            raise HTTPException(409, "Finish every shot before sending the video to EditGlow.")
        indices = list(range(len(session.steps_runtime)))
    elif (not indices or indices != sorted(set(indices)) or any(
            not isinstance(i, int) or i < 0 or i >= len(session.steps_runtime)
            or not session.steps_runtime[i].completed for i in indices)):
        raise HTTPException(409, "There are no completed recorded shots to save yet.")

    folder = Path(session.clips_dir)
    names = list(folder.iterdir())
    clips = []
    for index in indices:
        attempt = session.accepted_attempts.get(str(index))
        if attempt is None:
            raise HTTPException(409, f"Shot {index + 1} has no confirmed recording for this export.")
        prefix = f"step{index:02d}_attempt{attempt}_"
        matches = [
            path for path in names if path.name.startswith(prefix)
            and path.is_file() and not path.name.endswith(".part")
        ]
        if len(matches) != 1:
            raise HTTPException(409, f"Shot {index + 1}'s accepted recording is missing or ambiguous.")
        clips.append(matches[0])
    return clips


def _run(command):
    return subprocess.run(command, check=True, capture_output=True, timeout=240).stdout


def _streams(path):
    return json.loads(_run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]))["streams"]


def _canvas(stream):
    rotation = next((side["rotation"] for side in stream.get("side_data_list", []) if "rotation" in side), 0)
    width, height = stream["width"], stream["height"]
    if abs(rotation) % 180 == 90:
        width, height = height, width
    scale = min(1, 1280 / max(width, height))
    return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


def export_guided_video(session):
    clips = accepted_clips(session)
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise HTTPException(503, "FFmpeg and ffprobe must be available to the Filming Assistant server.")

    folder = Path(tempfile.mkdtemp(prefix="guided-shoot-"))
    try:
        for index, source in enumerate(clips):
            streams = _streams(source)
            if index == 0:
                width, height = _canvas(next(s for s in streams if s["codec_type"] == "video"))
            command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2",
                       "-filter_threads", "2", "-i", str(source)]
            has_audio = any(s["codec_type"] == "audio" for s in streams)
            if not has_audio:
                command += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
            _run(command + [
                "-map", "0:v:0", "-map", "0:a:0" if has_audio else "1:a:0",
                "-vf", f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
                       f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30",
                "-af", "apad", "-shortest", "-c:v", "libx264", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-threads", "2", "-c:a", "aac", "-ar", "48000", "-ac", "2",
                str(folder / f"{index}.mp4"),
            ])
        playlist = folder / "clips.txt"
        playlist.write_text("".join(f"file '{index}.mp4'\n" for index in range(len(clips))), encoding="ascii")
        output = folder / "guided-shoot.mp4"
        _run(["ffmpeg", "-nostdin", "-v", "error", "-f", "concat", "-i", str(playlist),
              "-c", "copy", "-movflags", "+faststart", str(output)])
        return FileResponse(output, media_type="video/mp4", filename=output.name,
                            background=BackgroundTask(shutil.rmtree, folder, ignore_errors=True))
    except (OSError, ValueError, KeyError, StopIteration, subprocess.SubprocessError):
        shutil.rmtree(folder, ignore_errors=True)
        log.exception("Could not merge accepted shots for session %s", session.id)
        raise HTTPException(422, "The accepted recordings could not be merged. Check that each recording plays.")
