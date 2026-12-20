"""Optional face tracking (OpenCV YuNet). Used to reframe to 9:16 around the speaker and to keep
captions off the face. If the model file is absent the engine falls back to a centre crop.

detect()'s return/error contract is explicit and deliberate, because callers (filming.check_clip, in
particular) must not confuse "we could not run the detector" with "we ran it and there is no usable
face" -- those mean very different things to someone filming a clip, and blaming the user's framing
for a missing model file or a broken OpenCV install is wrong and unhelpful:
  - detector unavailable, or detection itself failed        -> raises FaceDetectionUnavailable
  - detector ran cleanly, but found no usable face in enough of the sampled frames -> returns None
  - detector ran cleanly and found a face                   -> returns the face box dict
"""
from .media import ffmpeg_cmd
import os, subprocess, numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get("REELFORGE_FACE_MODEL") or next(
    (p for p in (os.path.join(_HERE, "models", "face_detection_yunet_2023mar.onnx"),            # shipped with the code
                 os.path.join(os.path.dirname(_HERE), "models", "face_detection_yunet_2023mar.onnx")) if os.path.exists(p)),
    os.path.join(_HERE, "models", "face_detection_yunet_2023mar.onnx"))

class FaceDetectionUnavailable(Exception):
    """The detector could not be run at all (model missing, OpenCV/backend failure, every sampled
    frame's detection call raised, or not a single frame could even be decoded to look at) -- this
    says nothing about whether a face is actually present, so it must never be read as "no face"."""

def detect(path, duration, samples=8):
    """Median face box as fractions of the source frame: {cx, cy, w, h}, or None if the detector ran
    cleanly but didn't find a usable face in enough of the sampled frames. Raises
    FaceDetectionUnavailable if the detector itself could not be run or kept failing."""
    if not os.path.exists(MODEL):
        raise FaceDetectionUnavailable(f"face model file is not installed at {MODEL}")
    try:
        import cv2
    except Exception as e:
        raise FaceDetectionUnavailable(f"OpenCV is not available: {type(e).__name__}: {e}") from e
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)    # the detector's backend notices are noise
    except Exception:
        pass

    boxes, det, decoded, detect_errors = [], None, 0, 0
    for i in range(samples):
        t = duration * (i + 0.5) / samples
        p = subprocess.run(ffmpeg_cmd(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1",
                            "-vf", "scale=480:-2", "-f", "image2pipe", "-vcodec", "png", "-"]), capture_output=True)
        img = cv2.imdecode(np.frombuffer(p.stdout, np.uint8), cv2.IMREAD_COLOR) if p.stdout else None
        if img is None:
            continue                                        # this one sample didn't decode; others may still work
        decoded += 1
        h, w = img.shape[:2]
        try:
            if det is None:
                det = cv2.FaceDetectorYN.create(MODEL, "", (w, h), 0.7)
            det.setInputSize((w, h))
            _, faces = det.detect(img)
        except Exception:
            detect_errors += 1                              # the detector choked on this one frame; keep going
            continue
        if faces is not None and len(faces):
            f = max(faces, key=lambda f: f[2] * f[3])
            boxes.append([(f[0] + f[2] / 2) / w, (f[1] + f[3] / 2) / h, f[2] / w, f[3] / h])

    if decoded == 0:
        raise FaceDetectionUnavailable("could not decode a single sampled frame to run the detector on")
    if detect_errors and detect_errors == decoded:
        raise FaceDetectionUnavailable("the detector raised an error on every decodable frame")
    if len(boxes) < max(2, samples // 3):
        return None                                         # ran cleanly; just no usable face often enough
    m = np.median(np.array(boxes), axis=0)
    return {"cx": float(m[0]), "cy": float(m[1]), "w": float(m[2]), "h": float(m[3])}
