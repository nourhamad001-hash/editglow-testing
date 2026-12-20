"""Check the Groq key for fast speech to text. Costs a fraction of a cent (Groq bills at least 10 seconds).
    python scripts/speech_check.py                 # a 3-second test tone: checks the key and the connection
    python scripts/speech_check.py some_video.mp4  # a real recording: prints the language and the first words"""
import os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reelforge import cloud_asr

if not cloud_asr.available():
    print("FAILED: GROQ_API_KEY is not set in deploy/secrets.env (or REELFORGE_CLOUD_ASR=0)"); sys.exit(1)
path = sys.argv[1] if len(sys.argv) > 1 else None
with tempfile.TemporaryDirectory() as tmp:
    if not path:
        path = os.path.join(tmp, "tone.wav")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", path], check=True)
    try:
        r = cloud_asr.transcribe(path)
    except cloud_asr.CloudASRError as e:
        print("FAILED:", e, "(HTTP 401 means the key is wrong)"); sys.exit(1)
print("speech OK", "| language:", r["language"] or "none", "| words:", " ".join(w["w"] for w in r["words"][:12]) or "(none, as expected for a tone)")
