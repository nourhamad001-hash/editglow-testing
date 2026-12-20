"""One-minute check of your Higgsfield key. SPENDS A SMALL AMOUNT: one image, and one 2-second clip with --video.
    set HF_API_KEY_ID=...   set HF_API_KEY_SECRET=...        (Windows; use export on Mac/Linux)
    python scripts/higgsfield_check.py [--video]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from reelforge.higgsfield import Higgsfield, HiggsfieldError
try:
    h = Higgsfield(budget=2)
    img = h.image("a tidy wooden desk with a laptop and a cup of coffee in warm morning light, vertical, photographic", "hf_check.png")
    print("image OK ->", img)
    if "--video" in sys.argv:
        print("clip OK ->", h.video("slow push in, steam rising from the cup", "hf_check.mp4", img, seconds=2))
except HiggsfieldError as e:
    print("FAILED:", e); sys.exit(1)
