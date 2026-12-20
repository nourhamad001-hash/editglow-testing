# Third-party components

All engine code in `reelforge/` was written for this project. Nothing was copied from the Claude
video skills; they informed the feature list and a few engineering rules only.

| Component | Use | License | Obligation |
|---|---|---|---|
| FFmpeg (system binary) | decode, encode, loudness | LGPL/GPL depending on build | call it as a separate program; do not statically link a GPL build into closed code; libx264 is GPL, check your build or use a licensed encoder |
| Parakeet TDT 0.6b v2 (NVIDIA) | English transcription | CC-BY-4.0 | credit NVIDIA in the product's notices |
| Whisper large-v3 (OpenAI) | Arabic and French transcription | MIT (code and weights) | keep notice |
| sherpa-onnx | model runtime | Apache-2.0 | keep notice |
| Poppins font | captions | SIL OFL 1.1 | ship `fonts/OFL-Poppins.txt` |
| Cairo font | Arabic captions and cards | SIL OFL 1.1 | ship `fonts/OFL-Cairo.txt` |
| IBM Plex Sans Arabic, IBM Plex Mono fonts | drawn finance and audit screens (`screens.py`) | SIL OFL 1.1 | ship `fonts/OFL-IBMPlexSansArabic.txt`, `fonts/OFL-IBMPlexMono.txt` |
| Bricolage Grotesque, Figtree fonts | web page (served from our own server, no Google Fonts call) | SIL OFL 1.1 | ship `reelforge/web/fonts/OFL-*.txt` |
| YuNet face detector (opencv_zoo, `reelforge/models/face_detection_yunet_2023mar.onnx`) | finding the speaker to frame the reel | MIT (opencv_zoo licence file, checked Oct 2026) | keep notice |
| OpenCV, NumPy, Pillow, FastAPI, Uvicorn | imaging, API | Apache-2.0 / BSD / HPND / MIT | keep notices |
| Tesseract + pytesseract | reading text in reference reels | Apache-2.0 | keep notice |
| yt-dlp | reference link intake | Unlicense | none; platform terms still apply to what is fetched |
| qrcode (PyPI) | renders the Connect Phone pairing link as a QR code image | BSD-3-Clause | keep notice |

Sound effects are synthesized in `reelforge/sfx.py`, so there is no audio library to license.

Outside services used at run time, under their own terms (not shipped code): Higgsfield (pictures and clips),
Anthropic (hook, b-roll planning, changes by prompt), Paddle (payments, Merchant of Record), the chosen email
provider, Google and Microsoft sign-in, DigitalOcean hosting.
License facts above should be re-checked by counsel before launch.
