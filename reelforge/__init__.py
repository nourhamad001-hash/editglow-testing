"""EditGlow (package name reelforge): talking-head reel editing engine (own code; ffmpeg + numpy + Pillow + OpenCV)."""
__version__ = "0.1.0"
from . import config as _config
_config.capture()                                  # secrets leave the environment before any child program starts
