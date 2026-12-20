"""Sound effects synthesized in code, so the product ships with no third-party audio to license."""
import numpy as np

def pop(sr=48000, dur=0.09):
    t = np.arange(int(sr * dur)) / sr
    f = 900 * np.exp(-t * 14) + 320
    return (np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 38)).astype(np.float32)

def whoosh(sr=48000, dur=0.32, seed=7):
    n = int(sr * dur)
    noise = np.random.default_rng(seed).standard_normal(n)
    k = np.exp(-np.arange(64) / 9.0)
    lp = np.convolve(noise, k / k.sum(), mode="same")
    hp = noise - np.convolve(noise, np.ones(8) / 8, mode="same")
    t = np.linspace(0, 1, n)
    y = (lp * (1 - t) + 0.35 * hp * t) * np.sin(np.pi * t) ** 2
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)

def hit(sr=48000, dur=0.30):
    """A soft low thump with a short top: marks a deliberate punch-in without sounding like an alarm."""
    t = np.arange(int(sr * dur)) / sr
    f = 110 * np.exp(-t * 9) + 48
    body = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 11)
    top = np.random.default_rng(3).standard_normal(len(t)) * np.exp(-t * 90) * 0.25
    y = body + top
    return (y / (np.abs(y).max() + 1e-9)).astype(np.float32)

KIT = {"pop": pop, "whoosh": whoosh, "hit": hit}
