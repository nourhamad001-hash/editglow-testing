"""A soft music bed made on our server (no licence needed): warm chords that change every few seconds, and for the
livelier settings a light plucked pattern on top. It sits well under the voice and dips further while you speak.

calm    slow chords only
lively  chords and a light plucked pattern
max     chords, the plucked pattern and a soft pulse on the beat"""
import numpy as np

# four-chord loops (semitones from A3 = 220 Hz): minor and major moods, picked by the reel's seed
PROGRESSIONS = [
    [(0, 3, 7, 12), (-4, 0, 3, 8), (-9, -5, -2, 3), (-2, 2, 5, 10)],        # Am  F  C  G
    [(-9, -5, -2, 3), (-2, 2, 5, 10), (0, 3, 7, 12), (-4, 0, 3, 8)],        # C  G  Am  F
    [(0, 3, 7, 10), (-7, -3, 0, 5), (-4, 0, 3, 7), (-2, 2, 5, 9)],          # Am7 Dm Fmaj7 G6
]


def _hz(semi):
    return 220.0 * 2 ** (semi / 12.0)


def _tone(f, n, sr, phase=0.0, bright=0.35):
    """A warm tone: a few harmonics falling off fast (soft, no buzz)."""
    t = np.arange(n, dtype=np.float32) / sr
    out = np.zeros(n, np.float32)
    for h, amp in ((1, 1.0), (2, bright), (3, bright * 0.45), (4, bright * 0.18)):
        out += amp * np.sin(2 * np.pi * f * h * t + phase * h)
    return out


def bed(duration, sr=48000, energy="calm", seed=1, bpm=96):
    """Mono float32 music bed, peak about 0.5, `duration` seconds long."""
    n = int(round(duration * sr))
    if n <= 0:
        return np.zeros(0, np.float32)
    rng = np.random.default_rng(seed)
    prog = PROGRESSIONS[seed % len(PROGRESSIONS)]
    beat = 60.0 / bpm
    chord_len = beat * 8                                   # two bars per chord
    seg = int(chord_len * sr)
    xf = int(0.9 * sr)                                     # chords overlap and crossfade, so nothing jumps
    out = np.zeros(n + seg + xf, np.float32)
    k, pos = 0, 0
    while pos < n:
        ch = prog[k % len(prog)]
        L = seg + xf
        env = np.ones(L, np.float32)
        a = int(0.8 * sr)
        env[:a] = np.linspace(0, 1, a) ** 2
        env[-xf:] *= np.linspace(1, 0, xf) ** 2
        s = np.zeros(L, np.float32)
        for semi in ch:
            for det in (-0.06, 0.06):                      # two slightly detuned voices: a chorus-like warmth
                s += _tone(_hz(semi + det), L, sr, rng.uniform(0, 6.28), 0.30)
        s += 0.8 * _tone(_hz(ch[0] - 12), L, sr, 0.0, 0.1)  # the root an octave down
        trem = 1.0 + 0.08 * np.sin(2 * np.pi * 0.23 * np.arange(L) / sr + k)
        out[pos:pos + L] += s * env * trem
        if energy in ("lively", "max"):                    # a light plucked pattern, eighth notes
            step = int(beat / 2 * sr)
            notes = [ch[1] + 12, ch[2] + 12, ch[3] + 12, ch[2] + 12]
            dec = np.exp(-np.arange(int(0.45 * sr), dtype=np.float32) / (0.09 * sr))
            for j in range(16):
                i = pos + j * step
                if i >= len(out) - len(dec):
                    break
                pl = _tone(_hz(notes[j % 4]), len(dec), sr, 0.0, 0.5) * dec
                out[i:i + len(dec)] += 0.55 * pl * (1.0 if j % 2 == 0 else 0.7)
        if energy == "max":                                # a soft, low pulse on each beat
            kick_n = int(0.18 * sr)
            tk = np.arange(kick_n, dtype=np.float32) / sr
            kick = np.sin(2 * np.pi * (55 + 60 * np.exp(-tk * 30)) * tk) * np.exp(-tk * 22)
            for j in range(8):
                i = pos + int(j * beat * sr)
                if i + kick_n < len(out):
                    out[i:i + kick_n] += 1.4 * kick
        pos += seg
        k += 1
    out = out[:n]
    fade = min(n // 4, int(1.2 * sr))
    if fade > 0:
        out[:fade] *= np.linspace(0, 1, fade)
        out[-fade:] *= np.linspace(1, 0, fade)
    pk = float(np.max(np.abs(out))) or 1.0
    return (out / pk * 0.5).astype(np.float32)


def duck(music, voice, sr, under_db=-9.0, attack=0.04, release=0.35):
    """Lower the music while the voice is speaking (smooth, so it breathes rather than pumps)."""
    n = min(len(music), len(voice))
    if n == 0:
        return music
    hop = int(sr * 0.01)
    m = (n // hop) * hop
    env = np.sqrt(np.mean(voice[:m].reshape(-1, hop) ** 2, axis=1) + 1e-12)
    thr = max(1e-4, float(np.percentile(env, 60)) * 0.25)
    act = (env > thr).astype(np.float32)
    g = np.empty_like(act)
    cur, a_c, r_c = 0.0, 0.01 / attack, 0.01 / release
    for i, x in enumerate(act):
        cur = cur + (x - cur) * (a_c if x > cur else r_c)
        g[i] = cur
    gain = 1.0 - (1.0 - 10 ** (under_db / 20)) * np.clip(g, 0, 1)
    gain = np.repeat(gain, hop)
    if len(gain) < len(music):
        gain = np.concatenate([gain, np.full(len(music) - len(gain), gain[-1] if len(gain) else 1.0, np.float32)])
    return (music * gain[:len(music)]).astype(np.float32)
