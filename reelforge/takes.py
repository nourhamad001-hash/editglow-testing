"""Find the parts of a recording that should not reach the reel.

Covers what a human editor removes before anything else:
- retakes: a line said again, where the speaker kept the last take
- false starts: a sentence begun, dropped, then restarted
- cut-off words and stutters
- hesitation sounds
- speech the transcript left out (often a dropped retake or a stumble)
- set-up talk at the start and the end ("ok", "yalla", reaching for the phone)

Works for Arabic, French and English. Text rules read the transcript; an
acoustic check compares the sound of neighbouring phrases, so a retake is
still caught when the speech model wrote it only once.

Everything here is plain numpy, so it adds no dependency to the server image.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field, asdict

import numpy as np


# ---------------------------------------------------------------- data

@dataclass
class Cut:
    start: float
    end: float
    reason: str          # retake | false_start | cutoff | stutter | filler | unworded | setup_head | setup_tail | shot
    i0: int = -1         # first word removed (inclusive), -1 when no word
    i1: int = -1         # last word removed + 1
    detail: str = ""
    confidence: float = 1.0

    def dict(self):
        return asdict(self)


@dataclass
class CleanupPlan:
    cuts: list = field(default_factory=list)       # list[Cut]
    drop_words: set = field(default_factory=set)   # word indices to remove
    head: float = 0.0                               # keep from here (source seconds)
    tail: float | None = None                       # keep until here
    notes: list = field(default_factory=list)       # plain sentences for the reel notes
    stats: dict = field(default_factory=dict)

    def removed_ranges(self):
        """Merged source-time ranges to remove, including the head and tail."""
        rs = [(c.start, c.end) for c in self.cuts if c.end > c.start]
        return merge_ranges(rs)


def _w(w):
    """Read a word from whatever shape the engine uses."""
    if isinstance(w, dict):
        t = w.get("w", w.get("word", w.get("text", "")))
        s = w.get("start", w.get("s", 0.0))
        e = w.get("end", w.get("e", s))
        p = w.get("prob", w.get("probability", w.get("p", 1.0)))
    else:
        t, s, e = w.text, w.start, w.end
        p = getattr(w, "prob", 1.0)
    return str(t or ""), float(s), float(e), float(p if p is not None else 1.0)


def merge_ranges(rs, gap=0.0):
    rs = sorted((float(a), float(b)) for a, b in rs if b > a)
    out = []
    for a, b in rs:
        if out and a <= out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# ---------------------------------------------------------------- text

_AR_MARKS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_AR_MAP = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي",
    "ک": "ك", "ی": "ي", "گ": "ك",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4", "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4", "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
})
_NONWORD = re.compile(r"[\W_]+", re.UNICODE)


def norm(text: str) -> str:
    """Spelling-tolerant form of one word: no marks, one alef, no punctuation, lower case."""
    t = unicodedata.normalize("NFKC", text or "")
    t = _AR_MARKS.sub("", t).translate(_AR_MAP).lower()
    t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))
    return _NONWORD.sub("", t)


def _strip_clitic(t: str) -> str:
    # Arabic "and"/"so" glued to the next word: والفواتير ~ الفواتير
    if len(t) > 3 and t[0] in "وف" and _is_arabic(t):
        return t[1:]
    return t


def _is_arabic(t: str) -> bool:
    return any("؀" <= c <= "ۿ" for c in t)


def tok_sim(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b or _strip_clitic(a) == _strip_clitic(b):
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def tok_match(a: str, b: str) -> bool:
    if not a or not b:
        return False
    s = tok_sim(a, b)
    if len(a) <= 3 or len(b) <= 3:
        return s >= 0.99 or (_strip_clitic(a) == _strip_clitic(b))
    return s >= 0.8


def is_cutoff_of(a: str, b: str) -> bool:
    """a looks like an unfinished b ("الم" -> "المراجعة", "invo" -> "invoices")."""
    if not a or not b or len(a) >= len(b):
        return False
    a2, b2 = _strip_clitic(a), _strip_clitic(b)
    return (b.startswith(a) or b2.startswith(a2)) and len(a) >= 2


# Hesitation sounds. Kept narrow on purpose: in Lebanese "اه" and "ايه" mean
# "yes", so they only count as a hesitation when long and on their own.
FILLERS = {
    "um", "umm", "ummm", "uh", "uhh", "uhm", "er", "erm", "ehm", "hmm", "hm", "mm", "mmm", "mhm",
    "euh", "euhh", "heu", "heuu", "bah",
    "اا", "ااا", "اااا", "امم", "اممم", "مم", "ممم", "مممم", "ايم", "اهه", "اههه",
}
SOFT_FILLERS = {"اه", "ah", "eh", "ايه", "ee", "aa"}   # only when long (>= 0.45 s) and between pauses

# Words that are naturally doubled for emphasis; never treat "x x" as a stutter.
EMPHASIS_DOUBLES = {
    "كتير", "شوي", "خطوه", "واحد", "بس", "لا", "اه", "ايه", "يلا", "ما", "منيح", "عنجد", "كمان",
    "very", "really", "so", "no", "yes", "step", "one", "bye", "beaucoup", "tres", "non", "oui",
    "petit", "pas",
}
FUNCTION_WORDS = {
    # Arabic / Lebanese
    "من", "في", "فيه", "على", "عل", "ع", "عن", "الى", "لل", "ال", "و", "انو", "انه", "ان", "اللي", "يللي",
    "هيدا", "هيدي", "هيدول", "هاي", "هو", "هي", "نحنا", "انا", "انت", "انتو", "هني", "بدي", "بدنا",
    "مع", "كل", "شي", "يعني", "لما", "اذا", "حتى", "كان", "كانت", "رح", "عم",
    # English
    "the", "a", "an", "to", "of", "and", "in", "on", "for", "is", "it", "that", "this", "we", "i", "you",
    "so", "but", "if", "with", "my", "our", "your",
    # French
    "le", "la", "les", "un", "une", "de", "des", "du", "et", "que", "qui", "en", "pour", "je", "on",
    "nous", "vous", "il", "elle", "ce", "cest", "est", "a", "au", "aux", "dans", "sur", "mais",
}
# Things people say to the camera before or after the real take.
SETUP_WORDS = {
    "ok", "okay", "okey", "alright", "right", "ready", "go", "cut", "stop", "again", "one", "more",
    "yalla", "tamam", "khalas", "bas",
    "اوكي", "اوك", "تمام", "يلا", "خلص", "خلصنا", "طيب", "بس", "منعيد", "عيد", "كمان", "مره", "واحد",
    "jy", "vais", "cest", "bon", "voila", "daccord", "allez", "encore",
}


def is_filler(raw: str, t: str, dur: float) -> bool:
    if not t:
        return True       # pure punctuation / ellipsis
    if t in FILLERS:
        return True
    if re.fullmatch(r"(a{2,}|e{2,}|m{2,}|h+m+|ا{2,}|م{2,}|ا+م+|ه+م+)", t):
        return True
    return False


# ---------------------------------------------------------------- text rules

def _content_index(toks, durs, raws):
    """Indices of words that are not hesitation sounds."""
    return [i for i, t in enumerate(toks) if not is_filler(raws[i], t, durs[i])]


def find_text_cuts(words, max_back_words=28, max_back_sec=18.0):
    """Retakes, false starts, stutters, cut-off words and hesitation sounds, from the transcript."""
    W = [_w(w) for w in words]
    n = len(W)
    if n == 0:
        return []
    raws = [x[0] for x in W]
    toks = [norm(x[0]) for x in W]
    st = [x[1] for x in W]
    en = [x[2] for x in W]
    pr = [x[3] for x in W]
    durs = [max(0.0, en[i] - st[i]) for i in range(n)]
    cuts: list[Cut] = []

    def gap_after(i):
        return (st[i + 1] - en[i]) if i + 1 < n else 9.0

    def gap_before(i):
        return (st[i] - en[i - 1]) if i > 0 else 9.0

    # 1) hesitation sounds
    for i in range(n):
        t = toks[i]
        if is_filler(raws[i], t, durs[i]):
            cuts.append(Cut(st[i], en[i], "filler", i, i + 1, raws[i].strip() or "…"))
        elif t in SOFT_FILLERS and durs[i] >= 0.45 and gap_before(i) >= 0.2 and gap_after(i) >= 0.2:
            cuts.append(Cut(st[i], en[i], "filler", i, i + 1, raws[i].strip(), 0.7))

    content = _content_index(toks, durs, raws)
    pos = {i: k for k, i in enumerate(content)}
    m = len(content)

    # 2) retakes and false starts: a stretch A followed by B that starts the same way
    best_for_j = {}
    for kj in range(1, m):
        j = content[kj]
        for ki in range(kj - 1, max(-1, kj - 1 - max_back_words), -1):
            i = content[ki]
            if st[j] - st[i] > max_back_sec:
                break
            A = content[ki:kj]
            B = content[kj:kj + len(A) + 1]
            if len(B) < len(A):
                continue
            la = len(A)
            full = all(tok_match(toks[A[k]], toks[B[k]]) for k in range(la))
            last_cut = (la >= 1 and all(tok_match(toks[A[k]], toks[B[k]]) for k in range(la - 1))
                        and is_cutoff_of(toks[A[-1]], toks[B[la - 1]]))
            changed_last = False
            if not (full or last_cut) and la >= 3:
                # "we need to che- / we need to verify": same opening, last word dropped short
                if all(tok_match(toks[A[k]], toks[B[k]]) for k in range(la - 1)):
                    a_last = A[-1]
                    if (durs[a_last] < 0.3 or pr[a_last] < 0.35 or raws[a_last].rstrip().endswith(("-", "—", "…", "..."))) \
                            and (st[j] - en[A[-1]]) >= 0.35:
                        changed_last = True
            if not (full or last_cut or changed_last):
                continue
            pause = st[j] - en[A[-1]]
            restart_signal = pause >= 0.15 or last_cut or any(
                is_filler(raws[x], toks[x], durs[x]) for x in range(A[-1] + 1, j))
            if not restart_signal:
                continue
            ends_sentence = raws[A[-1]].rstrip().endswith((".", "!", "?", "؟", "。"))
            if la <= 2 and ends_sentence and not last_cut:
                continue                                   # "...three steps. / Step one": a new sentence, not a restart
            if la <= 2 and not last_cut and not all(toks[A[k]] == toks[B[k]] or _strip_clitic(toks[A[k]]) == _strip_clitic(toks[B[k]])
                                                     for k in range(la)):
                continue                                   # short repeats must be the very same words
            if la == 1:
                t = toks[A[0]]
                if t in EMPHASIS_DOUBLES and not last_cut:
                    continue
                if not last_cut and pause > 1.2:
                    continue
                if not last_cut and not (len(t) >= 3 and pause >= 0.25) and not (t in FUNCTION_WORDS and pause < 0.8):
                    continue
            # keep the longest abandoned stretch for this restart point
            prev = best_for_j.get(j)
            if prev is None or la > prev[1]:
                kind = "retake" if full and la >= 3 else ("stutter" if la == 1 and not last_cut else "false_start")
                if last_cut and la == 1:
                    kind = "cutoff"
                conf = 0.95 if (full and la >= 2) or last_cut else 0.75
                best_for_j[j] = (i, la, kind, conf)

    for j, (i, la, kind, conf) in best_for_j.items():
        a_end = content[pos[i] + la - 1]
        cut_end = st[j]                         # everything up to the new take, fillers included
        cut_start = st[i]
        detail = " ".join(raws[x].strip() for x in range(i, a_end + 1))
        cuts.append(Cut(cut_start, cut_end, kind, i, j, detail, conf))

    # 3) cut-off words that the restart rule did not cover ("الم- المراجعة" when the
    #    next word is not the same take, or a dangling "invo-")
    for k in range(m - 1):
        i, nx = content[k], content[k + 1]
        if raws[i].rstrip().endswith(("-", "—")) or is_cutoff_of(toks[i], toks[nx]):
            if not any(c.i0 <= i < c.i1 for c in cuts):
                cuts.append(Cut(st[i], st[nx], "cutoff", i, nx, raws[i].strip(), 0.85))

    return _resolve(cuts)


def _resolve(cuts):
    """Merge overlapping cuts; the earliest start and the latest end win."""
    cuts = sorted(cuts, key=lambda c: (c.start, -c.end))
    out: list[Cut] = []
    for c in cuts:
        if out and c.start < out[-1].end - 1e-6:
            p = out[-1]
            if c.end > p.end:
                p.end = c.end
                p.i1 = max(p.i1, c.i1)
            if c.reason in ("retake", "false_start") and p.reason not in ("retake", "false_start"):
                p.reason = c.reason
            p.detail = (p.detail + " | " + c.detail).strip(" |")[:200]
            p.confidence = max(p.confidence, c.confidence)
        else:
            out.append(Cut(**asdict(c)))
    return out


# ---------------------------------------------------------------- sound

def speech_frames(audio: np.ndarray, sr: int, hop=0.02):
    """Per-frame speech flag from loudness, with a threshold set by this recording."""
    a = audio.astype(np.float32)
    if a.ndim > 1:
        a = a.mean(axis=1)
    h = max(1, int(sr * hop))
    nf = len(a) // h
    if nf < 3:
        return np.zeros(0, bool), np.zeros(0), hop
    fr = a[: nf * h].reshape(nf, h)
    rms = np.sqrt((fr ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    floor = np.percentile(db, 10)
    top = np.percentile(db, 95)
    thr = floor + max(9.0, 0.38 * (top - floor))
    sp = db > thr
    # smooth: fill 1-2 frame holes, drop 1-frame blips
    k = 3
    pad = np.pad(sp.astype(int), (k // 2, k // 2), mode="edge")
    sp = np.convolve(pad, np.ones(k, int), "valid") >= 2
    return sp, db, hop


def islands(flags, hop, min_len=0.12, merge_gap=0.15):
    out = []
    i, n = 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j < n and flags[j]:
                j += 1
            out.append([i * hop, j * hop])
            i = j
        else:
            i += 1
    merged = []
    for a, b in out:
        if merged and a - merged[-1][1] < merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= min_len]


def find_unworded(words, audio, sr, min_dur=0.25, pad=0.12):
    """Bursts of speech the transcript has no words for, isolated by silence on both sides.
    Usually a stumble, a hesitation or a dropped retake."""
    W = [_w(w) for w in words]
    if not W:
        return [], 0.0
    sp, _, hop = speech_frames(audio, sr)
    isl = islands(sp, hop)
    spans = [(s - pad, e + pad) for _, s, e, _ in W]
    first, last = W[0][1], W[-1][2]
    out = []
    total_speech = sum(b - a for a, b in isl) or 1.0
    for a, b in isl:
        if b - a < min_dur:
            continue
        if b <= first - 0.05 or a >= last + 0.05:
            continue          # before the first word / after the last: set-up, handled elsewhere
        if any(not (b <= s or a >= e) for s, e in spans):
            continue
        out.append(Cut(a, b, "unworded", -1, -1, f"{b - a:.2f}s of speech with no words", 0.7))
    share = sum(c.end - c.start for c in out) / total_speech
    return out, share


# --- acoustic repeat check (same speaker, same mic: a retake sounds like its new take)

def _mel_fb(sr, n_fft, n_mels=26, fmin=60, fmax=None):
    fmax = fmax or sr / 2
    def hz2mel(f): return 2595 * np.log10(1 + f / 700.0)
    def mel2hz(m): return 700 * (10 ** (m / 2595.0) - 1)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            if c > l:
                fb[m - 1, k] = (k - l) / (c - l)
        for k in range(c, r):
            if r > c:
                fb[m - 1, k] = (r - k) / (r - c)
    return fb


def mfcc(audio, sr, hop=0.02, win=0.032, n_mfcc=13):
    a = audio.astype(np.float32)
    if a.ndim > 1:
        a = a.mean(axis=1)
    a = np.append(a[0], a[1:] - 0.97 * a[:-1])
    h, w = int(sr * hop), int(sr * win)
    n_fft = 1
    while n_fft < w:
        n_fft *= 2
    nf = max(0, 1 + (len(a) - w) // h)
    if nf == 0:
        return np.zeros((0, n_mfcc))
    idx = np.arange(w)[None, :] + h * np.arange(nf)[:, None]
    fr = a[idx] * np.hamming(w)[None, :]
    spec = np.abs(np.fft.rfft(fr, n_fft)) ** 2
    fb = _mel_fb(sr, n_fft)
    mel = np.log(spec @ fb.T + 1e-8)
    n = mel.shape[1]
    dct = np.cos(np.pi / n * (np.arange(n)[None, :] + 0.5) * np.arange(n_mfcc)[:, None])
    c = mel @ dct.T
    return c[:, 1:]          # drop energy term: loudness differs between takes


def _subseq_dtw_cost(x, y):
    """Normalised cost of the best match of all of x against a prefix region of y.
    Steps allow y to advance 0..2 frames per x frame (vectorised per row)."""
    if len(x) < 5 or len(y) < 5:
        return np.inf
    C = np.sqrt(((x[:, None, :] - y[None, :, :]) ** 2).sum(-1))
    n, m = C.shape
    D = np.full((n, m), np.inf)
    # x must start at the start of y (a retake starts where the new take starts), within a short slack
    slack = min(m, 12)
    D[0, :slack] = C[0, :slack]
    for i in range(1, n):
        prev = D[i - 1]
        best = prev.copy()                                   # y stays (vertical)
        best[1:] = np.minimum(best[1:], prev[:-1])           # diagonal
        best[2:] = np.minimum(best[2:], prev[:-2])           # skip one y frame
        D[i] = C[i] + best
    return float(D[-1].min() / n)


def acoustic_repeats(audio, sr, words=None, max_gap=7.0, ratio=0.74):
    """Phrases whose sound closely matches the start of a following phrase.
    Returns (cuts, debug). The threshold is relative to how this speaker's
    unrelated phrases compare, so it adapts to the mic and the voice."""
    sp, _, hop = speech_frames(audio, sr)
    phr = islands(sp, hop, min_len=0.35, merge_gap=0.22)
    if len(phr) < 4:
        return [], []
    feats = mfcc(audio, sr, hop=hop)
    mu, sd = feats.mean(0), feats.std(0) + 1e-6
    feats = (feats - mu) / sd

    def seg(a, b):
        return feats[int(a / hop): int(b / hop)]

    out, dbg = [], []
    for k, (a, b) in enumerate(phr):
        if not (0.35 <= b - a <= 6.0):
            continue
        x = seg(a, b)
        # unrelated phrases for this speaker: far away in time
        ref = []
        for k2, (a2, b2) in enumerate(phr):
            if abs(k2 - k) >= 3:
                y = seg(a2, min(b2, a2 + (b - a) * 1.6 + 0.3))
                c = _subseq_dtw_cost(x, y)
                if np.isfinite(c):
                    ref.append(c)
        if len(ref) < 3:
            continue
        base = float(np.median(ref))
        lo = float(np.percentile(ref, 10))
        for k2 in (k + 1, k + 2):
            if k2 >= len(phr):
                break
            a2, b2 = phr[k2]
            if a2 - b > max_gap:
                break
            y = seg(a2, min(b2, a2 + (b - a) * 1.6 + 0.3))
            c = _subseq_dtw_cost(x, y)
            r = c / base if base > 0 else 9
            dbg.append((round(a, 2), round(b, 2), round(a2, 2), round(c, 3), round(base, 3), round(r, 3)))
            if r < ratio and c < lo * 0.95:
                cut_end = a2 if k2 == k + 1 else phr[k + 1][0]
                out.append(Cut(a, cut_end, "retake", -1, -1,
                               f"sounds like the take at {a2:.1f}s (match {r:.2f})", 0.8))
                break
    return out, dbg


# ---------------------------------------------------------------- set-up at the ends

def setup_trim(words, duration, motion_spikes=(), lead=0.30, tail=0.40):
    """Where the reel should start and stop.
    Drops set-up talk ("ok", "يلا", "خلص") said before a pause at the start
    or after a pause at the end, and stops before the hand reaches for the phone."""
    W = [_w(w) for w in words]
    cuts = []
    if not W:
        return 0.0, duration, cuts
    toks = [norm(x[0]) for x in W]
    n = len(W)

    # head: short set-up utterance followed by a clear pause
    first = 0
    k = 0
    while k < n:
        # utterance = run of words with gaps < 0.6 s
        e = k
        while e + 1 < n and W[e + 1][1] - W[e][2] < 0.6:
            e += 1
        utt = [t for t in toks[k:e + 1] if t]
        pause = (W[e + 1][1] - W[e][2]) if e + 1 < n else 0
        if utt and len(utt) <= 3 and all(t in SETUP_WORDS or t in FILLERS for t in utt) and pause >= 0.7 and e + 1 < n:
            cuts.append(Cut(max(0.0, W[k][1] - 0.2), W[e + 1][1], "setup_head", k, e + 1,
                            " ".join(x[0].strip() for x in W[k:e + 1])))
            first = e + 1
            k = e + 1
            continue
        break

    # tail: short set-up utterance after a clear pause
    last = n - 1
    k = n - 1
    while k > first:
        b = k
        while b - 1 > first and W[b][1] - W[b - 1][2] < 0.6:
            b -= 1
        utt = [t for t in toks[b:k + 1] if t]
        pause = W[b][1] - W[b - 1][2]
        if utt and len(utt) <= 3 and all(t in SETUP_WORDS or t in FILLERS for t in utt) and pause >= 0.9:
            cuts.append(Cut(W[b - 1][2] + 0.1, min(duration, W[k][2] + 0.3), "setup_tail", b, k + 1,
                            " ".join(x[0].strip() for x in W[b:k + 1])))
            last = b - 1
            k = b - 1
            continue
        break

    start = max(0.0, W[first][1] - lead)
    end = min(duration, W[last][2] + tail)
    # do not show the hand reaching for the phone or getting into place
    for s, e in motion_spikes:
        if W[last][2] < s < end:
            end = max(W[last][2] + 0.12, s - 0.04)
        if start < e < W[first][1]:
            start = min(W[first][1] - 0.08, e + 0.04)
    # the set-up cuts end exactly where the kept part begins (and start where it ends)
    for c in cuts:
        if c.reason == "setup_head":
            c.start, c.end = 0.0, start
        else:
            c.start, c.end = end, duration
    return start, end, cuts


# ---------------------------------------------------------------- semantic pass (optional)

LLM_PROMPT = """You are cleaning up the transcript of a talking-head video before it is edited.
The speaker sometimes stops, then says a line again, or starts a sentence and drops it.
Find ONLY those abandoned attempts, so the reel keeps the last complete take of every line.

Rules:
- Return word ranges to remove: the abandoned attempt, never the final take.
- A range qualifies only if the speaker clearly restarts the same idea right after it.
- Do not remove repetition used for emphasis, lists, or a point made twice on purpose.
- Do not remove content that is said only once.
- Language may be Lebanese Arabic, Arabic, French or English, often mixed.
- If nothing qualifies, return an empty list.

Transcript, each word with its index:
{numbered}

Answer with JSON only: {{"remove": [{{"from": <first index>, "to": <last index>, "why": "<5 words>"}}]}}"""


def llm_prompt(words):
    W = [_w(w) for w in words]
    numbered = " ".join(f"[{i}]{x[0].strip()}" for i, x in enumerate(W))
    return LLM_PROMPT.format(numbered=numbered)


def accept_llm_ranges(ranges, words, max_share=0.25):
    """Keep only the AI's suggestions that the transcript backs up: the removed
    stretch must share its opening or most of its words with what follows."""
    W = [_w(w) for w in words]
    n = len(W)
    toks = [norm(x[0]) for x in W]
    out, removed = [], 0
    for r in ranges or []:
        try:
            a, b = int(r.get("from")), int(r.get("to"))
        except Exception:
            continue
        if not (0 <= a <= b < n - 1) or b - a > 30:
            continue
        cut = [t for t in toks[a:b + 1] if t and t not in FILLERS]
        nxt = [t for t in toks[b + 1:b + 1 + len(cut) + 6] if t and t not in FILLERS]
        if not cut or not nxt:
            continue
        opens_same = tok_match(cut[0], nxt[0]) or (len(cut) > 1 and len(nxt) > 1 and tok_match(cut[1], nxt[1]))
        shared = sum(1 for t in cut if any(tok_match(t, u) or is_cutoff_of(t, u) for u in nxt)) / len(cut)
        if not (opens_same or shared >= 0.5):
            continue
        removed += b - a + 1
        if removed > max(max_share * n, 8):
            break
        out.append(Cut(W[a][1], W[b + 1][1], "false_start", a, b + 1,
                       " ".join(x[0].strip() for x in W[a:b + 1]) + " (AI)", 0.8))
    return out


# ---------------------------------------------------------------- one call for the engine

def plan_cleanup(words, duration, audio=None, sr=16000, motion_spikes=(), llm_ranges=None,
                 use_unworded=True, use_acoustic=True):
    plan = CleanupPlan()
    W = [_w(w) for w in words]
    cuts = find_text_cuts(words)
    if llm_ranges:
        cuts += accept_llm_ranges(llm_ranges, words)
    share = 0.0
    if audio is not None and len(audio) > sr and W:
        if use_unworded:
            unw, share = find_unworded(words, audio, sr)
            if share <= 0.15:
                cuts += unw
            else:
                plan.notes.append("The speech model missed a lot of this recording, so unworded sounds were kept.")
        if use_acoustic:
            rep, _ = acoustic_repeats(audio, sr, words)
            # only keep sound-based repeats that do not swallow a whole worded take
            for c in rep:
                inside = [i for i, x in enumerate(W) if c.start - 0.1 <= (x[1] + x[2]) / 2 <= c.end + 0.02]
                if len(inside) <= 14:
                    if inside:
                        c.i0, c.i1 = inside[0], inside[-1] + 1
                    cuts.append(c)
    head, tail, scuts = setup_trim(words, duration, motion_spikes)
    cuts = _resolve(cuts + scuts)
    plan.cuts = cuts
    plan.head, plan.tail = head, tail
    for c in cuts:
        if c.i0 >= 0:
            plan.drop_words.update(range(c.i0, c.i1))
    counts = {}
    for c in cuts:
        counts[c.reason] = counts.get(c.reason, 0) + 1
    plan.stats = {"cuts": counts, "unworded_share": round(share, 3),
                  "removed_s": round(sum(c.end - c.start for c in cuts), 2)}
    nice = {"retake": "repeated line", "false_start": "false start", "stutter": "stutter",
            "cutoff": "cut-off word", "filler": "hesitation", "unworded": "stumble",
            "setup_head": "set-up at the start", "setup_tail": "set-up at the end"}
    if cuts:
        parts = [f"{v} {nice.get(k, k)}{'s' if v > 1 else ''}" for k, v in counts.items()]
        plan.notes.append("Removed " + ", ".join(parts) + ".")
    return plan
