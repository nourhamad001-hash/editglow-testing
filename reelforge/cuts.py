"""Edit decisions: find speech, drop false starts and fillers, tighten pauses.
Everything is one list of KEEP ranges in SOURCE time, quantized to the frame grid, so video,
audio and captions are all cut from the same numbers."""
import math, numpy as np
from .media import rms_db
from .transcribe import norm

FILLERS = {"um", "uh", "uhm", "erm", "er", "ah", "hmm", "mm"}
RESTARTS = [["okay", "again"], ["let", "me", "start", "over"], ["let", "me", "redo"], ["one", "more", "time"],
            ["take", "two"], ["sorry", "again"]]

def speech_regions(x, sr, min_sil=0.20, min_speech=0.08):
    """Energy-gated speech regions [(s, e)]. Returns (regions, info)."""
    hop = 0.01
    db = rms_db(x, sr, hop=hop, win=0.025)
    floor, top = float(np.percentile(db, 10)), float(np.percentile(db, 95))
    thr = max(floor + 10.0, top - 32.0)
    act = db > thr
    regs, i, n = [], 0, len(act)
    while i < n:
        if act[i]:
            j = i
            while j < n and act[j]:
                j += 1
            regs.append([i * hop, j * hop])
            i = j
        else:
            i += 1
    merged = []
    for r in regs:                                   # close short dips (stop closures, breaths)
        if merged and r[0] - merged[-1][1] < min_sil:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    merged = [r for r in merged if r[1] - r[0] >= min_speech]
    dur = len(x) / sr
    merged = [[max(0.0, s - 0.04), min(dur, e + 0.06)] for s, e in merged]
    info = {"noise_floor_db": round(floor, 1), "speech_db": round(top, 1), "threshold_db": round(thr, 1),
            "dynamic_range_db": round(top - floor, 1)}
    return merged, info

def chunks_for_asr(regions, join_gap=0.6, max_len=22.0):
    """Group speech regions into transcription chunks, splitting only at silences."""
    out = []
    for s, e in regions:
        if out and s - out[-1][1] < join_gap and e - out[-1][0] <= max_len:
            out[-1][1] = e
        else:
            out.append([s, e])
    return out

def clamp_words_to_speech(words, regions):
    """ASR word ends run into the following pause; pull them back to the end of the speech region."""
    for w in words:
        for s, e in regions:
            if s - 0.05 <= w["s"] < e:
                w["e"] = min(w["e"], e)
                w["s"] = max(w["s"], s) if w["s"] < s else w["s"]
                break
    return words

def find_removals(words, remove_retakes=True, remove_fillers=True):
    """Return [(start, end, reason, text)] source-time spans to drop, from the transcript."""
    rem, toks, n = [], [norm(w["w"]) for w in words], len(words)
    if remove_retakes:
        i = 0
        while i < n - 3:
            hit = None
            for j in range(i + 1, min(n - 2, i + 14)):          # same 3 words said again shortly after
                if toks[i:i + 3] == toks[j:j + 3] and all(toks[i:i + 3]):
                    hit = j
                    break
            if hit:
                rem.append((words[i]["s"], words[hit]["s"], "false start, later take kept",
                            " ".join(w["w"] for w in words[i:hit])))
                i = hit
            else:
                i += 1
        for i in range(n):
            for ph in RESTARTS:
                if toks[i:i + len(ph)] == ph:
                    rem.append((words[i]["s"], words[i + len(ph) - 1]["e"], "restart phrase",
                                " ".join(ph)))
    if remove_fillers:
        for i, w in enumerate(words):
            if toks[i] in FILLERS and not any(a <= w["s"] < b for a, b, *_ in rem):
                rem.append((w["s"], w["e"], "filler word", w["w"]))
    return sorted(rem)

def breath(gap, k, max_pause, keep_pause, gap_max, sentence_end=False):
    """How much of a long pause to keep, the way an editor would: never less than keep_pause, a little more the
    longer the speaker paused (a thought ending), a little more after a full sentence, and a small, repeatable
    variation so the rhythm does not sound machine-made. Never more than gap_max, never more than the pause itself."""
    g = keep_pause + 0.25 * max(0.0, gap - max_pause) + (0.06 if sentence_end else 0.0)
    jitter = ((k * 2654435761) % 1000) / 1000.0 - 0.5     # the same reel always gets the same rhythm
    g *= 1.0 + 0.16 * jitter
    return max(0.0, min(g, max(keep_pause, gap_max), gap))

def build_keeps(regions, removals, duration, fps, max_pause=0.5, keep_pause=0.24, trim_pauses=True, gap_max=None, ends=()):
    """Speech regions minus removals -> keep ranges with a natural pause left at each join.
    Pauses up to max_pause stay as recorded. A longer pause keeps breath() seconds: 45% before the next words
    (the breath in) and 55% after the last ones (the thought landing). ends: source times where a sentence ends."""
    pieces = []
    for s, e in regions:
        segs = [[s, e]]
        for a, b, *_ in removals:
            nxt = []
            for p, q in segs:
                if b <= p or a >= q:
                    nxt.append([p, q])
                else:
                    if a - p > 0.06:
                        nxt.append([p, a])
                    if q - b > 0.06:
                        nxt.append([b, q])
            segs = nxt
        pieces += segs
    if not trim_pauses:                                  # only removals are cut; pauses stay
        cuts = sorted((a, b) for a, b, *_ in removals)
        pieces, t = [], 0.0
        for a, b in cuts:
            if a > t:
                pieces.append([t, a])
            t = max(t, b)
        pieces.append([t, duration])
    keeps = []
    for s, e in pieces:
        if keeps and trim_pauses and s - keeps[-1][1] <= max_pause:
            keeps[-1][1] = e                              # natural short pause: leave it alone
        else:
            keeps.append([s, e])
    if trim_pauses:
        gmax = gap_max if gap_max is not None else keep_pause * 1.75
        def ends_sentence(t):
            return any(abs(t - x) < 0.25 for x in ends)
        joins = [breath(keeps[k + 1][0] - keeps[k][1], k, max_pause, keep_pause, gmax, ends_sentence(keeps[k][1]))
                 for k in range(len(keeps) - 1)]
        padded = []
        for k, (s, e) in enumerate(keeps):
            removed_before = any(abs(b - s) < 0.08 for _, b, *_ in removals)
            removed_after = any(abs(a - e) < 0.08 for a, *_ in removals)
            lead = min(s, 0.12) if k == 0 else 0.45 * joins[k - 1]          # a short lead-in before the very first word
            tail = min(duration - e, 0.30) if k + 1 == len(keeps) else 0.55 * joins[k]
            padded.append([s if removed_before else s - lead, e if removed_after else e + tail])
        keeps = padded
    q = []
    for s, e in keeps:                                    # frame grid: grow into silence, never into speech
        fs, fe = math.floor(s * fps + 1e-6), math.ceil(e * fps - 1e-6)
        if q and fs < q[-1][1]:
            fs = q[-1][1]
        if fe - fs >= 2:
            q.append([fs, fe])
    return q                                              # frame indices [start, end)

def remap_words(words, keeps, fps):
    """Map source-time words onto the output timeline. Words outside every keep are dropped."""
    out, acc = [], 0
    spans = []
    for fs, fe in keeps:
        spans.append((fs / fps, fe / fps, acc / fps))
        acc += fe - fs
    for w in words:                                        # a word can appear twice: in an opening teaser and in place
        mid = (w["s"] + w["e"]) / 2
        for ks, ke, o in spans:
            if ks <= mid < ke:
                s = o + max(w["s"], ks) - ks
                e = o + min(w["e"], ke) - ks
                out.append({"w": w["w"], "s": round(s, 3), "e": round(max(e, s + 0.04), 3), "chunk": w.get("chunk")})
    out.sort(key=lambda w: w["s"])
    return out, acc / fps

def src_to_out(t, keeps, fps):
    """Where a SOURCE time lands on the output timeline. A time inside a removed gap snaps to the next kept part."""
    acc = 0.0
    for fs, fe in keeps:
        a, b = fs / fps, fe / fps
        if t < a:
            return acc
        if t < b:
            return acc + (t - a)
        acc += b - a
    return acc

def out_to_src(t, keeps, fps):
    """The SOURCE time shown at output time t."""
    acc = 0.0
    for fs, fe in keeps:
        a, b = fs / fps, fe / fps
        if t < acc + (b - a):
            return a + max(0.0, t - acc)
        acc += b - a
    return keeps[-1][1] / fps if keeps else 0.0

def seam_times(keeps, fps):
    t, acc = [], 0
    for fs, fe in keeps[:-1]:
        acc += fe - fs
        t.append(acc / fps)
    return t
