"""Word-level transcription with a pluggable backend.
Default: NVIDIA Parakeet TDT 0.6b v2 (English, punctuation + native token timestamps) run locally through
sherpa-onnx. Each speech chunk is transcribed on its own, since short isolated slices give tighter word
times than one long pass. Swap `transcribe_chunks` for a Whisper large-v3 backend to get Arabic/French."""
import os, re

_REC = {}

class LocalASRDisabled(RuntimeError):
    pass

def cloud_only():
    return os.environ.get("REELFORGE_CLOUD_ASR_ONLY", "0") == "1"

def _require_local_asr():
    if cloud_only():
        raise LocalASRDisabled("Local speech models are disabled on this instance. Use Groq transcription.")

def model_dir():
    return os.environ.get("REELFORGE_ASR_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models",
        "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8")

def _recognizer():
    _require_local_asr()
    d = model_dir()
    if d not in _REC:
        import sherpa_onnx
        _REC[d] = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=f"{d}/encoder.int8.onnx", decoder=f"{d}/decoder.int8.onnx", joiner=f"{d}/joiner.int8.onnx",
            tokens=f"{d}/tokens.txt", num_threads=os.cpu_count() or 2, model_type="nemo_transducer")
    return _REC[d]

def _tokens_to_words(tokens, times, t0, t1):
    words = []
    for tok, ts in zip(tokens, times):
        if tok.startswith(" ") or not words:
            words.append({"w": tok.strip(), "s": t0 + ts})
        else:
            words[-1]["w"] += tok
    words = [w for w in words if re.search(r"\w", w["w"])]
    for i, w in enumerate(words):
        w["s"] = float(min(max(w["s"], t0), t1))
        nxt = words[i + 1]["s"] if i + 1 < len(words) else t1
        w["e"] = float(min(max(nxt, w["s"] + 0.04), t1))
    return words

def transcribe_chunks(x, sr, chunks):
    """x: mono float32; chunks: [(start, end)] in seconds. Returns words [{w, s, e, chunk}] in source time."""
    rec = _recognizer()
    words = []
    for ci, (a, b) in enumerate(chunks):
        seg = x[int(a * sr):int(b * sr)]
        if len(seg) < sr * 0.15:
            continue
        st = rec.create_stream()
        st.accept_waveform(sr, seg)
        rec.decode_stream(st)
        r = st.result
        ws = _tokens_to_words(list(r.tokens), list(r.timestamps), a, b)
        for w in ws:
            w["chunk"] = ci
        words += ws
    return words

_WH = {}

def whisper_dir():
    return os.environ.get("REELFORGE_WHISPER_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "sherpa-onnx-whisper-large-v3")

def multilingual_available():
    """True when the Whisper model is installed (Arabic, French and automatic language detection)."""
    d = whisper_dir()
    return all(os.path.exists(os.path.join(d, f)) for f in ("large-v3-encoder.int8.onnx", "large-v3-decoder.int8.onnx", "large-v3-tokens.txt"))

SUPPORTED = {"en": "English", "ar": "Arabic", "fr": "French"}
_NAMES = {"es": "Spanish", "de": "German", "it": "Italian", "pt": "Portuguese", "tr": "Turkish", "ru": "Russian", "fa": "Persian",
          "ur": "Urdu", "hi": "Hindi", "nl": "Dutch", "hy": "Armenian", "he": "Hebrew", "zh": "Chinese", "ja": "Japanese"}

_FR = {"le", "la", "les", "des", "est", "et", "je", "pas", "que", "une", "pour", "dans", "vous", "nous", "c'est", "qui", "avec", "sur"}
_EN = {"the", "and", "is", "to", "of", "you", "that", "it", "in", "for", "this", "with", "what", "are", "was", "on"}

def guess_language(words):
    """When a service does not name the language: Arabic script, else French or English by their commonest words."""
    text = " ".join(w["w"] for w in words)
    if len(re.findall(r"[\u0600-\u06FF]", text)) > len(re.findall(r"[A-Za-z]", text)) * 0.5:
        return "ar"
    toks = [norm(t) for t in text.split()]
    return "fr" if sum(t in _FR for t in toks) > sum(t in _EN for t in toks) else "en"

def language_name(code):
    return SUPPORTED.get(code) or _NAMES.get(code) or str(code or "unknown")

def _whisper(lang):
    """One Whisper recogniser in memory at a time (each takes well over a gigabyte); lang "" lets Whisper
    work out the language of every chunk itself."""
    _require_local_asr()
    d = whisper_dir()
    if (d, lang) not in _WH:
        import sherpa_onnx
        _WH.clear()
        _WH[(d, lang)] = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=f"{d}/large-v3-encoder.int8.onnx", decoder=f"{d}/large-v3-decoder.int8.onnx",
            tokens=f"{d}/large-v3-tokens.txt", language=lang, task="transcribe", num_threads=os.cpu_count() or 2)
    return _WH[(d, lang)]

def _decode(rec, x, sr, a, b):
    st = rec.create_stream()
    st.accept_waveform(sr, x[int(a * sr):int(b * sr)])
    rec.decode_stream(st)
    return st.result.text.strip(), str(getattr(st.result, "lang", "") or "").strip().lower()

def whisper_chunks(x, sr, regions, lang, max_len=6.5):
    """Multilingual backend (Whisper large-v3 via sherpa-onnx). Returns [[start, end, text]] per short chunk.
    This export has no word timestamps, so word times are estimated afterwards (words_from_chunks)."""
    from .cuts import chunks_for_asr
    rec, out = _whisper(lang), []
    for a, b in chunks_for_asr(regions, join_gap=0.6, max_len=max_len):
        out.append([round(a, 2), round(b, 2), _decode(rec, x, sr, a, b)[0]])
    return out

def detect_and_transcribe(x, sr, regions, sample_seconds=8.0, max_len=6.5, log=print):
    """Automatic language: Whisper listens to the first few seconds of speech and names the language.
    English then goes to the fast English model; Arabic and French carry on with Whisper, keeping the chunks
    already done. Returns (language, whisper_chunks or None). Raises ValueError for a language we do not edit."""
    from .cuts import chunks_for_asr
    chunks = chunks_for_asr(regions, join_gap=0.6, max_len=max_len)
    if not chunks:
        raise ValueError("No speech found in the recording.")
    rec, done, votes, heard = _whisper(""), [], {}, 0.0
    for a, b in chunks:
        text, lang = _decode(rec, x, sr, a, b)
        done.append([round(a, 2), round(b, 2), text])
        if lang:
            votes[lang] = votes.get(lang, 0.0) + (b - a)
        heard += b - a
        if heard >= sample_seconds:
            break
    lang = max(votes, key=votes.get) if votes else ""
    log(f"language: {language_name(lang)} (from the first {heard:.0f} s of speech)")
    if lang == "en":
        return "en", None
    if lang not in SUPPORTED:
        raise ValueError(f"This recording sounds like {language_name(lang)}, which EditGlow does not edit yet. "
                         "Choose English, Arabic or French and try again.")
    rest = chunks[len(done):]
    rec = _whisper(lang)                                  # the rest in that language, so every chunk agrees
    for a, b in rest:
        done.append([round(a, 2), round(b, 2), _decode(rec, x, sr, a, b)[0]])
    return lang, done

def collapse_loops(text):
    """Speech models sometimes get stuck repeating a word or short phrase. Three or more repeats in a
    row is treated as that fault and reduced to one; the stretch is flagged for the user to check."""
    toks, out, i, looped = text.split(), [], 0, False
    while i < len(toks):
        hit = False
        for n in (3, 2, 1):
            unit = toks[i:i + n]
            reps = 1
            while len(unit) == n and toks[i + reps * n:i + (reps + 1) * n] == unit:
                reps += 1
            if reps >= 3:
                out += unit; i += reps * n; hit = looped = True
                break
        if not hit:
            out.append(toks[i]); i += 1
    return " ".join(out), looped

def words_from_chunks(chunks, regions):
    """Spread each chunk's words over the speech inside it, in proportion to word length.
    Times are estimates (good to a few tenths of a second), so prefer phrase captions to karaoke."""
    words = []
    for ci, (a, b, text) in enumerate(chunks):
        toks = text.split()
        if not toks:
            continue
        spans = [(max(s, a), min(e, b)) for s, e in regions if min(e, b) - max(s, a) > 0.02] or [(a, b)]
        total = sum(e - s for s, e in spans)
        wts = [len(re.sub(r"[^\w]", "", t)) + 1.5 for t in toks]
        def at(frac):                                   # position in speech time -> source time
            t = frac * total
            for s, e in spans:
                if t <= e - s + 1e-9:
                    return s + t
                t -= e - s
            return spans[-1][1]
        acc = 0.0
        for t, w in zip(toks, wts):
            s0 = at(acc / sum(wts)); acc += w; e0 = at(acc / sum(wts))
            words.append({"w": t, "s": float(s0), "e": float(max(e0, s0 + 0.04)), "chunk": ci})
    return words

def norm(w):
    return re.sub(r"[^\w']", "", w.lower())
