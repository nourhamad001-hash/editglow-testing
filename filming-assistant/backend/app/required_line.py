"""Match the requested words in a reliable transcript of the current take."""
import re
import unicodedata

_ARABIC_SPELLING = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ی": "ي", "ـ": None})


def _words(text: str, locale: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold()
    if locale == "ar-LB":
        text = text.translate(_ARABIC_SPELLING)
        text = "".join(char for char in text if not unicodedata.category(char).startswith("M"))
    return re.findall(r"[^\W_]+", text, flags=re.UNICODE)


def heard_line(expected: str, transcript: str, locale: str) -> bool:
    words = _words(expected, locale)
    if not words:
        return False
    heard = _words(transcript, locale)
    return any(heard[start:start + len(words)] == words
               for start in range(len(heard) - len(words) + 1))
