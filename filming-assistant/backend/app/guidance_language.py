"""Languages supported by the spoken filming guidance."""
from typing import Literal

GuidanceLanguage = Literal["en-US", "fr-FR", "ar-LB"]
DEFAULT_LANGUAGE: GuidanceLanguage = "en-US"
SPEECHIFY_VOICES: dict[GuidanceLanguage, tuple[str, str]] = {
    "en-US": ("harper_32", "en-US"),
    "fr-FR": ("isabelle-agent", "fr-FR"),
    "ar-LB": ("aseel", "ar"),
}

CLAUDE_LANGUAGE = {
    "en-US": "English",
    "fr-FR": "natural French",
    "ar-LB": (
        "everyday Lebanese Arabic (Beiruti/Levantine), written in Arabic script. "
        "Sound like a Lebanese filming coach speaking casually. Keep each instruction "
        "and retry correction short and direct. Use natural words like هلّق، هيك، "
        "حدّ، منعيد where they fit. For example, say حطّي القلم حدّ الدفتر "
        "instead of ضعي القلم بجانب الدفتر. Avoid formal Arabic and borrowed "
        "dialect expressions that sound out of place in Lebanon"
    ),
}


ASR_LANGUAGES = {"en-US": "en", "fr-FR": "fr", "ar-LB": "ar"}
