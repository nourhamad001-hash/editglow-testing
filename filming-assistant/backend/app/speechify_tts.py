"""Synthesize filming guidance using the Speechify Build REST API."""
import base64
import binascii
import json
import urllib.error
import urllib.request

from .config import settings
from .guidance_language import GuidanceLanguage, SPEECHIFY_VOICES

ENDPOINT = "https://api.speechify.ai/v1/audio/speech"


class SpeechifyUnavailable(RuntimeError):
    pass


def synthesize(text: str, language: GuidanceLanguage) -> bytes:
    voice, locale = SPEECHIFY_VOICES[language]
    request = urllib.request.Request(
        ENDPOINT,
        data=json.dumps({
            "input": text,
            "voice_id": voice,
            "language": locale,
            "model": "simba-3.5",
            "audio_format": "mp3",
        }).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {settings.speechify_api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            payload = response.read(4_000_001)
        if len(payload) > 4_000_000:
            raise SpeechifyUnavailable("Speech response is too large.")
        value = json.loads(payload)
        if not isinstance(value, dict) or not isinstance(value.get("audio_data"), str):
            raise SpeechifyUnavailable("Speech response contains no audio.")
        audio = base64.b64decode(value["audio_data"], validate=True)
        if not audio:
            raise SpeechifyUnavailable("Speech response contains no audio.")
        return audio
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        raise SpeechifyUnavailable(f"Speechify returned HTTP {code}.") from None
    except (OSError, ValueError, binascii.Error) as exc:
        raise SpeechifyUnavailable("Speechify audio could not be retrieved.") from None
