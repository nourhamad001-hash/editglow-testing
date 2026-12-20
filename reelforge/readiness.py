"""Small local checks; never sends credentials or contacts external services."""
import os
from pathlib import Path
from PIL import features

def check_text_support():
    """Arabic joining requires RAQM; fail clearly rather than create broken exports."""
    if not features.check('raqm'):
        raise RuntimeError('Arabic text support is unavailable: install Pillow with RAQM before starting EditGlow.')
    fonts=Path(__file__).with_name('fonts')
    for name in ('Cairo-Black.ttf','Cairo-Bold.ttf','IBMPlexSansArabic-Regular.ttf'):
        if not (fonts/name).is_file():
            raise RuntimeError('Required Arabic font is missing: '+name)
    return True

def capabilities():
    """Return booleans only, suitable for a deployment smoke test."""
    from . import config, llm, mail, transcribe
    return {
        'arabic_text': check_text_support(),
        'ai_key_configured': llm.available(),
        'email_configured': mail.configured(),
        'paddle_token_configured': bool(os.environ.get('PADDLE_CLIENT_TOKEN')),
        'paddle_webhook_secret_configured': config.has('PADDLE_WEBHOOK_SECRET'),
        'english_model_directory_present': Path(transcribe.model_dir()).is_dir(),
        'whisper_model_available': transcribe.multilingual_available(),
        'groq_key_configured': config.has('GROQ_API_KEY'),
    }
