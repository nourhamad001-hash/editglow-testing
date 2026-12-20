"""Account-scoped cached first-frame previews for the guided Saved shoots gallery."""
import os
from pathlib import Path
import subprocess
import tempfile
from fastapi import Depends, HTTPException
from fastapi.responses import FileResponse
from .reel_posters import _POSTER_LOCK


def install(api):
    @api.app.get('/api/saved-shoots/{record_id}/poster')
    def saved_shoot_poster(record_id: str, user=Depends(api.current_user)):
        from .saved_media import _saved_source
        _, source = _saved_source(record_id, user)
        poster = source.with_suffix('.poster-v1.jpg')
        with _POSTER_LOCK:
            _, source = _saved_source(record_id, user)
            if not poster.is_file() or poster.stat().st_mtime_ns < source.stat().st_mtime_ns:
                temporary = None
                try:
                    result = subprocess.run([
                        'ffmpeg', '-nostdin', '-v', 'error', '-threads', '1', '-filter_threads', '1',
                        '-i', str(source), '-an', '-vf', 'scale=360:640:force_original_aspect_ratio=decrease',
                        '-frames:v', '1', '-c:v', 'mjpeg', '-threads', '1', '-q:v', '4', '-f', 'image2pipe', '-'
                    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20, check=True)
                    if not result.stdout.startswith(b'\xff\xd8') or len(result.stdout)>1024*1024:
                        raise ValueError('Invalid preview image')
                    with api.CLEAN_LOCK:
                        _saved_source(record_id, user)
                        with tempfile.NamedTemporaryFile(dir=source.parent, suffix='.jpg', delete=False) as handle:
                            temporary=Path(handle.name);handle.write(result.stdout)
                        os.replace(temporary,poster)
                except HTTPException:
                    raise
                except (OSError, ValueError, subprocess.SubprocessError):
                    raise HTTPException(503,'The saved-shoot preview could not be prepared. The video can still be played or downloaded.') from None
                finally:
                    if temporary is not None:temporary.unlink(missing_ok=True)
        return FileResponse(poster,media_type='image/jpeg',headers={'Cache-Control':'private, no-cache'})
