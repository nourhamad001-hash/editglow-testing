"""Small cached opening-frame posters; never preload full gallery videos."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
from fastapi import Depends, HTTPException
from fastapi.responses import FileResponse

# Only one decoder at a time, even when a gallery requests many uncached posters.
_POSTER_LOCK = threading.Lock()


def install(api):
    @api.app.get('/api/jobs/{jid}/poster')
    def reel_poster(jid: str, user=Depends(api.current_user)):
        if not re.fullmatch(r'[0-9a-f]{16}', jid):
            raise HTTPException(404, 'No such reel.')
        job = api._own(jid, user)
        if job['status'] != 'done':
            raise HTTPException(404, 'This reel is not ready.')
        folder = Path(api._rdir(jid))
        source, poster = folder / 'reel.mp4', folder / 'poster-first-v1.jpg'
        with _POSTER_LOCK:
            if not source.is_file():
                raise HTTPException(404, 'This reel is no longer available.')
            if not poster.is_file() or poster.stat().st_mtime_ns < source.stat().st_mtime_ns:
                temporary = None
                try:
                    result = subprocess.run([
                        'ffmpeg', '-nostdin', '-v', 'error', '-threads', '1', '-filter_threads', '1',
                        '-i', str(source), '-an', '-vf', 'scale=360:640:force_original_aspect_ratio=decrease',
                        '-frames:v', '1', '-c:v', 'mjpeg', '-threads', '1', '-q:v', '4', '-f', 'image2pipe', '-'
                    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20, check=True)
                    if not result.stdout.startswith(b'\xff\xd8') or len(result.stdout) > 1024 * 1024:
                        raise ValueError('Invalid thumbnail output')
                    with api.CLEAN_LOCK:
                        # Do not resurrect a deleted account/reel or recreate its directory.
                        if api._own(jid, user)['status'] != 'done' or not source.is_file():
                            raise HTTPException(404, 'This reel is no longer available.')
                        with tempfile.NamedTemporaryFile(dir=folder, suffix='.jpg', delete=False) as handle:
                            temporary = Path(handle.name)
                            handle.write(result.stdout)
                        os.replace(temporary, poster)
                except HTTPException:
                    raise
                except (OSError, ValueError, subprocess.SubprocessError):
                    raise HTTPException(503, 'The opening-frame preview could not be prepared. You can still play or download the reel.') from None
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
        return FileResponse(poster, media_type='image/jpeg', headers={'Cache-Control':'private, no-cache'})
