"""Reference intake. A link is tried first; platforms often refuse anonymous downloads, so every
caller must handle FetchBlocked by asking for an upload instead. Only fetch content you have the
right to analyse: this is used to measure a style, never to redistribute the video."""
import ipaddress, os, re
from urllib.parse import urlsplit
from . import media

# Reference reels come from these platforms only. Anything else (an IP address, the server itself, a cloud
# metadata address, an arbitrary website) is refused before any request is made.
PLATFORMS = ("instagram.com", "tiktok.com", "youtube.com", "youtu.be", "facebook.com", "fb.watch")

class FetchBlocked(Exception):
    pass

def is_url(s):
    """An http(s) link to one of the supported platforms, on the default port, with no user name or password."""
    s = str(s).strip()
    if not re.match(r"^https?://", s) or len(s) > 500:
        return False
    try:
        u = urlsplit(s)
        host = (u.hostname or "").lower().rstrip(".")
        if u.username or u.password or (u.port not in (None, 80, 443)):
            return False
        try:
            ipaddress.ip_address(host)
            return False                                   # raw IP addresses are never a platform
        except ValueError:
            pass
        return any(host == d or host.endswith("." + d) for d in PLATFORMS)
    except ValueError:
        return False

def fetch(url, dest_dir, max_seconds=180):
    if not is_url(url):
        raise FetchBlocked("only Instagram, TikTok, YouTube or Facebook links can be used. Upload the reel file instead.")
    os.makedirs(dest_dir, exist_ok=True)
    try:
        import yt_dlp
        opts = {"outtmpl": os.path.join(dest_dir, "reference.%(ext)s"), "format": "mp4/best", "quiet": True,
                "no_warnings": True, "noplaylist": True, "socket_timeout": 20, "retries": 1,
                "allowed_extractors": [r"(?i)^(instagram|tiktok|youtube|facebook)(:|$)"],   # never the "any website" mode
                "enable_file_urls": False,
                "match_filter": lambda info, *a, **k: ("too long" if (info.get("duration") or 0) > max_seconds
                                                         else None)}
        with yt_dlp.YoutubeDL(opts) as y:
            info = y.extract_info(url, download=True)
            path = y.prepare_filename(info)
        if not os.path.exists(path):
            raise FetchBlocked("download produced no file")
        if not media.is_video_container(path):
            os.remove(path)
            raise FetchBlocked("that link did not give a video file. Upload the reel file instead.")
        return path
    except FetchBlocked:
        raise
    except Exception as e:                                   # login wall, rate limit, network, removed post
        raise FetchBlocked(f"could not fetch that link ({type(e).__name__}). Upload the reel file instead.") from e
