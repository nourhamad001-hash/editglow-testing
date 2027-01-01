"""Read-only, self-hosted Android installer distribution for EditGlow."""
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit
import importlib
import io
import os
import sys
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response

PATHS = frozenset(('/download/android', '/download/android/EditGlow.apk',
                   '/download/android/qr.svg', '/download/android/info'))


def apk_path():
    return Path(__file__).resolve().parent.parent / 'mobile-downloads' / 'EditGlow.apk'


def install_url(request):
    origin = (os.environ.get('REELFORGE_MOBILE_ORIGIN') or os.environ.get('REELFORGE_PUBLIC_URL')
              or str(request.base_url)).strip().rstrip('/')
    parsed = urlsplit(origin)
    if (parsed.scheme not in ('http', 'https') or not parsed.netloc or parsed.username
            or parsed.password or parsed.path not in ('', '/') or parsed.query or parsed.fragment):
        raise ValueError('Use a public HTTP(S) server origin with no path or credentials.')
    return origin + '/download/android'


@lru_cache(maxsize=16)
def qr_svg(url):
    try:
        qrcode = importlib.import_module('qrcode')
    except ModuleNotFoundError:
        bundled = str(Path(__file__).with_name('android_qr.zip'))
        if bundled not in sys.path:
            sys.path.insert(0, bundled)
        qrcode = importlib.import_module('qrcode')
    factory = importlib.import_module('qrcode.image.svg').SvgPathImage
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=4)
    qr.add_data(url)
    qr.make(fit=True)
    stream = io.BytesIO()
    qr.make_image(image_factory=factory).save(stream)
    return stream.getvalue()


class AndroidDownloadMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['path'] not in PATHS:
            return await self.app(scope, receive, send)
        headers = {'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
                   'Referrer-Policy': 'no-referrer'}
        if scope['method'] not in ('GET', 'HEAD'):
            return await Response('Read-only installer download.',405,{**headers,'Allow':'GET, HEAD'})(scope,receive,send)
        request, path = Request(scope), apk_path()
        ready = path.is_file() and path.stat().st_size > 0
        if scope['path'].endswith('/EditGlow.apk'):
            response = (FileResponse(path,filename='EditGlow.apk',media_type='application/vnd.android.package-archive',headers=headers)
                        if ready else Response('The Android installer has not been published on this server.',404,headers))
        elif scope['path'].endswith('/info'):
            try:
                response = JSONResponse({'url':install_url(request),'ready':ready},headers=headers)
            except ValueError:
                response = JSONResponse({'detail':'The public server address is not configured correctly.'},status_code=503,headers=headers)
        elif scope['path'].endswith('/qr.svg'):
            try:
                raw = await run_in_threadpool(qr_svg,install_url(request))
                response = Response(raw,media_type='image/svg+xml',headers=headers)
            except (ImportError,ValueError):
                response = Response('Android QR setup is incomplete. Reapply the local APK installer.',503,headers)
        else:
            action = ('<a class="download" href="/download/android/EditGlow.apk" download>Download AI Director for Android</a>'
                      if ready else '<p role="status">The Android installer is not available yet. Please contact your administrator.</p>')
            response = HTMLResponse('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                '<title>Install AI Director for Android</title><style>body{font:17px system-ui;background:#160f25;color:#f4efff;margin:0;padding:24px}'
                'main{max-width:480px;margin:40px auto;padding:28px;background:#271d3c;border-radius:18px}h1{font-size:28px}p{line-height:1.6}'
                '.download{display:block;padding:16px;text-align:center;border-radius:12px;color:#160f25;background:#81d7ec;text-decoration:none;font-weight:700}</style>'
                '<main><h1>Get AI Director for Android</h1>'+action+
                '<p>Open the downloaded APK and confirm installation. Android may ask you to allow installation from your browser.</p>'
                '<p>After installation, enter your AI Director server address. The server must remain online to use the app.</p></main></html>',headers=headers)
        return await response(scope,receive,send)


def install(app):
    if not getattr(app.state,'editglow_android_downloads_installed',False):
        app.add_middleware(AndroidDownloadMiddleware)
        app.state.editglow_android_downloads_installed = True
