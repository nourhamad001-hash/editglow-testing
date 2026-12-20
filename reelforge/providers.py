"""Where pictures and clips come from. Each provider turns a text prompt into a local file.
HuggingFaceSpace speaks the public Gradio HTTP API of a Space (the same two calls a browser makes).
Free Spaces are rate-limited and can stall, so production should use a paid inference endpoint with
the same interface. NOTE: this module could not be run from the build environment (Hugging Face was
blocked there); the calls mirror the ones that worked from a browser."""
import json, os, urllib.request

class HuggingFaceSpace:
    def __init__(self, base="https://mcp-tools-flux-1-krea-dev.hf.space", api="infer", token=None, timeout=180):
        self.base, self.api, self.timeout = base.rstrip("/"), api, timeout
        self.headers = {"Content-Type": "application/json"}
        from . import config
        if token or config.secret("HF_TOKEN"):
            self.headers["Authorization"] = "Bearer " + (token or config.secret("HF_TOKEN"))

    def _call(self, data):
        req = urllib.request.Request(f"{self.base}/gradio_api/call/{self.api}", json.dumps({"data": data}).encode(),
                                     self.headers)
        event = json.load(urllib.request.urlopen(req, timeout=30))["event_id"]
        stream = urllib.request.urlopen(urllib.request.Request(
            f"{self.base}/gradio_api/call/{self.api}/{event}", headers=self.headers), timeout=self.timeout)
        kind = None
        for raw in stream:
            line = raw.decode().strip()
            if line.startswith("event:"):
                kind = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and kind == "complete":
                return json.loads(line.split(":", 1)[1])
            elif line.startswith("data:") and kind == "error":
                raise RuntimeError("the Space refused or failed the request (often a free GPU quota limit)")
        raise RuntimeError("the Space closed the stream without a result")

    def image(self, prompt, out_path, width=768, height=1344, seed=0):
        res = self._call([prompt, seed, seed == 0, width, height, 4.5, 24])
        urllib.request.urlretrieve(res[0]["url"], out_path)
        return out_path

class LocalFile:
    """A picture or clip the user supplied (their own B-roll, a stock download, a screen recording)."""
    def image(self, prompt, out_path, **kw):
        raise NotImplementedError("LocalFile beats point at an existing file with 'src'")

class HuggingFaceVideoSpace(HuggingFaceSpace):
    """Image-to-video through a Wan 2.2 Space. UNTESTED: written from the Space's published parameter
    list (input_image, prompt, steps, negative_prompt, duration_seconds, ...); the free GPU quota ran
    out before a clip could be generated, so parameter order must be confirmed on first real use."""
    def __init__(self, base="https://zerogpu-aoti-wan2-2-fp8da-aoti-faster.hf.space", api="generate_video", **kw):
        super().__init__(base, api, **kw)

    def _upload(self, path):
        import mimetypes, uuid
        b = uuid.uuid4().hex
        body = (f"--{b}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{os.path.basename(path)}\"\r\n"
                f"Content-Type: {mimetypes.guess_type(path)[0] or 'application/octet-stream'}\r\n\r\n").encode() \
            + open(path, "rb").read() + f"\r\n--{b}--\r\n".encode()
        h = dict(self.headers); h["Content-Type"] = f"multipart/form-data; boundary={b}"
        return json.load(urllib.request.urlopen(urllib.request.Request(f"{self.base}/gradio_api/upload", body, h), timeout=60))[0]

    def video(self, prompt, out_path, image_path, seconds=3.0):
        ref = {"path": self._upload(image_path), "meta": {"_type": "gradio.FileData"}}
        res = self._call([ref, prompt + ", smooth cinematic camera motion", 6, None, min(float(seconds), 5.0), 1, 1, 42, True])
        v = res[0]
        url = (v.get("video") or v).get("url") if isinstance(v, dict) else v
        urllib.request.urlretrieve(url, out_path)
        return out_path
