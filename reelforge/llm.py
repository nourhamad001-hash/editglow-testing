"""One place that talks to the language model. Default: Anthropic Messages API (ANTHROPIC_API_KEY).
REELFORGE_LLM_URL can point at another endpoint that accepts the same request shape (used by the tests)."""
import json, os, urllib.request
from . import config

def available():
    return config.has("ANTHROPIC_API_KEY")

def complete(system, user, max_tokens=1500):
    key = config.secret("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("no language model key configured")
    body = {"model": os.environ.get("REELFORGE_LLM_MODEL", "claude-sonnet-5-5"), "max_tokens": max_tokens,
            "system": system, "messages": [{"role": "user", "content": user}]}
    if body["model"] == "claude-haiku-5-5":
        body["thinking"] = {"type": "disabled"}
        body["output_config"] = {"effort": "low"}
    req = urllib.request.Request(os.environ.get("REELFORGE_LLM_URL", "https://api.anthropic.com/v1/messages"),
                                 json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=90) as r:
                reply = json.load(r)
    text = "".join(block["text"] for block in reply.get("content", [])
                   if isinstance(block.get("text"), str))
    if not text.strip():
        print("AI response details:", json.dumps({
            "model": reply.get("model"),
            "stop_reason": reply.get("stop_reason"),
            "block_types": [b.get("type") for b in reply.get("content", [])],
            "usage": reply.get("usage"),
            "error_type": (reply.get("error") or {}).get("type")
        }), flush=True)
        raise RuntimeError("Claude returned no text")
    return text