#!/usr/bin/env python3
"""Small local HTTP server for the local Qwen3.5-9B checkpoint.

The model is sharded across every GPU in CUDA_VISIBLE_DEVICES through the
existing evaluation.models.Qwen adapter.  The API is intentionally compatible
with the useful subset of OpenAI chat completions.
"""
import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def content_parts(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    parts = []
    for item in content or []:
        if item.get("type") == "text":
            parts.append({"type": "text", "text": item.get("text", "")})
        elif item.get("type") in ("image", "image_url"):
            value = item.get("image_url", item.get("image"))
            if isinstance(value, dict):
                value = value.get("url")
            parts.append({"type": "image", "image": value})
        elif item.get("type") == "video":
            value = item.get("video") or item.get("url")
            parts.append({"type": "video", "video": value})
    return parts


class Handler(BaseHTTPRequestHandler):
    model = None
    lock = threading.Lock()
    started = time.time()

    def log_message(self, fmt, *args):
        print(fmt % args, flush=True)

    def send_json(self, status, value):
        body = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"status": "ok", "model": "Qwen3.5-9B",
                                 "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES", ""),
                                 "shuffle_llm_input_tokens": os.getenv("SHUFFLE_LLM_INPUT_TOKENS", "0") == "1",
                                 "shuffle_image_patch_tokens": os.getenv("SHUFFLE_IMAGE_PATCH_TOKENS", "0") == "1"})
        elif self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [{"id": "Qwen3.5-9B", "object": "model"}]})
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_json(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n))
            messages = req.get("messages", [])
            system = next((m.get("content", "") for m in messages if m.get("role") == "system"), None)
            user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
            if not user:
                raise ValueError("messages must contain a user message")
            spec = {"content": content_parts(user.get("content", ""))}
            if system:
                spec["system"] = system if isinstance(system, str) else " ".join(
                    x.get("text", "") for x in system if x.get("type") == "text")
            budget = int(req.get("max_tokens", 256))
            with self.lock:
                started = time.time()
                answer, info = self.model.generate(spec, budget)
            now = int(time.time())
            self.send_json(200, {"id": f"qwen35-{now}", "object": "chat.completion",
                                 "created": now, "model": "Qwen3.5-9B",
                                 "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                                              "finish_reason": "length" if info.get("budget_exhausted") else "stop"}],
                                 "usage": {"prompt_tokens": info.get("input_tokens", 0),
                                           "completion_tokens": info.get("generated_tokens", 0)},
                                 "x_seconds": round(time.time() - started, 3)})
        except Exception as exc:
            self.send_json(400, {"error": {"type": type(exc).__name__, "message": str(exc)}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    import sys
    sys.path.insert(0, str(ROOT))
    from evaluation.models import Qwen
    print(f"Loading Qwen3.5-9B across CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES', '')}", flush=True)
    Handler.model = Qwen()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"READY http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
