"""
mock_ollama.py - a FAKE Ollama server for testing the app on a laptop with no GPU.

    python tests/mock_ollama.py            # listens on 127.0.0.1:11434

It speaks the same HTTP API as real Ollama, but its "answers" are canned text
and its "embeddings" are a simple word-hash. It reports version "0.0.0-mock"
so the app (and you) can always tell it is not the real thing.
NEVER use this for the classroom demo - use real Ollama on the Azure GPU VM.
"""

import hashlib
import json
import math
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 11434
MODELS = ["qwen3:1.7b", "nomic-embed-text:latest"]
DIM = 256


def fake_embed(text: str) -> list[float]:
    vec = [0.0] * DIM
    text = re.sub(r"^search_(document|query): ", "", text.lower())
    for word in re.findall(r"[a-z0-9]{3,}", text):
        h = int(hashlib.md5(word.encode()).hexdigest(), 16)
        vec[h % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the console quiet
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/version":
            return self._json({"version": "0.0.0-mock"})
        if self.path == "/api/tags":
            return self._json({"models": [{"name": m} for m in MODELS]})
        if self.path == "/api/ps":
            return self._json({"models": [{"name": "qwen3:1.7b", "size": 2_000_000_000, "size_vram": 0}]})
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(length) or b"{}")
        model = req.get("model", "")
        if model not in MODELS and f"{model}:latest" not in MODELS:
            return self._json({"error": f"model '{model}' not found"}, 404)

        if self.path == "/api/embed":
            inputs = req["input"] if isinstance(req["input"], list) else [req["input"]]
            return self._json({"model": model, "embeddings": [fake_embed(t) for t in inputs]})

        if self.path == "/api/chat":
            msgs = req.get("messages", [])
            system = next((m["content"] for m in msgs if m["role"] == "system"), "")
            question = msgs[-1]["content"] if msgs else ""
            if "SOURCES:" in system:
                answer = f"(mock) Based on the uploaded document, here is the answer to: {question} [1]"
            else:
                answer = f"(mock) This is a pretend answer to: **{question}**. Real answers come from Ollama on the GPU VM."
            words = answer.split(" ")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            start = time.time()
            if req.get("think"):
                self.wfile.write((json.dumps({"message": {"role": "assistant", "content": "", "thinking": "Let me think... "}, "done": False}) + "\n").encode())
            for w in words:
                chunk = {"message": {"role": "assistant", "content": w + " "}, "done": False}
                self.wfile.write((json.dumps(chunk) + "\n").encode())
                self.wfile.flush()
                time.sleep(0.03)
            dur = int((time.time() - start) * 1e9)
            done = {"message": {"role": "assistant", "content": ""}, "done": True,
                    "total_duration": dur, "load_duration": 1_000_000, "prompt_eval_count": 20,
                    "prompt_eval_duration": 5_000_000, "eval_count": len(words), "eval_duration": dur}
            self.wfile.write((json.dumps(done) + "\n").encode())
            return
        self._json({"error": "not found"}, 404)


if __name__ == "__main__":
    print(f"MOCK Ollama listening on http://127.0.0.1:{PORT} (not a real model!)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
