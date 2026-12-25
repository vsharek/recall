"""
ollama_service.py - how our Python app talks to the AI model.

Ollama runs on the VM and offers a small HTTP API on http://127.0.0.1:11434.
We send it JSON with `requests`, exactly like calling any other web API:

    POST /api/chat    -> the model writes an answer (streamed word by word)
    POST /api/embed   -> the embedding model turns text into numbers (vectors)
    GET  /api/ps      -> which models are loaded right now, and how much is on the GPU
    GET  /api/tags    -> which models are downloaded
    GET  /api/version -> is Ollama alive?
"""

from __future__ import annotations

import json
import re
from typing import Iterator

import requests

import config


class OllamaError(Exception):
    """An error with a message that is safe and friendly to show to students."""


def _friendly(exc: Exception) -> OllamaError:
    if isinstance(exc, requests.ConnectionError):
        return OllamaError(
            "I can't reach Ollama at " + config.OLLAMA_URL + ". "
            "Is it running? On the VM try:  sudo systemctl start ollama"
        )
    if isinstance(exc, requests.Timeout):
        return OllamaError(
            "Ollama took too long to answer. The model may still be loading - try again in a moment."
        )
    return OllamaError(f"Unexpected problem talking to Ollama: {exc}")


def _check(resp: requests.Response, model: str | None = None) -> None:
    """Turn Ollama HTTP errors into friendly messages."""
    if resp.ok:
        return
    try:
        detail = resp.json().get("error", resp.text)
    except ValueError:
        detail = resp.text
    if resp.status_code == 404 and model:
        raise OllamaError(
            f"The model '{model}' is not downloaded yet. On the VM run:  ollama pull {model}"
        )
    raise OllamaError(f"Ollama returned an error ({resp.status_code}): {detail}")


# ------------------------------------------------------------------ status
def get_version() -> str | None:
    """Return Ollama's version, or None if Ollama is not reachable."""
    try:
        r = requests.get(f"{config.OLLAMA_URL}/api/version", timeout=3)
        r.raise_for_status()
        return r.json().get("version", "unknown")
    except (requests.RequestException, ValueError):
        return None


def list_models() -> list[str]:
    """Names of all downloaded models, e.g. ['qwen3:1.7b', 'nomic-embed-text:latest']."""
    try:
        r = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except (requests.RequestException, ValueError, KeyError):
        return []


def has_model(name: str, models: list[str] | None = None) -> bool:
    models = list_models() if models is None else models
    return name in models or f"{name}:latest" in models


def loaded_models() -> list[dict]:
    """
    Models currently loaded in memory (GET /api/ps).
    size_vram / size tells us how much of the model sits in GPU memory.
    """
    try:
        r = requests.get(f"{config.OLLAMA_URL}/api/ps", timeout=3)
        r.raise_for_status()
    except (requests.RequestException, ValueError):
        return []
    out = []
    for m in r.json().get("models", []):
        size = m.get("size") or 0
        vram = m.get("size_vram") or 0
        out.append(
            {
                "name": m.get("name", "?"),
                "size_gb": size / 1e9,
                "vram_gb": vram / 1e9,
                "gpu_percent": round(100 * vram / size) if size else 0,
            }
        )
    return out


# ------------------------------------------------------------------ chat
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def chat_stream(
    messages: list[dict],
    model: str | None = None,
    options: dict | None = None,
) -> Iterator[tuple[str, object]]:
    """
    Send a conversation to the model and stream the answer back.

    `messages` looks like:
        [{"role": "system", "content": "..."},
         {"role": "user", "content": "What is a GPU?"}]

    Yields events:
        ("thinking", "text")  - the model's private reasoning (only if MODEL_THINKING=true)
        ("content",  "text")  - the next piece of the answer
        ("done",     {stats}) - timing numbers measured by Ollama
    """
    model = model or config.CHAT_MODEL
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "think": config.MODEL_THINKING,
    }
    if options:
        payload["options"] = options

    try:
        resp = requests.post(
            f"{config.OLLAMA_URL}/api/chat",
            json=payload,
            stream=True,
            timeout=(5, config.REQUEST_TIMEOUT),
        )
    except requests.RequestException as exc:
        raise _friendly(exc) from exc

    with resp:
        _check(resp, model)
        # Older Ollama versions ignore "think" and put <think>...</think> inside
        # the answer. We hide those tags so students only see the final answer.
        in_think_tag = False
        try:
            for line in resp.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if data.get("error"):
                    raise OllamaError(f"The model stopped with an error: {data['error']}")
                msg = data.get("message", {})
                if msg.get("thinking"):
                    yield ("thinking", msg["thinking"])
                buf, text = msg.get("content", ""), ""
                while buf:  # remove anything between <think> and </think>
                    tag = "</think>" if in_think_tag else "<think>"
                    i = buf.find(tag)
                    if i == -1:
                        text += "" if in_think_tag else buf
                        break
                    text += "" if in_think_tag else buf[:i]
                    buf = buf[i + len(tag):]
                    in_think_tag = not in_think_tag
                if text:
                    yield ("content", text)
                if data.get("done"):
                    yield ("done", _stats(data))
        except requests.RequestException as exc:
            raise _friendly(exc) from exc


def _stats(data: dict) -> dict:
    """Convert Ollama's nanosecond timings into easy numbers."""
    ns = 1e9
    eval_count = data.get("eval_count", 0)
    eval_dur = data.get("eval_duration", 0) / ns
    return {
        "total_s": data.get("total_duration", 0) / ns,
        "load_s": data.get("load_duration", 0) / ns,
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "prompt_s": data.get("prompt_eval_duration", 0) / ns,
        "output_tokens": eval_count,
        "output_s": eval_dur,
        "tokens_per_s": (eval_count / eval_dur) if eval_dur else 0.0,
    }


def chat_once(messages: list[dict], model: str | None = None, options: dict | None = None) -> tuple[str, dict]:
    """Non-streaming helper: returns (full_answer, stats)."""
    parts, stats = [], {}
    for kind, value in chat_stream(messages, model=model, options=options):
        if kind == "content":
            parts.append(value)
        elif kind == "done":
            stats = value
    return _THINK_RE.sub("", "".join(parts)).strip(), stats


# ------------------------------------------------------------------ embeddings
def embed(texts: list[str], model: str | None = None) -> list[list[float]]:
    """
    Turn a list of texts into embedding vectors (lists of numbers).
    Texts with similar meaning get vectors that are close together.
    """
    model = model or config.EMBED_MODEL
    if not texts:
        return []
    try:
        r = requests.post(
            f"{config.OLLAMA_URL}/api/embed",
            json={"model": model, "input": texts},
            timeout=(5, config.REQUEST_TIMEOUT),
        )
    except requests.RequestException as exc:
        raise _friendly(exc) from exc
    _check(r, model)
    vectors = r.json().get("embeddings")
    if not vectors or len(vectors) != len(texts):
        raise OllamaError("The embedding model returned an unexpected answer.")
    return vectors
