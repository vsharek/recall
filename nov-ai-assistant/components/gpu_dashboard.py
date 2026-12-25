"""
gpu_dashboard.py - live GPU numbers from nvidia-smi + a measured speed test.

All numbers on this page are MEASURED on this VM. Nothing is estimated or faked.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime

import streamlit as st

import config
from components.ui_helpers import drawing, esc, page_header, pill
from services import gpu_service, ollama_service
from services.ollama_service import OllamaError

HISTORY = 60  # samples kept for the little chart
BENCH_PROMPT = "In about 120 words, explain to a beginner why GPUs are good at running AI models."


def render(status) -> None:
    ss = st.session_state
    ss.setdefault("util_hist", [])
    ss.setdefault("bench", [])

    page_header("Phase 5 · watch the GPU do the work", "🎛️ GPU Monitor")
    st.html(
        '<div class="sticky blue">Heads-up: a small model like qwen3:1.7b answers a short question in a second '
        "or two, so GPU utilization may only spike briefly - or look low. That's normal! "
        "Longer answers (or the speed test below) keep the GPU busy for longer.</div>"
    )

    live = st.toggle("🔴 Live refresh every 2 seconds", value=True, key="gpu_live")
    st.fragment(run_every=2 if live else None)(_live_panel)()

    _how_to_demo()
    _benchmark(status)


# ------------------------------------------------------------------ live panel
def _live_panel() -> None:
    gpu = gpu_service.get_gpu_status()
    version = ollama_service.get_version()
    loaded = ollama_service.loaded_models() if version else []
    hist = st.session_state.util_hist

    if not gpu.available:
        hist.clear()
        st.html(
            '<div class="board no-gpu"><span class="stamp" style="float:right">NO GPU</span>'
            '<p class="note red">GPU not detected</p>'
            f"<p>{esc(gpu.message)}</p>"
            "<p><b>Try on the VM:</b></p><pre style='white-space:pre-wrap'>"
            "nvidia-smi                       # does the driver work?\n"
            "lspci | grep -i nvidia           # is a GPU attached to the VM?\n"
            "sudo ubuntu-drivers install && sudo reboot   # install the driver\n"
            "mokutil --sb-state               # Secure Boot can block the driver</pre>"
            "<p>No numbers are shown because we never display fake GPU data.</p></div>"
        )
    else:
        g = gpu.gpus[0]
        if g.utilization_pct is not None:
            hist.append(g.utilization_pct)
            del hist[:-HISTORY]
        mem_pct = (100 * g.memory_used_mb / g.memory_total_mb) if g.memory_total_mb and g.memory_used_mb is not None else None
        cards = [
            _stat("GPU", "🎮", f'<span style="font-size:1.6rem">{esc(g.name)}</span>', "green",
                  f'{pill("detected", "ok")} <span class="measured">driver {esc(g.driver_version)}</span>'),
            _stat("Utilization", "⚡", f"{_n(g.utilization_pct)}<small>%</small>", "red", _meter(g.utilization_pct, "red")),
            _stat("GPU memory used", "🧠",
                  f"{_n(g.memory_used_mb)}<small> / {_n(g.memory_total_mb)} MB</small>", "blue", _meter(mem_pct)),
            _stat("Temperature", "🌡️", f"{_n(g.temperature_c)}<small>°C</small>", "",
                  _meter(g.temperature_c, "yellow") if g.temperature_c is not None else '<span class="measured">not reported</span>'),
        ]
        st.html(f'<div class="gpu-grid">{"".join(cards)}</div>')
        if len(gpu.gpus) > 1:
            st.caption(f"This VM has {len(gpu.gpus)} GPUs - showing GPU 0.")

    # Ollama + model cards (shown with or without a GPU)
    if version:
        ollama_card = _stat("Ollama service", "🦙", "running", "green", f'<span class="measured">version {esc(version)}</span>')
    else:
        ollama_card = _stat("Ollama service", "🦙", "stopped", "red", '<span class="measured">sudo systemctl start ollama</span>')
    if loaded:
        m = loaded[0]
        where = pill(f"{m['gpu_percent']}% on GPU", "ok" if m["gpu_percent"] >= 90 else "warn" if m["gpu_percent"] else "bad")
        model_card = _stat("Model in memory", "📦", f'<span style="font-size:1.5rem">{esc(m["name"])}</span>', "blue",
                           f'{where} <span class="measured">{m["size_gb"]:.1f} GB</span>')
    else:
        model_card = _stat("Model in memory", "📦", '<span style="font-size:1.5rem">none</span>', "",
                           '<span class="measured">Ollama loads it on the first question and unloads it after ~5 idle minutes</span>')
    chart = _spark(hist) if gpu.available else ""
    drawing(f'<div class="gpu-grid">{ollama_card}{model_card}</div>{chart}')
    st.caption(f"Last read from nvidia-smi and Ollama at {datetime.now():%H:%M:%S}")


def _stat(label, icon, value, colour, extra="") -> str:
    return (f'<div class="stat {colour}"><span class="ic">{icon}</span><div class="lbl">{label}</div>'
            f'<div class="val">{value}</div>{extra}</div>')


def _meter(pct, colour="") -> str:
    width = 0 if pct is None else max(0, min(100, pct))
    return f'<div class="meter {colour}"><i style="width:{width:.0f}%"></i></div>'


def _n(v) -> str:
    return "n/a" if v is None else f"{v:,.0f}"


def _spark(values: list[float]) -> str:
    """A tiny hand-drawn style line chart of GPU utilization (last ~2 minutes)."""
    if len(values) < 2:
        return '<p class="measured">Collecting utilization samples for the chart…</p>'
    w, h, pad = 600, 90, 6
    step = (w - 2 * pad) / (HISTORY - 1)
    x0 = w - pad - step * (len(values) - 1)
    pts = [(x0 + i * step, h - pad - (v / 100) * (h - 2 * pad)) for i, v in enumerate(values)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    area = f"{pts[0][0]:.1f},{h - pad} {line} {pts[-1][0]:.1f},{h - pad}"
    return (
        '<div class="board" style="padding:.6rem 1rem .4rem"><div class="lbl" style="font-family:var(--hand);'
        'font-weight:700;font-size:1.3rem;color:var(--ink-soft)">GPU utilization - last 2 minutes (measured)</div>'
        f'<svg class="spark" viewBox="0 0 {w} {h}" preserveAspectRatio="none">'
        f'<line class="ax" x1="0" y1="{pad}" x2="{w}" y2="{pad}"/><line class="ax" x1="0" y1="{h - pad}" x2="{w}" y2="{h - pad}"/>'
        f'<polygon class="ar" points="{area}"/><polyline class="ln" points="{line}"/>'
        f'<text x="4" y="18">100%</text><text x="4" y="{h - 10}">0%</text></svg></div>'
    )


# ------------------------------------------------------------------ demo steps
def _how_to_demo() -> None:
    with st.expander("🧑‍🏫 Classroom demo: watch the GPU while the model answers", expanded=False):
        st.html(
            '<ol class="steps">'
            '<li><span class="pn">1</span>Open this GPU Monitor and keep “Live refresh” on.</li>'
            '<li><span class="pn">2</span>Open a second browser tab at <code>http://localhost:8501</code> and go to Chat.</li>'
            '<li><span class="pn">3</span>Ask for something long, e.g. “Write a 300-word story about a GPU”.</li>'
            '<li><span class="pn">4</span>Switch back here: utilization jumps while words are being generated.</li>'
            '<li><span class="pn">5</span>GPU memory stays high while the model is loaded (~5 min after the last question).</li>'
            '<li><span class="pn">6</span>Run the speed test below to compare the GPU with the CPU.</li>'
            "</ol>"
        )
        st.markdown("Or watch from the VM terminal (refreshes every second):")
        st.code("watch -n 1 nvidia-smi", language="bash")


# ------------------------------------------------------------------ benchmark
def _benchmark(status) -> None:
    st.html('<p class="note">⏱️ Speed test - measured on this VM</p>')
    st.markdown(
        f"Sends the same prompt to **{config.CHAT_MODEL}** and measures how fast it writes. "
        "The **CPU** run forces Ollama to keep the model off the GPU (`num_gpu = 0`) so you can compare."
    )
    with st.container(key="benchbar"):
        c1, c2, c3 = st.columns([1, 1, 1])
        run_gpu = c1.button("🎮 Run on GPU", type="primary", width="stretch",
                            disabled=not status.chat_model_ok or not status.gpu.available,
                            help=None if status.gpu.available else "No GPU detected on this machine")
        run_cpu = c2.button("🐢 Run on CPU (slower)", width="stretch", disabled=not status.chat_model_ok)
        if c3.button("🧽 Clear results", width="stretch", disabled=not st.session_state.bench):
            st.session_state.bench.clear()
            st.rerun()
    if not status.chat_model_ok:
        st.info(f"The speed test needs the model `{config.CHAT_MODEL}`. On the VM: `ollama pull {config.CHAT_MODEL}`")

    if run_gpu or run_cpu:
        device = "GPU" if run_gpu else "CPU"
        if device == "CPU":
            st.caption("The CPU run reloads the model into normal RAM first. Your next chat question will reload it onto the GPU.")
        with st.spinner(f"Running on the {device}… (the CPU can take a minute)"):
            st.session_state.bench.insert(0, _run_bench(device))
        st.rerun()

    rows = st.session_state.bench
    if rows:
        body = "".join(
            f"<tr><td>{r['device']}</td>"
            + (f"<td class='big'>{r['tps']:.1f}</td><td>{r['tokens']}</td><td>{r['gen_s']:.2f} s</td>"
               f"<td>{r['load_s']:.2f} s</td><td>{r['peak_util']}</td><td>{r['when']}</td>"
               if not r.get("error") else f"<td colspan='6'>{esc(r['error'])}</td>")
            + "</tr>"
            for r in rows
        )
        st.html(
            "<table class='bench'><tr><th>Ran on</th><th>Tokens / second</th><th>Tokens</th>"
            "<th>Writing time</th><th>Model load</th><th>Peak GPU util*</th><th>Time</th></tr>"
            f"{body}</table>"
            "<p class='measured'>All values are <b>measured</b> by Ollama during these runs (not estimates). "
            "Tokens/second excludes model loading. *Peak GPU utilization is sampled from nvidia-smi "
            "every 0.5 s while the model writes, so very short spikes can be missed. "
            "Results vary with prompt length, answer length and other users on the VM.</p>"
        )
        gpu_runs = [r["tps"] for r in rows if r["device"] == "GPU" and not r.get("error")]
        cpu_runs = [r["tps"] for r in rows if r["device"] == "CPU" and not r.get("error")]
        if gpu_runs and cpu_runs and min(cpu_runs) > 0:
            ratio = max(gpu_runs) / max(cpu_runs)
            st.html(f'<div class="sticky pink">In your own test the GPU wrote <span class="hl">{ratio:.1f}× faster</span> '
                    "than the CPU. That is why AI runs on GPUs!</div>")


def _run_bench(device: str) -> dict:
    options = {"temperature": 0, "num_predict": 200, "seed": 7}
    if device == "CPU":
        options["num_gpu"] = 0
    samples: list[float] = []
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            s = gpu_service.get_gpu_status()
            if s.available and s.gpus[0].utilization_pct is not None:
                samples.append(s.gpus[0].utilization_pct)
            stop.wait(0.5)

    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    try:
        _, stats = ollama_service.chat_once([{"role": "user", "content": BENCH_PROMPT}], options=options)
        result = {
            "device": device,
            "tps": stats.get("tokens_per_s", 0.0),
            "tokens": stats.get("output_tokens", 0),
            "gen_s": stats.get("output_s", 0.0),
            "load_s": stats.get("load_s", 0.0),
        }
    except OllamaError as exc:
        result = {"device": device, "error": str(exc)}
    finally:
        stop.set()
        t.join(timeout=2)
    result["peak_util"] = f"{max(samples):.0f}%" if samples else "n/a"
    result["when"] = f"{datetime.now():%H:%M:%S}"
    return result
