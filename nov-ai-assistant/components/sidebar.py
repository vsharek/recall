"""
sidebar.py - top navigation bar + left sidebar
(new chat, conversation history, documents, model status, GPU status).
"""

from __future__ import annotations

import time
import uuid

import streamlit as st

import config
from components.ui_helpers import SystemStatus, esc, pill
from services import embedding_service

PAGES = ["Chat", "Documents", "GPU Monitor", "About"]
PAGE_ICONS = {"Chat": "💬", "Documents": "📄", "GPU Monitor": "🎛️", "About": "💡"}


# ------------------------------------------------------------------ session state
def init_state() -> None:
    ss = st.session_state
    ss.setdefault("page", "Chat")
    ss.setdefault("mode", "Auto")
    if "convos" not in ss:
        ss.convos = {}
        new_chat()


def new_chat() -> None:
    cid = uuid.uuid4().hex[:8]
    st.session_state.convos[cid] = {"title": "New chat", "messages": [], "created": time.time()}
    st.session_state.current = cid
    st.session_state.page = "Chat"


def current_convo() -> dict:
    return st.session_state.convos[st.session_state.current]


def _go(page: str) -> None:
    st.session_state.page = page


def _open(cid: str) -> None:
    st.session_state.current = cid
    st.session_state.page = "Chat"


# ------------------------------------------------------------------ top bar
def render_topbar(status: SystemStatus) -> None:
    gpu_on = status.gpu.available
    gpu_name = status.gpu.gpus[0].name if gpu_on else "no GPU detected"
    with st.container(key="topbar"):
        c1, c2, c3 = st.columns([2.6, 5.6, 1.6], vertical_alignment="center")
        c1.html(
            '<div class="nov-brand"><span class="brand-mark">VEDINC</span>'
            '<span class="brand-name">NOV <b>AI</b> ASSISTANT</span></div>'
        )
        with c2.container(key="nav", horizontal=True, horizontal_alignment="center", gap="small"):
            for page in PAGES:
                st.button(
                    f"{PAGE_ICONS[page]} {page}",
                    key=f"nav_{page}",
                    type="primary" if st.session_state.page == page else "secondary",
                    on_click=_go,
                    args=(page,),
                    width="content",
                )
        c3.html(
            f'<span class="gpu-lab {"on" if gpu_on else "off"}" title="{esc(gpu_name)}">'
            f'<span class="dot"></span>GPU LAB {"· ON" if gpu_on else "· OFF"}</span>'
        )


# ------------------------------------------------------------------ sidebar
def render_sidebar(status: SystemStatus) -> None:
    with st.sidebar:
        st.html('<p class="kicker" style="margin-top:-.4rem">✎ my notebook</p>')
        st.button("✚  New Chat", key="newchat", on_click=new_chat, width="stretch")

        # --- conversations (kept only for this browser session) ---
        convos = st.session_state.convos
        st.html(f'<div class="side-h">💬 Conversations <span class="n">{len(convos)}</span></div>')
        with st.container(key="convos"):
            for cid, c in sorted(convos.items(), key=lambda kv: -kv[1]["created"]):
                n = len([m for m in c["messages"] if m["role"] == "user"])
                st.button(
                    f"{c['title']}" + (f"  ·  {n}" if n else ""),
                    key=f"convo_{cid}",
                    type="primary" if cid == st.session_state.current else "secondary",
                    on_click=_open,
                    args=(cid,),
                    width="stretch",
                )
        st.caption("History lasts for this browser session only.")

        # --- documents ---
        try:
            docs = embedding_service.list_documents()
        except Exception as exc:  # noqa: BLE001 - never let the sidebar crash the app
            docs = []
            st.warning(f"Document store unavailable: {exc}")
        st.html(f'<div class="side-h">📄 Documents <span class="n">{len(docs)}</span></div>')
        if docs:
            st.html(
                "".join(
                    f'<div class="doc-pill"><span>📕</span><span class="nm" title="{esc(d["filename"])}">'
                    f'{esc(d["filename"])}</span><small>{d["chunks"]} chunks</small></div>'
                    for d in docs
                )
            )
        else:
            st.html('<div class="side-empty">No PDFs yet - add one in <b>Documents</b>.</div>')

        # --- model status ---
        st.html('<div class="side-h">🤖 Model</div>')
        loaded = ", ".join(f'{m["name"]} ({m["gpu_percent"]}% GPU)' for m in status.loaded) or "none (loads on first question)"
        rows = [
            ("Ollama", pill("running " + (status.ollama_version or ""), "warn" if status.is_mock else "ok")
             if status.ollama_ok else pill("not reachable", "bad")),
            ("Chat model", f'<span title="{esc(config.CHAT_MODEL)}">{esc(config.CHAT_MODEL)}</span> '
             + (pill("✓", "ok") if status.chat_model_ok else pill("missing", "bad"))),
            ("Embeddings", f'{esc(config.EMBED_MODEL)} ' + (pill("✓", "ok") if status.embed_model_ok else pill("missing", "bad"))),
            ("In memory", f'<span title="{esc(loaded)}">{esc(loaded)}</span>'),
        ]
        st.html(_card(rows))
        if status.is_mock:
            st.warning("Connected to the MOCK Ollama test server - answers are fake.", icon="🧪")
        elif not status.ollama_ok:
            st.error("Ollama is not running. On the VM: `sudo systemctl start ollama`", icon="🔌")
        elif not status.chat_model_ok:
            st.error(f"Model missing. On the VM: `ollama pull {config.CHAT_MODEL}`", icon="📦")

        # --- GPU status ---
        st.html('<div class="side-h">🎛️ GPU</div>')
        if status.gpu.available:
            g = status.gpu.gpus[0]
            rows = [
                ("GPU", pill("detected", "ok")),
                ("Model", esc(g.name)),
                ("Memory", f"{_fmt(g.memory_used_mb)} / {_fmt(g.memory_total_mb)} MB"),
                ("Busy", f"{_fmt(g.utilization_pct)} %"),
            ]
        else:
            rows = [("GPU", pill("not detected", "bad")), ("Runs on", "CPU (slower)")]
        st.html(_card(rows))
        st.html('<p class="measured" style="text-align:center;margin-top:1rem">VedInc · Nov batch · '
                'everything runs privately on this VM</p>')


def _card(rows: list[tuple[str, str]]) -> str:
    body = "".join(f'<div class="status-row"><span class="k">{k}</span><span class="v">{v}</span></div>' for k, v in rows)
    return f'<div class="status-card">{body}</div>'


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:,.0f}"
