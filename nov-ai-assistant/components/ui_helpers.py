"""
ui_helpers.py - small pieces shared by every page:
load the CSS, draw hand-drawn flow diagrams, and read cached status.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

import streamlit as st

import config
from services import gpu_service, ollama_service

CSS_FILE = config.BASE_DIR / "styles" / "custom.css"


def inject_css() -> None:
    st.html(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>")


def drawing(markup: str) -> None:
    """
    Show HTML that contains <svg> drawings.
    st.html() removes all SVG for safety, so drawings go through st.markdown instead.
    Only use this for markup WE wrote; any user/PDF text inside must go through esc() first.
    The markup is squeezed onto one line so Markdown leaves it alone.
    """
    st.markdown(" ".join(markup.split()), unsafe_allow_html=True)


def esc(text) -> str:
    """Escape text before putting it inside HTML (PDF text could contain '<script>')."""
    return html.escape(str(text), quote=True)


# ------------------------------------------------------------------ drawings
_ARROW = (
    '<svg viewBox="0 0 42 30" aria-hidden="true">'
    '<path d="M3 16 C 12 12, 24 19, 36 14"/><path d="M29 8 L37 14 L30 21"/></svg>'
)


def flow(nodes: list[tuple[str, str, str]], small: bool = False) -> str:
    """
    Build a hand-drawn flow diagram: box -> arrow -> box.
    nodes = [(emoji, label, colour_class), ...]  colour_class: '', 'hl', 'red', 'blue', 'green'
    """
    parts = []
    for i, (emoji, label, cls) in enumerate(nodes):
        if i:
            parts.append(f'<li class="flow-arrow" style="--i:{2 * i - 1}">{_ARROW}</li>')
        parts.append(
            f'<li class="flow-node {cls}" style="--i:{2 * i}"><span class="em">{emoji}</span>{esc(label)}</li>'
        )
    return f'<ul class="flow{" sm" if small else ""}">{"".join(parts)}</ul>'


def page_header(kicker: str, title: str) -> None:
    st.html(f'<p class="kicker">{esc(kicker)}</p><h2 class="page-title"><span class="scribble">{esc(title)}</span></h2>')


def pill(text: str, kind: str = "info", title: str = "") -> str:
    t = f' title="{esc(title)}"' if title else ""
    return f'<span class="pill {kind}"{t}>{esc(text)}</span>'


# ------------------------------------------------------------------ status (cached for a few seconds)
@dataclass
class SystemStatus:
    ollama_version: str | None
    models: list[str]
    chat_model_ok: bool
    embed_model_ok: bool
    loaded: list[dict]
    gpu: gpu_service.GpuStatus

    @property
    def ollama_ok(self) -> bool:
        return self.ollama_version is not None

    @property
    def is_mock(self) -> bool:
        return bool(self.ollama_version and "mock" in self.ollama_version)


@st.cache_data(ttl=5, show_spinner=False)
def get_status() -> SystemStatus:
    version = ollama_service.get_version()
    models = ollama_service.list_models() if version else []
    return SystemStatus(
        ollama_version=version,
        models=models,
        chat_model_ok=ollama_service.has_model(config.CHAT_MODEL, models),
        embed_model_ok=ollama_service.has_model(config.EMBED_MODEL, models),
        loaded=ollama_service.loaded_models() if version else [],
        gpu=gpu_service.get_gpu_status(),
    )
