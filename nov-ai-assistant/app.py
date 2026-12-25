"""
app.py - Nov AI Assistant (VedInc GPU Lab)

Start it with:   streamlit run app.py      (or: bash scripts/start_app.sh)

    browser --> Streamlit (this file) --> Ollama API (127.0.0.1:11434) --> LLM on the GPU
"""

import streamlit as st

st.set_page_config(
    page_title="Nov AI Assistant · VedInc GPU Lab",
    page_icon="📓",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, folded away on phones,
)

from components import about_ui, chat_ui, document_ui, gpu_dashboard  # noqa: E402
from components.sidebar import init_state, render_sidebar, render_topbar  # noqa: E402
from components.ui_helpers import get_status, inject_css  # noqa: E402

inject_css()
init_state()

status = get_status()  # Ollama + models + GPU, cached for 5 seconds
render_topbar(status)
render_sidebar(status)

PAGES = {
    "Chat": chat_ui.render,
    "Documents": document_ui.render,
    "GPU Monitor": gpu_dashboard.render,
    "About": about_ui.render,
}
PAGES.get(st.session_state.page, chat_ui.render)(status)
