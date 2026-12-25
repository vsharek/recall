"""
about_ui.py - the "teach me" page: GPU VM, Ollama, LLM, RAG and how this app works.
"""

from __future__ import annotations

import streamlit as st

import config
from components.ui_helpers import drawing, flow, page_header

CONCEPTS = [
    ("🖥️", "What is a GPU VM?",
     "A <b>GPU VM</b> is a normal Azure virtual machine with a graphics card (GPU) attached. "
     "A CPU has a few very smart cores that do one thing after another. A GPU has "
     "<b>thousands of small cores</b> that do many simple maths jobs at the same time.",
     "<b>Example:</b> Our VM size <code>Standard_NC4as_T4_v3</code> = 4 CPU cores + 1 NVIDIA T4 GPU "
     "with 16 GB of its own fast memory (VRAM)."),
    ("🧮", "Why do AI models need GPUs?",
     "An AI model is a huge pile of numbers. Writing <b>one word</b> means multiplying millions of them. "
     "Those multiplications don't depend on each other, so a GPU can do them <b>in parallel</b>. "
     "A CPU has to queue them up.",
     "<b>Analogy:</b> a CPU is 4 professors solving sums; a GPU is 2,500 students each doing one sum at once."),
    ("🦙", "What is Ollama?",
     "<b>Ollama</b> is free software that downloads open-source AI models and runs them. It finds the GPU "
     "automatically, and our Python app talks to it through a small web API on "
     "<code>127.0.0.1:11434</code> (reachable only from inside the VM).",
     "<b>Try it:</b> <code>ollama run qwen3:1.7b</code> in the VM terminal, or <code>ollama ps</code> to see if it uses the GPU."),
    ("🧠", "What is an LLM?",
     "A <b>Large Language Model</b> learned from huge amounts of text to predict the <b>next word</b> (token). "
     "It repeats that again and again, very fast, to write a whole answer. "
     f"We use <code>{config.CHAT_MODEL}</code>: 1.7 billion numbers (\"parameters\"), small enough for a T4 GPU.",
     "<b>Remember:</b> an LLM only knows what it learned during training. It can sound confident and still be wrong."),
    ("📚", "What is RAG?",
     "<b>Retrieval-Augmented Generation</b>: before answering, we <b>search your PDFs</b> for the pieces that "
     "match the question and paste them into the prompt. The model answers from those pieces and we show "
     "which file and page they came from.",
     "<b>Why?</b> The model never read your PDF. RAG gives it the right pages at the right moment, without retraining."),
    ("🔢", "What is an embedding?",
     "An <b>embedding</b> turns text into a list of numbers that captures its <b>meaning</b>. Texts that mean "
     f"similar things get similar numbers. <code>{config.EMBED_MODEL}</code> makes them; ChromaDB stores and searches them.",
     "<b>Example:</b> “VM cost” and “how much does the server charge” land close together even with different words."),
]

STEPS = [
    "You type a question in the browser (through the SSH tunnel).",
    "Streamlit (Python) receives it on the VM.",
    "In Auto/Documents mode, the question is embedded and ChromaDB finds matching PDF chunks.",
    "Python builds the prompt: instructions + matching chunks + your question.",
    "Python sends it to Ollama with an HTTP POST to /api/chat.",
    "Ollama runs the LLM on the GPU and streams the answer back word by word.",
    "Streamlit shows the answer, speed and sources. Nothing leaves the VM.",
]

VM_DRAWING = """
<svg viewBox="0 0 900 330" class="drawing" role="img" aria-label="Diagram: laptop connects through an SSH tunnel to the Azure GPU VM running Streamlit, Ollama, ChromaDB and the GPU">
  <defs>
    <filter id="rough"><feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="2" seed="7" result="n"/>
      <feDisplacementMap in="SourceGraphic" in2="n" scale="2.4" xChannelSelector="R" yChannelSelector="G"/></filter>
    <marker id="ah" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="9" markerHeight="9" orient="auto-start-reverse">
      <path d="M1.5 1.5 L10.5 6 L1.5 10.5" fill="none" stroke="#1c1f26" stroke-width="2" stroke-linecap="round"/></marker>
  </defs>
  <g filter="url(#rough)" fill="none" stroke="#1c1f26" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
    <rect x="18" y="110" width="150" height="100" rx="14" fill="#fffefb"/>
    <rect x="252" y="24" width="630" height="290" rx="26" fill="#e1e9ff" stroke="#1d4ed8" stroke-dasharray="12 8"/>
    <rect x="290" y="110" width="160" height="96" rx="14" fill="#fffefb"/>
    <rect x="510" y="110" width="160" height="96" rx="14" fill="#fff4bf"/>
    <rect x="720" y="110" width="140" height="96" rx="14" fill="#fde4e1" stroke="#d62828"/>
    <rect x="510" y="236" width="160" height="62" rx="14" fill="#fffefb"/>
    <path d="M170 160 C 210 150, 240 170, 286 158" marker-end="url(#ah)" stroke-dasharray="9 7"/>
    <path d="M452 158 C 475 150, 485 166, 506 158" marker-end="url(#ah)"/>
    <path d="M672 158 C 690 150, 700 166, 716 158" marker-end="url(#ah)"/>
    <path d="M370 208 C 380 250, 440 268, 506 266" marker-end="url(#ah)"/>
  </g>
  <g font-family="Caveat, cursive" font-weight="700" text-anchor="middle" fill="#1c1f26">
    <text x="93" y="150" font-size="34">💻</text><text x="93" y="186" font-size="22">your browser</text>
    <text x="93" y="236" font-size="18" fill="#585e6b">localhost:8501</text>
    <text x="228" y="140" font-size="18" fill="#585e6b">SSH tunnel</text>
    <text x="567" y="56" font-size="26" fill="#1d4ed8">Azure GPU VM (Ubuntu 22.04)</text>
    <text x="370" y="148" font-size="24">🐍 Streamlit</text><text x="370" y="178" font-size="18" fill="#585e6b">app.py · :8501</text>
    <text x="590" y="148" font-size="24">🦙 Ollama</text><text x="590" y="178" font-size="18" fill="#585e6b">127.0.0.1:11434</text>
    <text x="790" y="148" font-size="24" fill="#d62828">🎮 GPU</text><text x="790" y="178" font-size="18" fill="#d62828">runs the LLM</text>
    <text x="590" y="274" font-size="22">🗄️ ChromaDB</text>
    <text x="440" y="292" font-size="17" fill="#585e6b">PDF chunks</text>
    <text x="790" y="250" font-size="18" fill="#22844d">port 11434 never</text><text x="790" y="272" font-size="18" fill="#22844d">opened to internet</text>
  </g>
</svg>
"""


def render(status) -> None:
    page_header("the big picture, in plain English", "💡 About Nov AI Assistant")
    drawing(
        '<div class="board tape" style="padding-top:1.4rem">' + VM_DRAWING +
        '<p class="measured" style="text-align:center;margin:.3rem 0 0">Everything inside the dashed box runs on '
        "one Azure VM. The only door in is SSH (port 22), and the app is reached through the SSH tunnel.</p></div>"
    )

    st.html('<p class="note">Key ideas - click a card to open it</p>')
    cards = "".join(
        f'<details class="term"><summary><span class="em">{em}</span><span class="t">{title}</span>'
        f'<span class="hint">open</span></summary><div class="body"><p>{body}</p><p class="ex">{ex}</p></div></details>'
        for em, title, body, ex in CONCEPTS
    )
    st.html(f'<div class="concepts">{cards}</div>')

    st.html('<p class="note">How a normal question flows</p>')
    drawing('<div class="board">' + flow([
        ("🧑‍🎓", "question", ""), ("🐍", "Streamlit", "blue"), ("📮", "POST /api/chat", "hl"),
        ("🦙", "Ollama", ""), ("🎮", "GPU", "red"), ("💬", "streamed answer", "green"),
    ], small=True) + "</div>")

    st.html('<p class="note red">How a document question flows (RAG)</p>')
    drawing('<div class="board">' + flow([
        ("❓", "question", ""), ("🔢", "embed it", "blue"), ("🗄️", "ChromaDB search", "hl"),
        ("📑", "top chunks", ""), ("🧾", "prompt + sources", "hl"), ("🎮", "LLM on GPU", "red"),
        ("📎", "answer + page refs", "green"),
    ], small=True) + "</div>")

    st.html('<p class="note">How this app works, step by step</p>')
    st.html('<ol class="steps">' + "".join(
        f'<li><span class="pn">{i}</span>{s}</li>' for i, s in enumerate(STEPS, start=1)) + "</ol>")

    with st.expander("🗂️ Which file does what? (for the curious)"):
        st.markdown(
            "| File | Job |\n|---|---|\n"
            "| `app.py` | Starts the app and decides which page to show |\n"
            "| `config.py` | All settings (model names, chunk size, …) |\n"
            "| `services/ollama_service.py` | Talks to Ollama over HTTP |\n"
            "| `services/gpu_service.py` | Reads live numbers from `nvidia-smi` |\n"
            "| `services/pdf_service.py` | Checks PDFs, extracts text, makes chunks |\n"
            "| `services/embedding_service.py` | Embeddings + ChromaDB storage and search |\n"
            "| `services/rag_service.py` | Decides: normal chat, document answer, or honest *not found* |\n"
            "| `components/*.py` | The pages and sidebar you see |\n"
            "| `styles/custom.css` | The notebook look |"
        )
    st.html('<div style="text-align:center;margin:1.4rem 0"><span class="stamp green">100% open source · runs on your VM</span></div>')
