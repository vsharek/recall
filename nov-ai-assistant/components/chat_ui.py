"""
chat_ui.py - the chat page: welcome screen, suggested questions,
chat bubbles, streaming answers, sources and speed numbers.
"""

from __future__ import annotations

import streamlit as st

from components.sidebar import current_convo
from components.ui_helpers import drawing, esc, flow, pill
from services import rag_service
from services.ollama_service import OllamaError, chat_stream

USER_AVATAR = "🧑‍🎓"
AI_AVATAR = "🤖"
MODES = {"Auto": "auto", "Documents": "docs", "General": "general"}
SUGGESTIONS = [
    "Explain Azure Virtual Networks.",
    "Why do AI models need GPUs?",
    "Explain CPU vs GPU.",
    "What is an LLM?",
]
THINKING_HTML = (
    '<div class="thinking">{label} <span class="dots"><i></i><i></i><i></i></span></div>'
)


# ------------------------------------------------------------------ callbacks
def _ask(question: str) -> None:
    """Add the user's question to the conversation; the answer is generated on this run."""
    question = (question or "").strip()
    if not question:
        return
    convo = current_convo()
    if convo["title"] == "New chat":
        convo["title"] = question[:38] + ("…" if len(question) > 38 else "")
    convo["messages"].append({"role": "user", "content": question})
    st.session_state.pending = st.session_state.current


def _on_submit() -> None:
    _ask(st.session_state.get("chat_box", ""))


def _clear() -> None:
    convo = current_convo()
    convo["messages"].clear()
    convo["title"] = "New chat"
    st.session_state.pop("pending", None)


# ------------------------------------------------------------------ page
def render(status) -> None:
    convo = current_convo()
    msgs = convo["messages"]

    # Toolbar: answer mode + clear button
    with st.container(key="chatbar"):
        c1, c2 = st.columns([5, 1.3], vertical_alignment="center")
        c1.radio(
            "Answer from",
            list(MODES),
            key="mode",
            horizontal=True,
            help="Auto = use your PDFs when they match the question, otherwise general knowledge. "
            "Documents = only your PDFs. General = never look at PDFs.",
        )
        c2.button("🧽 Clear chat", on_click=_clear, disabled=not msgs, width="stretch")

    if not status.ollama_ok:
        st.error(
            "**Ollama is not reachable**, so I can't answer yet.\n\n"
            "On the Azure VM run `sudo systemctl start ollama`, then `bash scripts/check_gpu.sh`.",
            icon="🔌",
        )
    elif status.is_mock:
        st.warning("You are connected to the **mock** test server - answers are fake. Use real Ollama for class.", icon="🧪")

    if not msgs:
        _welcome()

    for m in msgs:
        _render_message(m)

    st.chat_input(
        "Ask Nov anything…  e.g. What does a GPU do?",
        key="chat_box",
        on_submit=_on_submit,
        submit_mode="disable",
        max_chars=4000,
    )

    # Generate an answer if the last message is an unanswered question.
    if st.session_state.get("pending") == st.session_state.current and msgs and msgs[-1]["role"] == "user":
        _answer(msgs)
        st.session_state.pop("pending", None)
        st.rerun()  # refresh the sidebar (conversation title, loaded model)


def _welcome() -> None:
    st.html(
        '<div class="welcome">'
        '<span class="doodle" style="left:2%;top:10px;font-size:2.6rem;--rot:-12deg">✏️</span>'
        '<span class="doodle" style="right:4%;top:0;font-size:2.4rem;--rot:10deg">💡</span>'
        '<span class="doodle" style="right:12%;top:120px;font-size:2rem;--rot:-6deg">⚡</span>'
        '<p class="kicker">hello, future AI engineer!</p>'
        '<h1>Welcome to <span class="hl">Nov AI Assistant</span>!</h1>'
        '<p class="sub"><span>ask a question</span> → <span>the GPU thinks</span> → <span>you learn</span></p>'
        '</div>'
    )
    drawing(
        '<div class="board tape" style="padding-top:1.4rem">'
        + flow([
            ("🧑‍🎓", "You (browser)", ""),
            ("🐍", "Streamlit app", "blue"),
            ("🦙", "Ollama API", "hl"),
            ("🎮", "GPU runs the LLM", "red"),
            ("💬", "Answer", "green"),
        ])
        + '<p class="center measured" style="text-align:center;margin:0">Every word of the answer is '
        "generated right here on the Azure GPU VM - no paid AI API, no data leaves the VM.</p></div>"
    )
    st.html('<p class="suggest-h">✎ not sure what to ask? pick a sticky note:</p>')
    with st.container(key="suggest"):
        cols = st.columns(4)
        for col, q in zip(cols, SUGGESTIONS):
            col.button(q, key=f"sugg_{q}", on_click=_ask, args=(q,), width="stretch")


# ------------------------------------------------------------------ messages
def _render_message(m: dict) -> None:
    avatar = USER_AVATAR if m["role"] == "user" else AI_AVATAR
    with st.chat_message(m["role"], avatar=avatar):
        if m["role"] == "user":
            st.html('<span class="u-mark"></span>')  # lets the CSS colour user bubbles
        if m.get("kind") == "error":
            st.error(m["content"], icon="⚠️")
        else:
            st.markdown(m["content"])
        if m["role"] == "assistant":
            if m.get("thinking"):
                with st.expander("🧠 How the model thought about it"):
                    st.markdown(m["thinking"])
            _render_meta(m)


def _render_meta(m: dict) -> None:
    chips = []
    kind = m.get("kind")
    if m.get("note"):
        icon = {"rag": "📄", "refuse": "🔎", "error": "⚠️"}.get(kind, "💬")
        chips.append(pill(f"{icon} {m['note']}", "info" if kind != "error" else "bad"))
    stats = m.get("stats")
    if stats and stats.get("output_tokens"):
        chips.append(
            pill(
                f"⚡ {stats['tokens_per_s']:.1f} tokens/s · {stats['total_s']:.1f} s",
                "ok",
                title=f"Measured by Ollama: {stats['output_tokens']} tokens generated in "
                f"{stats['output_s']:.2f}s, prompt {stats['prompt_tokens']} tokens, "
                f"model load {stats['load_s']:.2f}s",
            )
        )
    html_parts = [f'<div class="msg-meta">{"".join(chips)}</div>'] if chips else []

    sources = m.get("sources") or []
    if sources:
        if kind == "refuse":
            head = "Closest sections I checked (not a good enough match):"
        elif m.get("not_found"):
            head = "Sections I checked (the answer was not in them):"
        else:
            head = "Sources - from your uploaded PDFs:"
        rows = []
        for s in sources:
            cited = s.get("cited")
            snippet = s["text"][:180].replace("\n", " ") + ("…" if len(s["text"]) > 180 else "")
            rows.append(
                f'<div class="src{" cited" if cited else ""}"><span class="n">{s["n"]}</span><div>'
                f'<b>{esc(s["filename"])}</b> · page {s["page"]} · {s["relevance"]}% match'
                f'{" · <b class=red>cited</b>" if cited else ""}'
                f'<span class="snip">“{esc(snippet)}”</span></div></div>'
            )
        html_parts.append(f'<div class="sources"><div class="sh">📎 {head}</div>{"".join(rows)}</div>')
    if html_parts:
        st.html("".join(html_parts))


# ------------------------------------------------------------------ generate
def _answer(msgs: list[dict]) -> None:
    question = msgs[-1]["content"]
    history = [m for m in msgs[:-1] if m.get("kind") not in ("error", "refuse")]
    mode = MODES.get(st.session_state.mode, "auto")
    result: dict = {"role": "assistant", "content": "", "kind": "chat"}

    with st.chat_message("assistant", avatar=AI_AVATAR):
        box = st.empty()
        try:
            if mode != "general":
                box.html(THINKING_HTML.format(label="Searching your documents"))
            plan = rag_service.plan_answer(question, history, mode)
            result.update(kind=plan.kind, note=plan.note)

            if plan.kind == "refuse":
                result["content"] = plan.reply
                result["sources"] = _source_list(plan.checked, "")
            else:
                box.html(THINKING_HTML.format(label="Nov is thinking on the GPU"))
                text, thinking = "", ""
                for kind, value in chat_stream(plan.messages):
                    if kind == "thinking":
                        thinking += value
                        box.html(THINKING_HTML.format(label="Nov is reasoning"))
                    elif kind == "content":
                        text += value
                        box.markdown(text.lstrip() + " ▌")
                    elif kind == "done":
                        result["stats"] = value
                text = text.strip() or "_The model returned an empty answer. Please try asking again._"
                result.update(content=text, thinking=thinking.strip())
                if plan.kind == "rag":
                    result["not_found"] = rag_service.said_not_found(text)
                    result["sources"] = _source_list(plan.sources, "" if result["not_found"] else text)
        except OllamaError as exc:
            result.update(kind="error", content=str(exc), note="Could not get an answer")
        except Exception as exc:  # noqa: BLE001 - show any surprise as a friendly message
            result.update(kind="error", content=f"Something went wrong: {exc}", note="Unexpected error")
        box.empty()

    msgs.append(result)


def _source_list(hits, answer: str) -> list[dict]:
    """Sources come from OUR search results - never from the model - so they can't be invented."""
    cited = rag_service.cited_numbers(answer, len(hits)) if answer else set()
    return [
        {"n": i, "filename": h.filename, "page": h.page, "text": h.text,
         "relevance": h.relevance, "cited": i in cited}
        for i, h in enumerate(hits, start=1)
    ]
