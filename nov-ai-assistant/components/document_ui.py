"""
document_ui.py - upload PDFs, index them (text -> chunks -> embeddings -> ChromaDB),
see what is indexed, delete documents, and jump to chat to ask about them.
"""

from __future__ import annotations

import streamlit as st

import config
from components.ui_helpers import drawing, esc, flow, page_header, pill
from services import embedding_service, pdf_service
from services.ollama_service import OllamaError


def _ask_docs() -> None:
    st.session_state.mode = "Documents"
    st.session_state.page = "Chat"


def render(status) -> None:
    ss = st.session_state
    ss.setdefault("uploader_v", 0)
    ss.setdefault("index_log", [])

    page_header("Phase 4 · ask questions about your own PDFs", "📄 Documents")
    drawing(
        '<div class="board tape" style="padding-top:1.3rem">'
        + flow([
            ("📕", "PDF", ""),
            ("✂️", "text → chunks", "hl"),
            ("🔢", "embeddings", "blue"),
            ("🗄️", "ChromaDB", ""),
            ("🔎", "find matches", "hl"),
            ("🤖", "answer + sources", "green"),
        ], small=True)
        + f'<p class="measured" style="text-align:center;margin:0">Chunk size {config.CHUNK_SIZE} characters · '
        f"overlap {config.CHUNK_OVERLAP} · top {config.TOP_K} chunks per question · everything stays on this VM</p></div>"
    )

    if not status.ollama_ok:
        st.error("Ollama is not reachable, so documents can't be indexed. On the VM: `sudo systemctl start ollama`", icon="🔌")
    elif not status.embed_model_ok:
        st.error(f"The embedding model is missing. On the VM run: `ollama pull {config.EMBED_MODEL}`", icon="📦")

    left, right = st.columns([1.15, 1], gap="large")

    # ---------------- upload + index ----------------
    with left:
        st.html('<p class="note">1. Upload PDFs</p>')
        files = st.file_uploader(
            f"Text-based PDF files, up to {config.MAX_UPLOAD_MB} MB each",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"uploader_{ss.uploader_v}",
        )
        to_index = []
        if files:
            rows = []
            for f in files:
                data = f.getvalue()
                doc_id = pdf_service.file_id(data)
                try:
                    pdf_service.validate_pdf(f.name, data)
                    already = embedding_service.is_indexed(doc_id)
                    tag = pill("already indexed", "warn") if already else pill("ready", "ok")
                    if not already:
                        to_index.append((f.name, data, doc_id))
                except pdf_service.PdfError as exc:
                    tag = pill("rejected", "bad", title=str(exc))
                rows.append(
                    f'<div class="doc-pill"><span>📕</span><span class="nm">{esc(f.name)}</span>'
                    f"<small>{len(data) / 1024:,.0f} KB</small>{tag}</div>"
                )
            st.html("".join(rows))

        st.html('<p class="note">2. Index them</p>')
        go = st.button(
            f"⚙️  Index {len(to_index)} document(s)" if to_index else "⚙️  Index documents",
            type="primary",
            disabled=not to_index or not status.embed_model_ok,
            width="stretch",
        )
        if go:
            for name, data, doc_id in to_index:
                ss.index_log.insert(0, _index_one(name, data, doc_id))
            ss.uploader_v += 1  # empty the upload box
            st.rerun()

        looks = {  # state -> (pill style, circle colour, symbol)
            "ok": ("ok", "green", "✓"),
            "skip": ("warn", "ink-soft", "="),
            "error": ("bad", "red", "!"),
        }
        for entry in ss.index_log[:6]:
            kind, colour, symbol = looks[entry["state"]]
            st.html(
                f'<div class="src"><span class="n" style="background:var(--{colour})">{symbol}</span>'
                f'<div><b>{esc(entry["name"])}</b> {pill(entry["label"], kind)}'
                f'<span class="snip">{esc(entry["detail"])}</span></div></div>'
            )

    # ---------------- indexed documents ----------------
    with right:
        try:
            docs = embedding_service.list_documents()
        except Exception as exc:  # noqa: BLE001
            docs = []
            st.error(f"Could not open the document database: {exc}")
        st.html(f'<p class="note">3. Your indexed documents ({len(docs)})</p>')
        if not docs:
            st.html('<div class="side-empty">Nothing indexed yet. Upload a PDF on the left and click <b>Index</b>.</div>')
        for d in docs:
            with st.container(key=f"doc_{d['doc_id']}"):
                c1, c2 = st.columns([5, 1], vertical_alignment="center")
                c1.html(
                    f'<div class="doc-pill" style="margin:0"><span>📕</span><span class="nm" title="{esc(d["filename"])}">'
                    f'{esc(d["filename"])}</span><small>{d["pages"]} pages · {d["chunks"]} chunks</small></div>'
                )
                if c2.button("🗑️", key=f"del_{d['doc_id']}", help=f"Delete {d['filename']}", width="stretch"):
                    embedding_service.delete_document(d["doc_id"])
                    st.toast(f"Deleted {d['filename']}", icon="🗑️")
                    st.rerun()

        st.html('<p class="note">4. Ask about them</p>')
        st.button("💬  Ask questions about my documents", on_click=_ask_docs, disabled=not docs, width="stretch")
        st.html(
            '<div class="sticky" style="margin-top:1rem">Try: “What does the document say about …?”<br>'
            "Every answer shows the PDF name and page it came from. If the PDFs don't cover the "
            "question, Nov will say so instead of guessing.</div>"
        )


def _index_one(name: str, data: bytes, doc_id: str) -> dict:
    """Run the full pipeline for one PDF, showing each step to the student."""
    with st.status(f"Indexing {name} …", expanded=True) as box:
        try:
            if embedding_service.is_indexed(doc_id):  # same content uploaded twice
                box.update(label=f"{name}: already indexed", state="complete")
                return {"name": name, "state": "skip", "label": "skipped", "detail": "Already indexed - no duplicate created."}
            pdf_service.validate_pdf(name, data)
            path = pdf_service.save_upload(name, data)
            st.write("✅ Saved and checked the file")
            pages = pdf_service.extract_pages(path)
            st.write(f"✅ Extracted text from {len(pages)} page(s)")
            chunks = pdf_service.chunk_pages(pages)
            st.write(f"✅ Split the text into {len(chunks)} chunk(s)")
            bar = st.progress(0.0, text="Creating embeddings on the GPU…")
            embedding_service.add_document(
                doc_id, pdf_service.safe_name(name), chunks,
                progress=lambda done, total: bar.progress(done / total, text=f"Embedded {done}/{total} chunks"),
            )
            st.write("✅ Stored the embeddings in ChromaDB")
            box.update(label=f"{name}: indexed!", state="complete", expanded=False)
            return {"name": name, "state": "ok", "label": f"{len(chunks)} chunks",
                    "detail": f"{len(pages)} pages with text → {len(chunks)} chunks stored."}
        except (pdf_service.PdfError, OllamaError) as exc:
            msg = str(exc)
        except Exception as exc:  # noqa: BLE001
            msg = f"Unexpected error: {exc}"
        # Clean up a half-finished document so it can be retried.
        embedding_service.delete_document(doc_id)
        box.update(label=f"{name}: failed", state="error")
        return {"name": name, "state": "error", "label": "failed", "detail": msg}
