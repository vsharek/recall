"""
rag_service.py - decide HOW to answer a question, and build the prompt.

RAG = Retrieval-Augmented Generation:
    1. Retrieve: find the few document chunks that match the question.
    2. Augment:  paste those chunks into the prompt as "sources".
    3. Generate: the model writes an answer using only those sources.

Three answer modes:
    "general" - normal chatbot, never looks at documents.
    "docs"    - documents only. If nothing relevant is found, say so honestly.
    "auto"    - use documents when they contain a good match, otherwise chat normally.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import config
from services import embedding_service
from services.embedding_service import Hit
from services.ollama_service import OllamaError

HISTORY_TURNS = 10  # how many previous messages the model sees

GENERAL_SYSTEM = (
    "You are Nov AI Assistant, a friendly teaching assistant made by VedInc for beginner "
    "students learning Azure, Linux, DevOps and AI. Explain things simply, in short "
    "paragraphs or bullet points, and use everyday analogies. Keep answers focused. "
    "If you are not sure about something, say so instead of guessing."
)

RAG_SYSTEM = (
    "You are Nov AI Assistant. Answer the question using ONLY the numbered sources below, "
    "which come from documents the user uploaded. After each fact, cite its source number "
    "in square brackets, like [1] or [2]. Only use the source numbers listed below. "
    "If the sources do not contain the answer, reply exactly: "
    "\"I could not find this in the uploaded documents.\" Do not use outside knowledge "
    "and do not invent facts or sources.\n\nSOURCES:\n{context}"
)

NOT_FOUND = "I could not find this in the uploaded documents."

# Words that show the student is asking about THEIR document.
_DOC_WORDS = re.compile(
    r"\b(documents?|pdfs?|uploaded|upload|attachments?|attached|the file|this file|my file|"
    r"according to|in the (report|paper|manual|notes|book|slides|handout))\b",
    re.IGNORECASE,
)


@dataclass
class AnswerPlan:
    kind: str  # "chat" | "rag" | "refuse"
    messages: list[dict] = field(default_factory=list)  # what we send to the model
    sources: list[Hit] = field(default_factory=list)  # chunks given to the model
    checked: list[Hit] = field(default_factory=list)  # chunks searched but too weak
    reply: str = ""  # honest answer when kind == "refuse"
    note: str = ""  # small explanation shown under the answer


def mentions_documents(question: str) -> bool:
    return bool(_DOC_WORDS.search(question))


def _history(history: list[dict]) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in history[-HISTORY_TURNS:]]


def _context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{i}] ({h.filename}, page {h.page})\n{h.text}" for i, h in enumerate(hits, start=1)
    )


def plan_answer(question: str, history: list[dict], mode: str = "auto") -> AnswerPlan:
    """Look at the question + mode and decide: plain chat, RAG, or an honest 'not found'."""
    chat_plan = AnswerPlan(
        kind="chat",
        messages=[{"role": "system", "content": GENERAL_SYSTEM}, *_history(history),
                  {"role": "user", "content": question}],
        note="General knowledge (no documents used)",
    )
    if mode == "general":
        return chat_plan

    asks_docs = mentions_documents(question)
    docs = embedding_service.list_documents()
    if not docs:
        if mode == "docs" or asks_docs:
            return AnswerPlan(
                kind="refuse",
                reply="You haven't uploaded any documents yet, so I can't answer from a document. "
                "Open **Documents**, upload a PDF and click **Index**, then ask again.",
                note="No documents indexed",
            )
        return chat_plan

    try:
        hits = embedding_service.search(question)
    except OllamaError as exc:
        if mode == "docs":
            raise
        chat_plan.note = f"Document search failed ({exc}) - answered from general knowledge"
        return chat_plan

    relevant = [h for h in hits if h.distance <= config.MAX_DISTANCE]
    if relevant:
        return AnswerPlan(
            kind="rag",
            messages=[{"role": "system", "content": RAG_SYSTEM.format(context=_context(relevant))},
                      *_history(history), {"role": "user", "content": question}],
            sources=relevant,
            note=f"Answered from your documents ({len(relevant)} matching chunk(s))",
        )

    names = ", ".join(d["filename"] for d in docs[:3]) + ("..." if len(docs) > 3 else "")
    if mode == "docs" or asks_docs:
        return AnswerPlan(
            kind="refuse",
            reply=f"{NOT_FOUND} I searched {len(docs)} document(s) ({names}) but no section "
            "was a close enough match. Try different words, or switch the mode to "
            "**General** for a general-knowledge answer.",
            checked=hits,
            note="No relevant document content found",
        )
    chat_plan.note = "No matching document content - answered from general knowledge"
    return chat_plan


def cited_numbers(answer: str, n_sources: int) -> set[int]:
    """Which [n] citations did the model actually use? Ignore numbers that don't exist."""
    found = {int(x) for x in re.findall(r"\[(\d{1,2})\]", answer)}
    return {x for x in found if 1 <= x <= n_sources}


def said_not_found(answer: str) -> bool:
    return "could not find this in the uploaded documents" in answer.lower()
