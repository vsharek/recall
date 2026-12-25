"""
test_services.py - automated checks for the back-end code.

Works against the MOCK server on a laptop, or against REAL Ollama on the VM:

    python tests/make_sample_pdf.py
    python -m unittest tests.test_services -v

Uses a temporary data folder, so your real uploads/database are not touched.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="nov-test-")

import config  # noqa: E402
from services import embedding_service, gpu_service, ollama_service, pdf_service, rag_service  # noqa: E402

SAMPLES = Path(__file__).parent
GUIDE = SAMPLES / "sample_vedinc_lab_guide.pdf"


class TestOllama(unittest.TestCase):
    def test_version_and_models(self):
        self.assertIsNotNone(ollama_service.get_version(), "Ollama (or the mock) must be running")
        models = ollama_service.list_models()
        self.assertTrue(ollama_service.has_model(config.CHAT_MODEL, models))
        self.assertTrue(ollama_service.has_model(config.EMBED_MODEL, models))

    def test_chat_stream(self):
        parts, stats = [], None
        for kind, val in ollama_service.chat_stream([{"role": "user", "content": "Say hi in 3 words"}]):
            if kind == "content":
                parts.append(val)
            elif kind == "done":
                stats = val
        self.assertTrue("".join(parts).strip())
        self.assertGreater(stats["output_tokens"], 0)
        self.assertGreater(stats["tokens_per_s"], 0)

    def test_missing_model_is_friendly(self):
        with self.assertRaises(ollama_service.OllamaError) as ctx:
            list(ollama_service.chat_stream([{"role": "user", "content": "hi"}], model="no-such-model:1b"))
        self.assertIn("ollama pull", str(ctx.exception))

    def test_ollama_down_is_friendly(self):
        old = config.OLLAMA_URL
        config.OLLAMA_URL = "http://127.0.0.1:9"  # nothing listens here
        try:
            self.assertIsNone(ollama_service.get_version())
            with self.assertRaises(ollama_service.OllamaError) as ctx:
                list(ollama_service.chat_stream([{"role": "user", "content": "hi"}]))
            self.assertIn("systemctl start ollama", str(ctx.exception))
        finally:
            config.OLLAMA_URL = old

    def test_embed_shape(self):
        vecs = ollama_service.embed(["hello world", "GPU memory"])
        self.assertEqual(len(vecs), 2)
        self.assertGreater(len(vecs[0]), 10)


class TestThinkFilter(unittest.TestCase):
    def test_think_tags_removed(self):
        import json
        from unittest import mock

        lines = [
            {"message": {"content": "<think>secret"}, "done": False},
            {"message": {"content": " plan</think>Hello"}, "done": False},
            {"message": {"content": " <think>x</think>world"}, "done": False},
            {"message": {"content": ""}, "done": True, "eval_count": 2, "eval_duration": 1e9},
        ]
        fake = mock.MagicMock(ok=True)
        fake.iter_lines.return_value = [json.dumps(x).encode() for x in lines]
        fake.__enter__.return_value = fake
        with mock.patch("requests.post", return_value=fake):
            text = "".join(v for k, v in ollama_service.chat_stream([]) if k == "content")
        self.assertEqual(text, "Hello world")


class TestGpu(unittest.TestCase):
    def test_never_fakes_numbers(self):
        status = gpu_service.get_gpu_status()
        if status.available:
            self.assertTrue(status.gpus[0].name)
        else:
            self.assertEqual(status.gpus, [])
            self.assertTrue(status.message)


class TestPdf(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(pdf_service.PdfError):
            pdf_service.validate_pdf("notes.txt", b"%PDF-1.4")
        with self.assertRaises(pdf_service.PdfError):
            pdf_service.validate_pdf("empty.pdf", b"")
        with self.assertRaises(pdf_service.PdfError):
            pdf_service.validate_pdf("fake.pdf", b"hello I am an exe")
        with self.assertRaises(pdf_service.PdfError):
            pdf_service.validate_pdf("big.pdf", b"%PDF" + b"0" * (config.MAX_UPLOAD_MB * 1024 * 1024 + 1))
        pdf_service.validate_pdf("ok.pdf", GUIDE.read_bytes())

    def test_safe_name(self):
        self.assertEqual(pdf_service.safe_name("../../etc/passwd.pdf"), "passwd.pdf")
        self.assertNotIn("/", pdf_service.safe_name("a/b\\c<>.pdf"))

    def test_extract_and_chunk(self):
        pages = pdf_service.extract_pages(GUIDE)
        self.assertEqual([p for p, _ in pages], [1, 2, 3])
        self.assertIn("nov-gpu-vm-01", pages[0][1])
        chunks = pdf_service.chunk_pages(pages, size=120, overlap=30)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c.text) <= 120 for c in chunks))
        self.assertEqual({c.page for c in chunks}, {1, 2, 3})

    def test_no_text_pdf(self):
        with self.assertRaises(pdf_service.PdfError) as ctx:
            pdf_service.extract_pages(SAMPLES / "sample_no_text.pdf")
        self.assertIn("No text", str(ctx.exception))

    def test_corrupted_pdf(self):
        with self.assertRaises(pdf_service.PdfError):
            pdf_service.extract_pages(SAMPLES / "sample_corrupted.pdf")


class TestRag(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = GUIDE.read_bytes()
        cls.doc_id = pdf_service.file_id(data)
        path = pdf_service.save_upload(GUIDE.name, data)
        chunks = pdf_service.chunk_pages(pdf_service.extract_pages(path))
        embedding_service.add_document(cls.doc_id, GUIDE.name, chunks)

    def test_01_listed_and_duplicate_detected(self):
        self.assertTrue(embedding_service.is_indexed(self.doc_id))
        docs = embedding_service.list_documents()
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["pages"], 3)

    def test_02_search_finds_right_page(self):
        hits = embedding_service.search("What is the lab budget per student in US dollars?")
        self.assertEqual(hits[0].page, 3)
        self.assertEqual(hits[0].filename, GUIDE.name)

    def test_03_routing(self):
        plan = rag_service.plan_answer("What is the address space of the virtual network vnet-nov-lab?", [], "auto")
        self.assertEqual(plan.kind, "rag")
        self.assertTrue(plan.sources)
        self.assertIn("SOURCES:", plan.messages[0]["content"])
        self.assertIn("page", plan.messages[0]["content"])

        plan = rag_service.plan_answer("Tell me a joke about penguins", [], "auto")
        self.assertEqual(plan.kind, "chat")

        plan = rag_service.plan_answer("What does the document say about penguins?", [], "auto")
        self.assertEqual(plan.kind, "refuse")

        plan = rag_service.plan_answer("Tell me a joke about penguins", [], "docs")
        self.assertEqual(plan.kind, "refuse")

        plan = rag_service.plan_answer("What is the VM size?", [], "general")
        self.assertEqual(plan.kind, "chat")

    def test_04_citations(self):
        self.assertEqual(rag_service.cited_numbers("Yes [1] and [3], not [9]", 3), {1, 3})
        self.assertTrue(rag_service.said_not_found("I could not find this in the uploaded documents."))

    def test_99_delete(self):
        embedding_service.delete_document(self.doc_id)
        self.assertFalse(embedding_service.is_indexed(self.doc_id))
        self.assertEqual(embedding_service.list_documents(), [])
        plan = rag_service.plan_answer("What does the PDF say?", [], "auto")
        self.assertEqual(plan.kind, "refuse")


if __name__ == "__main__":
    unittest.main(verbosity=2)
