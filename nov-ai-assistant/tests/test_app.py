"""
test_app.py - click through the real Streamlit app without a browser.

    python -m unittest tests.test_app -v

Needs Ollama (real, or tests/mock_ollama.py) on 127.0.0.1:11434.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="nov-apptest-")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(ROOT / "app.py")
TIMEOUT = 180


def all_html(at) -> str:
    """Join the text of every st.html / markdown element on the page (main + sidebar)."""
    parts = []
    for node in at.get("html"):
        parts.append(str(getattr(node.proto, "body", "")))
    for md in at.markdown:
        parts.append(md.value)
    return "\n".join(parts)


class TestApp(unittest.TestCase):
    def setUp(self):
        self.at = AppTest.from_file(APP, default_timeout=TIMEOUT)
        self.at.run()
        self.assertFalse(self.at.exception, self.at.exception)

    def test_welcome_and_layout(self):
        html = all_html(self.at)
        self.assertIn("Welcome to", html)
        self.assertIn("NOV <b>AI</b> ASSISTANT", html)
        self.assertIn("GPU LAB", html)
        labels = [b.label for b in self.at.button]
        for needed in ["💬 Chat", "📄 Documents", "🎛️ GPU Monitor", "💡 About", "✚  New Chat",
                       "Explain Azure Virtual Networks.", "Why do AI models need GPUs?",
                       "Explain CPU vs GPU.", "What is an LLM?"]:
            self.assertIn(needed, labels)

    def test_suggestion_gets_streamed_answer(self):
        self.at.button(key="sugg_What is an LLM?").click().run()
        self.assertFalse(self.at.exception, self.at.exception)
        msgs = [m for m in self.at.session_state.convos[self.at.session_state.current]["messages"]]
        self.assertEqual(msgs[0]["content"], "What is an LLM?")
        self.assertEqual(msgs[1]["role"], "assistant")
        self.assertEqual(msgs[1]["kind"], "chat", msgs[1]["content"])
        self.assertTrue(msgs[1]["content"])
        self.assertGreater(msgs[1]["stats"]["output_tokens"], 0)
        # conversation title now in the sidebar
        self.assertTrue(any(b.label.startswith("What is an LLM?") for b in self.at.sidebar.button))

    def test_chat_input_and_clear(self):
        self.at.chat_input(key="chat_box").set_value("Explain subnets in one line").run()
        self.assertFalse(self.at.exception, self.at.exception)
        convo = self.at.session_state.convos[self.at.session_state.current]
        self.assertEqual(len(convo["messages"]), 2)
        self.at.button(key=[b.key for b in self.at.button if b.label == "🧽 Clear chat"][0]).click().run()
        convo = self.at.session_state.convos[self.at.session_state.current]
        self.assertEqual(convo["messages"], [])

    def test_docs_mode_without_documents_is_honest(self):
        self.at.radio(key="mode").set_value("Documents").run()
        self.at.chat_input(key="chat_box").set_value("What is the VM name?").run()
        convo = self.at.session_state.convos[self.at.session_state.current]
        reply = convo["messages"][-1]
        self.assertEqual(reply["kind"], "refuse")
        self.assertIn("haven't uploaded any documents", reply["content"])

    def test_new_chat(self):
        self.at.chat_input(key="chat_box").set_value("hello").run()
        self.at.button(key="newchat").click().run()
        self.assertEqual(len(self.at.session_state.convos), 2)
        self.assertIn("Welcome to", all_html(self.at))

    def test_other_pages_render(self):
        for key, marker in [("nav_Documents", "Documents"), ("nav_GPU Monitor", "GPU Monitor"),
                            ("nav_About", "What is RAG?")]:
            self.at.button(key=key).click().run()
            self.assertFalse(self.at.exception, f"{key}: {self.at.exception}")
            self.assertIn(marker, all_html(self.at), key)
        # GPU page on a machine without nvidia-smi must say so, never show fake numbers
        self.at.button(key="nav_GPU Monitor").click().run()
        html = all_html(self.at)
        self.assertTrue("GPU not detected" in html or "Utilization" in html)


if __name__ == "__main__":
    unittest.main(verbosity=2)
