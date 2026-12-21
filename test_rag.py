import io
import tempfile
import unittest
from unittest.mock import patch

from pypdf import PdfWriter

import rag

PDF = (rag.ROOT / "Coffee-brief.pdf").read_bytes()


def model(route, **body):
    if route == "embed":
        return {
            "embeddings": [
                [float("jaipur" in t.lower()), 1.0] + [0.0] * 766 for t in body["input"]
            ]
        }
    return {
        "message": {"content": "October [1]"},
        "model": "test-model",
        "prompt_eval_count": 123,
        "eval_count": 9,
    }


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.addCleanup(rag.connect(self.tmp).close)
        self.model = self.enterContext(patch.object(rag, "ollama", side_effect=model))

    def test_read_pdf_without_inference(self):
        parts = rag.chunks("a.PDF", PDF)
        self.assertEqual(len(parts), 3)
        hits = rag.search(parts, "Jaipur", 3)
        self.assertEqual(hits[0]["page"], 3)
        self.assertIn("October", hits[0]["text"])
        self.assertFalse(rag.search(parts, "unmatched", 3))
        self.model.assert_not_called()

    def test_page_retrieval(self):
        doc = rag.ingest("brief.pdf", PDF)["docs"][0]
        with self.assertRaisesRegex(rag.DocumentError, "already indexed"):
            rag.ingest("copy.pdf", PDF)
        r = rag.ask("Jaipur", 1)
        self.assertEqual(r["count"], 3)
        self.assertEqual(len(r["sources"]), 1)
        self.assertEqual(r["sources"][0]["page"], 3)
        self.assertEqual(r["input"] + r["output"], 132)
        self.assertEqual(r["llm"], "test-model")
        self.assertIn("October", self.model.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(len(rag.ask("Jaipur", 8)["sources"]), 3)
        self.assertEqual(rag.remove(doc["doc"])["docs"], [])

    def test_password_and_no_text(self):
        for encrypted in (False, True):
            pdf = PdfWriter()
            pdf.add_blank_page(width=300, height=300)
            if encrypted:
                pdf.encrypt("test")
            buff = io.BytesIO()
            pdf.write(buff)
            with self.assertRaisesRegex(
                rag.DocumentError, "Password" if encrypted else "OCR"
            ):
                rag.chunks("a.pdf", buff.getvalue())

    def test_invalid(self):
        for name, data in [
            ("a.txt", b" "),
            ("a.pdf", b"bad"),
            ("a.exe", b"abc"),
            ("a.md", b"a" * (rag.LIMIT + 1)),
        ]:
            with self.assertRaises(rag.DocumentError):
                rag.chunks(name, data)
        with self.assertRaises(rag.DocumentError):
            rag.ask("empty index")

    def test_failure_no_partial_index(self):
        self.model.side_effect = [
            model("embed", input=["text"] * 16),
            rag.DocumentError(503, "offline"),
        ]
        with self.assertRaises(rag.DocumentError):
            rag.ingest("big.txt", b"text " * 4000)
        self.assertEqual(rag.inventory()["docs"], [])

    def test_overlap(self):
        a, b = rag.chunks("x.md", b"a" * 1200)
        self.assertEqual([len(a["text"]), len(b["text"])], [1000, 340])
