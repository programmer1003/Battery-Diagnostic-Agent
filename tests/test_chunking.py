import unittest
from pathlib import Path

from chunking import split_by_entry, split_manual_text

ROOT = Path(__file__).parents[1]
SMALL = (ROOT / "Battery_RAG" / "battery_knowledge.txt").read_text(encoding="utf-8")
FULL = (ROOT / "Battery_RAG" / "battery_manual_full.txt").read_text(encoding="utf-8")


class RecursiveChunkingTests(unittest.TestCase):
    def test_manual_splits_into_several_small_chunks(self):
        chunks = split_manual_text(SMALL, chunk_size=300, chunk_overlap=50, strategy="recursive")
        self.assertGreaterEqual(len(chunks), 4)
        self.assertTrue(all(len(c) <= 300 for c in chunks))

    def test_each_fault_code_is_findable_in_some_chunk(self):
        chunks = split_manual_text(SMALL, chunk_size=300, chunk_overlap=50, strategy="recursive")
        for code in ("P3001", "P3003", "U0100", "SEI"):
            self.assertTrue(any(code in c for c in chunks), code)

    def test_build_agent_uses_shared_splitter(self):
        source = (ROOT / "api_main.py").read_text(encoding="utf-8")
        self.assertIn("chunks = split_manual_text(text)", source)
        self.assertNotIn("CharacterTextSplitter(", source)


class EntryChunkingTests(unittest.TestCase):
    def test_one_chunk_per_entry_plus_preface(self):
        chunks = split_by_entry(FULL, max_chars=800)
        entries = [c for c in chunks if c.startswith("\u3010")]
        self.assertEqual(len(entries), 45)
        self.assertTrue(chunks[0].startswith("\u65b0\u80fd\u6e90"))

    def test_entry_keeps_code_and_all_fields_together(self):
        chunk = next(c for c in split_by_entry(FULL) if c.startswith("\u3010U0100\u3011"))
        for text in ("60 \u6b27\u59c6", "2.6V", "\u5c4f\u853d\u5c42"):
            self.assertIn(text, chunk)

    def test_long_entry_is_split_and_keeps_heading(self):
        text = "\u3010P9999\u3011demo\n" + "\u3002".join(["x" * 40] * 30)
        chunks = split_by_entry(text, max_chars=200)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.startswith("\u3010P9999\u3011demo\n") and len(c) <= 200 for c in chunks))

    def test_entry_strategy_falls_back_without_headings(self):
        chunks = split_manual_text("plain text without headings. " * 40, strategy="entry", chunk_size=300, chunk_overlap=50)
        self.assertGreater(len(chunks), 1)


if __name__ == "__main__":
    unittest.main()