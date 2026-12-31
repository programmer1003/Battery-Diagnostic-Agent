import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
SOURCE = (ROOT / "api_main.py").read_text(encoding="utf-8")
AGENTS = (ROOT / "agents.py").read_text(encoding="utf-8")


class GraphGuardTests(unittest.TestCase):
    def test_recursion_limit_is_configured(self):
        self.assertIn('"recursion_limit"', SOURCE)
        self.assertIn("GRAPH_RECURSION_LIMIT", SOURCE)

    def test_every_run_holds_the_conversation_lock(self):
        self.assertIn("lock:conversation:", SOURCE)
        self.assertIn("with held_conversation_lock(conversation_id)", SOURCE)

    def test_reviewer_retry_is_bounded(self):
        self.assertIn("MAX_REVIEW_RETRIES = 2", AGENTS)
        self.assertIn("<= MAX_REVIEW_RETRIES", AGENTS)

    def test_no_in_process_fallbacks(self):
        for banned in ("MemorySaver", "nullcontext", "STRICT_INFRA", "mark_degraded"):
            self.assertNotIn(banned, SOURCE)

    def test_sources_are_valid_python(self):
        ast.parse(SOURCE)
        ast.parse(AGENTS)


if __name__ == "__main__":
    unittest.main()