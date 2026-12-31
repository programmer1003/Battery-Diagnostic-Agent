import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
API_SOURCE = (ROOT / "api_main.py").read_text(encoding="utf-8")


class SessionStateTests(unittest.TestCase):
    def test_stable_thread_id_uses_conversation_id(self):
        tree = ast.parse(API_SOURCE)
        function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "graph_config")
        source = ast.get_source_segment(API_SOURCE, function)
        self.assertIn('"thread_id": conversation_id', source)
        self.assertIn('"session_id": session_id', source)

    def test_restart_recovery_entrypoint_exists(self):
        self.assertIn("def restore_workflow(session_id: str)", API_SOURCE)
        self.assertIn("memory_store.get_agent_session(session_id)", API_SOURCE)


if __name__ == "__main__":
    unittest.main()
