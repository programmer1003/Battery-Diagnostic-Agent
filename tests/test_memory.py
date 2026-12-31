import os
import tempfile
import unittest
import uuid
from pathlib import Path

try:
    from memory_store import MemoryStore
except ModuleNotFoundError:
    MemoryStore = None


@unittest.skipIf(MemoryStore is None, "install project dependencies to run storage tests")
class MemoryTests(unittest.TestCase):
    """Storage round trips.

    Defaults to a throwaway SQLite file. Set TEST_DATABASE_URL (and run Redis)
    to exercise the real PostgreSQL + Redis path instead.
    """

    @classmethod
    def setUpClass(cls):
        cls.tempdir = tempfile.TemporaryDirectory()
        test_url = os.getenv("TEST_DATABASE_URL")
        if test_url:
            os.environ["DATABASE_URL"] = test_url
        else:
            db_path = Path(cls.tempdir.name) / "memory.db"
            os.environ["DATABASE_URL"] = f"sqlite+pysqlite:///{db_path}"
        cls.store = MemoryStore()
        cls.store.create_tables()

    @classmethod
    def tearDownClass(cls):
        # Release pooled connections first; Windows cannot delete an open SQLite file.
        cls.store.engine.dispose()
        cls.store.redis.close()
        cls.tempdir.cleanup()

    def test_agent_session_round_trip(self):
        session_id = f"session-{uuid.uuid4().hex[:8]}"
        self.store.save_agent_session(session_id, f"db-{session_id}", ["one", "two"])
        value = self.store.get_agent_session(session_id)
        self.assertEqual(value["collection_name"], f"db-{session_id}")
        self.assertEqual(value["chunks"], ["one", "two"])

    def test_recent_messages_round_trip(self):
        conversation_id = f"conversation-{uuid.uuid4().hex[:8]}"
        self.store.append_message(conversation_id, "user", "hello")
        self.store.append_message(conversation_id, "assistant", "world")
        messages = self.store.recent_messages(conversation_id)
        self.assertEqual([item["role"] for item in messages], ["user", "assistant"])
        self.assertEqual([item["content"] for item in messages], ["hello", "world"])


if __name__ == "__main__":
    unittest.main()