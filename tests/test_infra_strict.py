"""Strict infrastructure policy: a missing dependency is an error, never a fallback.

api_main loads nothing at import time (models and clients are created in the
FastAPI lifespan), so these tests import it directly and drive the loaders.
"""

import os
import unittest
from unittest import mock

import api_main as api


class StartupFailsLoudlyTests(unittest.TestCase):
    def test_missing_database_url_aborts_startup(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DATABASE_URL", None)
            with self.assertRaises(api.InfraUnavailable):
                api.startup()

    def test_unreachable_redis_raises(self):
        with self.assertRaises(api.InfraUnavailable) as ctx:
            api.connect_redis("redis://127.0.0.1:1/0")
        self.assertIn("redis", str(ctx.exception))

    def test_unreachable_postgres_checkpointer_raises(self):
        with self.assertRaises(api.InfraUnavailable) as ctx:
            api.open_checkpointer("postgresql+psycopg://nobody:x@127.0.0.1:1/none")
        self.assertIn("checkpointer", str(ctx.exception))

    def test_missing_tf_gdc_weights_raise(self):
        with self.assertRaises(api.InfraUnavailable):
            api.load_tf_gdc("does-not-exist.pth", "cpu")

    def test_missing_reranker_raises(self):
        with self.assertRaises(api.InfraUnavailable):
            api.load_reranker("Z:/no/such/reranker")

    def test_missing_llm_key_raises(self):
        with mock.patch.dict(os.environ, {"DEEPSEEK_API_KEY": "", "OPENAI_API_KEY": ""}):
            with self.assertRaises(api.InfraUnavailable):
                api.build_llms()

    def test_sqlalchemy_url_is_converted_for_psycopg(self):
        convert = api.psycopg_conninfo
        self.assertEqual(convert("postgresql+psycopg://u:p@h:5432/d"), "postgresql://u:p@h:5432/d")
        self.assertEqual(convert("postgresql://u:p@h:5432/d"), "postgresql://u:p@h:5432/d")


class LockTests(unittest.TestCase):
    def setUp(self):
        self.saved = api.services.redis_client

    def tearDown(self):
        api.services.redis_client = self.saved

    def test_lock_without_redis_raises(self):
        api.services.redis_client = None
        with self.assertRaises(api.InfraUnavailable):
            api.conversation_lock("c1")

    def test_held_lock_raises_busy_when_not_acquired(self):
        fake_lock = mock.Mock()
        fake_lock.acquire.return_value = False
        api.services.redis_client = mock.Mock(lock=mock.Mock(return_value=fake_lock))
        with self.assertRaises(api.ConversationBusy):
            with api.held_conversation_lock("c1"):
                pass
        fake_lock.release.assert_not_called()

    def test_held_lock_releases_after_body(self):
        fake_lock = mock.Mock()
        fake_lock.acquire.return_value = True
        api.services.redis_client = mock.Mock(lock=mock.Mock(return_value=fake_lock))
        with api.held_conversation_lock("c1"):
            pass
        fake_lock.release.assert_called_once()


class HealthTests(unittest.TestCase):
    def test_health_is_503_before_startup(self):
        saved = api.services.redis_client
        api.services.redis_client = None
        try:
            response = api.health()
        finally:
            api.services.redis_client = saved
        self.assertEqual(response.status_code, 503)


@unittest.skipUnless(os.getenv("TEST_DATABASE_URL"), "set TEST_DATABASE_URL to check PostgresSaver")
class PostgresCheckpointerTests(unittest.TestCase):
    def test_checkpoints_are_written_to_postgres(self):
        from langchain_core.messages import HumanMessage
        from langgraph.graph import END, START, MessagesState, StateGraph

        saver, pool = api.open_checkpointer(os.environ["TEST_DATABASE_URL"])
        try:
            self.assertEqual(type(saver).__name__, "PostgresSaver")
            graph = StateGraph(MessagesState)
            graph.add_node("echo", lambda s: {"messages": [("ai", "ok")]})
            graph.add_edge(START, "echo")
            graph.add_edge("echo", END)
            app = graph.compile(checkpointer=saver)
            thread = f"test-ckpt-{os.getpid()}"
            config = {"configurable": {"thread_id": thread}}
            app.invoke({"messages": [HumanMessage(content="hi")]}, config)
            app.invoke({"messages": [HumanMessage(content="again")]}, config)
            self.assertEqual(len(app.get_state(config).values["messages"]), 4)
            with pool.connection() as conn:
                rows = conn.execute("SELECT count(*) AS n FROM checkpoints WHERE thread_id = %s", (thread,)).fetchone()
                self.assertGreater(rows["n"], 0)
                conn.execute("DELETE FROM checkpoint_writes WHERE thread_id = %s", (thread,))
                conn.execute("DELETE FROM checkpoint_blobs WHERE thread_id = %s", (thread,))
                conn.execute("DELETE FROM checkpoints WHERE thread_id = %s", (thread,))
        finally:
            pool.close()


if __name__ == "__main__":
    unittest.main()