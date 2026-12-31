"""HTTP-level guards: auth, rate limit, ownership, upload limits, workflow LRU, probe flag.

Runs the FastAPI app without its lifespan (no models): Redis is real when
REDIS_URL is reachable, otherwise the tests are skipped.
"""

import io
import os
import unittest
from unittest import mock

import redis
from fastapi.testclient import TestClient

import api_main as api

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
try:
    _redis = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=1)
    _redis.ping()
except redis.RedisError:
    _redis = None

KEY_A, KEY_B = "test-key-a", "test-key-b"
CSV = "Time(s),Voltage(V),Current(A),Temperature(C)\n" + "".join(f"{i},3.7,1.0,25\n" for i in range(20))


class WorkflowCacheTests(unittest.TestCase):
    def test_lru_evicts_least_recent(self):
        cache = api.WorkflowCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")
        cache.put("c", 3)
        self.assertIn("a", cache)
        self.assertNotIn("b", cache)
        self.assertEqual(len(cache), 2)


@unittest.skipIf(_redis is None, "needs a running Redis")
class HttpGuardTests(unittest.TestCase):
    def setUp(self):
        self.saved = (api.services.redis_client, api.services.memory_store, api.RATE_LIMIT_PER_MINUTE)
        api.services.redis_client = _redis
        api.services.memory_store = mock.Mock(get_session_owner=mock.Mock(return_value=None))
        self.env = mock.patch.dict(os.environ, {"API_KEYS": f"{KEY_A},{KEY_B}"})
        self.env.start()
        # No `with`: the lifespan (model loading) is not run.
        self.client = TestClient(api.app)
        for key in _redis.scan_iter("ratelimit:*"):
            _redis.delete(key)

    def tearDown(self):
        self.env.stop()
        api.services.redis_client, api.services.memory_store, api.RATE_LIMIT_PER_MINUTE = self.saved

    def upload(self, key=KEY_A, body=CSV, **data):
        return self.client.post("/upload_csv", files={"file": ("d.csv", body, "text/csv")},
                                data=data, headers={"X-API-Key": key} if key else {})

    def test_missing_or_wrong_key_is_401(self):
        self.assertEqual(self.upload(key=None).status_code, 401)
        self.assertEqual(self.upload(key="wrong").status_code, 401)

    def test_no_configured_keys_refuses_everything(self):
        with mock.patch.dict(os.environ, {"API_KEYS": ""}):
            self.assertEqual(self.upload().status_code, 503)

    def test_upload_keeps_only_needed_columns(self):
        body = "Time(s),Voltage(V),Current(A),Temperature(C),Note\n0,3.7,1,25,x\n"
        response = self.upload(body=body)
        self.assertEqual(response.status_code, 200)
        sid = response.json()["session_id"]
        self.assertNotIn("Note", _redis.get(f"battery:data:{sid}"))
        self.assertEqual(_redis.get(f"battery:owner:{sid}"), api.caller_id(KEY_A))

    def test_csv_without_required_columns_is_400(self):
        response = self.upload(body="a,b\n1,2\n")
        self.assertEqual(response.status_code, 400)
        self.assertIn("缺少", response.json()["message"])

    def test_attach_csv_to_manual_session_and_reset_chemistry(self):
        api.services.memory_store.get_session_owner.return_value = api.caller_id(KEY_A)
        sid = str(api.uuid.uuid4())
        self.addCleanup(_redis.delete, api.data_key(sid), api.meta_key(sid), api.owner_key(sid))
        self.assertFalse(api.has_data(sid))
        response = self.upload(session_id=sid, chemistry='LFP')
        self.assertEqual(response.json()['session_id'], sid)
        self.assertEqual(api.load_data(sid)[1], {'chemistry': 'LFP'})
        self.assertEqual(self.upload(key=KEY_B, session_id=sid).status_code, 404)
        self.assertEqual(self.upload(session_id=sid).status_code, 200)
        self.assertEqual(api.load_data(sid)[1], {})
        self.assertTrue(api.has_data(sid))
        self.assertGreater(_redis.ttl(api.data_key(sid)), 0)

    def test_oversized_csv_is_413(self):
        with mock.patch.object(api, "MAX_CSV_BYTES", 100):
            self.assertEqual(self.upload().status_code, 413)

    def test_too_many_rows_is_400(self):
        with mock.patch.object(api, "MAX_CSV_ROWS", 5):
            self.assertEqual(self.upload().status_code, 400)

    def test_other_callers_session_is_404(self):
        sid = self.upload().json()["session_id"]
        response = self.client.post("/diagnose", json={"query": "hi", "session_id": sid},
                                    headers={"X-API-Key": KEY_B})
        self.assertEqual(response.status_code, 404)

    def test_rate_limit_returns_429_with_retry_after(self):
        api.RATE_LIMIT_PER_MINUTE = 2
        codes = [self.upload().status_code for _ in range(3)]
        self.assertEqual(codes[:2], [200, 200])
        self.assertEqual(codes[2], 429)
        # Another key has its own budget.
        self.assertEqual(self.upload(key=KEY_B).status_code, 200)

    def test_conversation_ids_are_namespaced_per_caller(self):
        req = api.QueryRequest(query="q", session_id="s", conversation_id="c")
        a = api.conversation_for(req, api.Caller(id=api.caller_id(KEY_A)))
        b = api.conversation_for(req, api.Caller(id=api.caller_id(KEY_B)))
        self.assertNotEqual(a, b)


class ProbeFlagTests(unittest.TestCase):
    def test_probe_requires_flag_and_request(self):
        source = open(api.__file__, encoding="utf-8").read()
        self.assertIn("if include_probe and ENABLE_EVAL_PROBE:", source)


if __name__ == "__main__":
    unittest.main()
