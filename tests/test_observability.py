import asyncio
import json
import logging
import os
import queue
from datetime import timedelta
import tempfile
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from sqlalchemy import create_engine

import api_main as api
from observability.logging_config import BoundedHandler, emit, LogWriter, recent_errors, TIMINGS
from observability.middleware import RequestMiddleware
from observability.request_context import Run, current
from observability.trace_store import TraceStore, runs
from test_agents import build, plan, PASS, QUESTION
from test_retrieval import retriever


class EventTests(unittest.TestCase):
    def test_remote_metadata_allowlist(self):
        rid = str(uuid.uuid4())
        self.assertEqual(api.trace_fields({'request_id':rid,'thread_id':'PRIVATE'}), {'request_id':rid})
        self.assertEqual(api.trace_fields({'request_id':'PRIVATE'}), {})
        self.assertEqual(api.trace_fields({'error':'PRIVATE'}), {'error':'redacted'})

    def test_rotation_and_module_filter(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
                'LOG_DIR': folder, 'LOG_MAX_BYTES': '400', 'LOG_BACKUP_COUNT': '2'}):
            logs = LogWriter()
            try:
                for _ in range(8):
                    emit('trace.write_failed', logging.ERROR, error_code='POSTGRES_UNAVAILABLE', detail='PRIVATE')
            finally:
                logs.close()
            self.assertEqual(len(list(Path(folder).glob('error.jsonl.*'))), 2)
            result = recent_errors(1, 'trace_store', 'POSTGRES_UNAVAILABLE', 0, 1)
            self.assertTrue(result['has_more'])
            self.assertNotIn('PRIVATE', str(result))
            self.assertFalse(recent_errors(1, 'agents', '', 0, 1)['items'])

    def test_file_write_failure_is_counted_and_recovers(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'LOG_DIR': folder}):
            logs = LogWriter()
            try:
                with patch.object(logs.listener.handlers[1].stream, 'write', side_effect=OSError('PRIVATE')), \
                        patch('sys.stderr') as err:
                    emit('request.started')
                    logs.handler.queue.join()
                    self.assertEqual(logs.failures, 1)
                    self.assertNotIn('PRIVATE', str(err.write.call_args_list))
                emit('request.finished')
            finally:
                logs.close()
            self.assertEqual(json.loads((Path(folder)/'app.jsonl').read_text())['event'], 'request.finished')

    def test_full_queues_are_counted_without_waiting(self):
        handler = BoundedHandler(queue.Queue(1))
        handler.enqueue('one')
        with patch('sys.stderr') as err:
            handler.enqueue('two')
            self.assertTrue(err.write.called)
        self.assertEqual(handler.dropped, 1)
        store = TraceStore.__new__(TraceStore)
        store.queue, store.dropped = queue.Queue(1), 0
        store.submit({}, [])
        store.submit({}, [])
        self.assertEqual(store.dropped, 1)

    def test_final_rejection_is_not_an_extra_retry(self):
        run = Run('/diagnose')
        for name in ['diagnosis','reviewer','retrieval','diagnosis','reviewer','finalize']:
            run.span(name, {'verdict':'REJECT'} if name == 'reviewer' else {})
        self.assertEqual(run.spans[-1]['attributes']['actual_retries'], 1)

    def test_log_files_are_json_and_exclude_free_text(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'LOG_DIR': folder}):
            logs = LogWriter()
            try:
                emit('request.started', query='PRIVATE', api_key='PRIVATE', agent='PRIVATE', duration_ms='PRIVATE')
                emit('request.finished', logging.ERROR, error_code='AUTH_FAILED', detail='PRIVATE')
            finally:
                logs.close()
            for name, count in [('app', 2), ('error', 1)]:
                text = (Path(folder) / (name+'.jsonl')).read_text(encoding='utf8')
                self.assertNotIn('PRIVATE', text)
                rows = [json.loads(line) for line in text.splitlines()]
                self.assertEqual(len(rows), count)
                self.assertEqual(rows[-1]['error_code'], 'AUTH_FAILED')

    def test_retrieval_timings_are_per_invocation_and_cover_early_returns(self):
        engine = retriever(min_score=5)
        first = engine.retrieve('P3001', recall_query='互锁')
        second = engine.retrieve('no matching entry')
        self.assertTrue(first.metrics['rewritten'])
        self.assertTrue(first.metrics['code_hit'])
        self.assertEqual(first.metrics['bm25_count'], 10)
        self.assertEqual(second.metrics['bm25_count'], 5)
        self.assertTrue(second.metrics['no_evidence'])
        self.assertEqual(second.metrics['returned_count'], 0)
        self.assertEqual(first.candidates, first.metrics['rerank_count'])
        empty = engine.retrieve('')
        self.assertEqual(empty.metrics['candidate_count'], 0)
        for item in (first, second, empty):
            self.assertTrue(all(item.metrics[k] >= 0 for k in TIMINGS))

    def test_disconnect_is_not_success(self):
        async def fake(scope, receive, send):
            await send({'type':'http.response.start','status':200,'headers':[]})
            await receive()

        async def disconnect():
            return {'type':'http.disconnect'}

        writer = Mock()
        scope = {'type':'http','path':'/diagnose_stream','app':SimpleNamespace(state=SimpleNamespace(traces=writer))}
        asyncio.run(RequestMiddleware(fake)(scope, disconnect, unittest.mock.AsyncMock()))
        self.assertEqual(writer.submit.call_args.args[0]['status'], 'disconnected')


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)
        self.writer = Mock()
        self.enterContext(patch.object(api.app.state, 'traces', self.writer, create=True))
        self.enterContext(patch.dict(os.environ, {'API_KEYS': 'test-only', 'MONITOR_ADMIN_KEY': ''}))
        self.enterContext(patch.object(api, 'enforce_rate_limit'))
        self.enterContext(patch.object(api, 'check_owner'))
        self.find = self.enterContext(patch.object(api, 'find_workflow'))
        self.headers = {'X-API-Key': 'test-only'}
        self.payload = {'query': 'PRIVATE', 'session_id': 'PRIVATE'}

    def test_rejected_requests_have_ids_and_no_raw_data(self):
        for headers, payload, status in [({}, self.payload, 401), (self.headers, {'query': 'PRIVATE'}, 422)]:
            response = self.client.post('/diagnose', headers=headers, json=payload)
            self.assertEqual(response.status_code, status)
            self.assertEqual(response.json()['request_id'], response.headers['X-Request-ID'])
            self.assertNotIn('PRIVATE', response.text)
        self.assertIsNone(current.get())

    def test_concurrent_thread_ids_match_headers(self):
        def simulate(*args):
            return {'id': api.graph_config('s','c')['metadata']['request_id']}

        def send(_):
            res = self.client.post('/diagnose', headers=self.headers, json=self.payload)
            self.assertEqual(res.json()['id'], res.headers['X-Request-ID'])
            return res.json()['id']

        with patch.object(api, 'run_diagnosis', simulate), ThreadPoolExecutor(4) as pool:
            self.assertEqual(len(set(pool.map(send, range(12)))), 12)

    def test_stream_error_is_not_an_http_success_in_metrics(self):
        for error, code in [(api.ConversationBusy('PRIVATE'), 'CONVERSATION_BUSY'),
                            (RuntimeError('PRIVATE'), 'GRAPH_EXECUTION_FAILED')]:
            with patch.object(api, 'run_diagnosis', side_effect=error):
                res = self.client.post('/diagnose_stream', json=self.payload, headers=self.headers)
            self.assertEqual(res.status_code, 200)
            self.assertNotIn('PRIVATE', res.text)
            event = json.loads(res.text[6:])
            self.assertEqual(event['error_code'], code)
            self.assertEqual(event['request_id'], res.headers['X-Request-ID'])
            self.assertEqual(self.writer.submit.call_args.args[0]['status'], 'failed')

    def test_callback_path_is_safe_and_ordered(self):
        reject = json.dumps({'verdict':'REJECT', 'issues':['PRIVATE'], 'missing_evidence':'绝缘电阻'})
        graph, _, _ = build([plan(search_query='P3001 高压互锁'), reject, PASS],
                            ['稿一（来源：P3001），按 S02 断电验电（来源：S02）',
                             '稿二（来源：P3001、P3002），按 S02 断电验电（来源：S02）'])
        self.find.return_value = graph
        with patch.object(api, 'held_conversation_lock'), patch.object(api.services, 'memory_store', Mock(recent_messages=Mock(return_value=[]))):
            response = self.client.post('/diagnose_stream', headers=self.headers,
                                        json={'query':QUESTION, 'session_id':'PRIVATE'})
        events = [json.loads(line[6:])['type'] for line in response.text.splitlines() if line]
        self.assertEqual((events[0], events[-1]), ('status','done'))
        row, spans = self.writer.submit.call_args.args
        self.assertEqual(row['status'], 'success')
        self.assertGreater(row['first_token_ms'], row['first_status_ms'])
        self.assertNotIn('PRIVATE', str((row, spans)))
        self.assertNotIn('绝缘电阻', str(spans))
        self.assertEqual([s['sequence'] for s in spans], list(range(1,12)))
        self.assertEqual(spans[5]['status'], 'rejected')
        self.assertTrue(spans[6]['attributes']['supplementary'])
        self.assertEqual(spans[-1]['attributes']['actual_retries'], 1)
        self.assertTrue(all(s['attributes']['start_ms'] >= 0 for s in spans))
        self.assertIn('rerank_ms', spans[6]['attributes'])

    def test_admin_is_fail_closed(self):
        self.assertEqual(self.client.get('/monitor/errors').status_code, 503)
        self.assertEqual(self.client.get('/monitor/runs').status_code, 503)
        secret = uuid.uuid4().hex
        with patch.dict(os.environ, {'MONITOR_ADMIN_KEY':secret}):
            self.assertEqual(self.client.get('/monitor/runs', headers=self.headers).status_code, 401)
            self.writer.search.return_value = {'items': [], 'has_more': False}
            res = self.client.get('/monitor/runs', headers={'X-Monitor-Key':secret})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.headers['cache-control'], 'no-store')


@unittest.skipUnless(os.getenv('TEST_DATABASE_URL'), 'requires real PostgreSQL')
class PersistenceTests(unittest.TestCase):
    def test_failed_transaction_recovery_and_expiry(self):
        engine = create_engine(os.environ['TEST_DATABASE_URL'])
        self.addCleanup(engine.dispose)
        store = TraceStore(engine)
        self.addCleanup(store.close)
        run = Run('/diagnose')
        run.span('finalize', {'unsupported': True, 'refusal_match': True})
        row, spans = run.snapshot('success', 200)
        with patch.object(store.engine, 'begin', side_effect=RuntimeError('PRIVATE')):
            store.submit(row, spans)
            store.queue.join()
        self.assertEqual(store.failed, 1)
        self.assertIsNone(store.detail(run.request_id))
        store.submit(row, spans)
        store.queue.join()
        try:
            self.assertTrue(store.detail(run.request_id))
            totals = store.summary(1)['totals']
            self.assertGreaterEqual(totals['refusals'], 1)
            self.assertGreaterEqual(totals['unsupported'], totals['refusals'])
            with engine.begin() as conn:
                conn.execute(runs.update().where(runs.c.request_id == run.request_id)
                             .values(created_at=run.created_at-timedelta(days=1001)))
            # Never purge unrelated entries even in a shared test schema.
            with patch('observability.trace_store.since', return_value=run.created_at-timedelta(days=1000)):
                self.assertGreaterEqual(store.prune(1000), 1)
                self.assertTrue(store.detail(run.request_id))
                store.prune(1000, dry_run=False, request_id=run.request_id)
                self.assertIsNone(store.detail(run.request_id))
        finally:
            with engine.begin() as conn:
                conn.execute(runs.delete().where(runs.c.request_id == run.request_id))

    def test_round_trip_after_restart(self):
        engine = create_engine(os.environ['TEST_DATABASE_URL'])
        self.addCleanup(engine.dispose)
        run = Run('/diagnose')
        run.span('retrieval', {'rag': retriever().retrieve('P3001').metrics})
        run.span('probe', {'rag': retriever().retrieve('P3001').metrics})
        store = TraceStore(engine)
        store.submit(*run.snapshot('success', 200))
        store.close()
        try:
            store = TraceStore(engine)
            self.addCleanup(store.close)
            self.assertEqual(len(store.detail(run.request_id)['spans']), 2)
            self.assertTrue(store.search(1,'success','','retrieval','',5,0)['items'])
            self.assertTrue(store.summary(1)['retrieval'])
        finally:
            with engine.begin() as conn:
                conn.execute(runs.delete().where(runs.c.request_id == run.request_id))
