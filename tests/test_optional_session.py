"""Both file-free sessions and the original upload path use the same diagnosis graph."""
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

import api_main as api
from test_agents import build, plan


class OptionalSessionTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app, headers={'X-API-Key': 'test-a'})
        self.addCleanup(self.client.close)
        self.enterContext(patch.dict(os.environ, {'API_KEYS': 'test-a,test-b', 'ENABLE_PLANNER_ROUTING': '1'}))
        self.enterContext(patch.object(api, 'enforce_rate_limit'))
        self.enterContext(patch.object(api, 'user_workflows', api.WorkflowCache(2)))
        self.enterContext(patch.object(api.services, 'redis_client', Mock(get=Mock(return_value=None))))
        self.store = self.enterContext(patch.object(api.services, 'memory_store', Mock()))
        self.store.get_session_owner.return_value = api.caller_id('test-a')
        self.store.get_agent_session.return_value = None
        self.store.recent_messages.return_value = []
        self.create = self.enterContext(patch.object(api, 'create_workflow_from_chunks'))
        self.create.return_value.collection_name = 'fixture'
        self.writer = self.enterContext(patch.object(api.app.state, 'traces', Mock(), create=True))

    def test_builtin_and_missing_csv_follow_up(self):
        graph, _, _ = build([plan(need_data=True)], [])
        graph.collection_name = 'fixture'
        self.create.return_value = graph
        result = self.client.post('/sessions')
        self.assertEqual(result.json()['source'], 'builtin')
        sid = result.json()['session_id']
        self.assertEqual(self.writer.submit.call_args.args[0]['endpoint'], '/sessions')
        self.assertEqual(self.writer.submit.call_args.args[0]['request_id'], result.headers['X-Request-ID'])
        self.assertEqual(len(self.create.call_args.args[1]), 46)
        self.assertEqual(self.store.save_agent_session.call_args.kwargs['owner'], api.caller_id('test-a'))
        with patch.object(api, 'held_conversation_lock'):
            answer = self.client.post('/diagnose', json={'session_id': sid, 'query': '分析我的 CSV 数据'}).json()
        self.assertEqual(answer['plan']['route'], 'clarify')
        self.assertFalse(answer['plan']['data_available'])
        self.assertIn('CSV', answer['diagnosis'])

    def test_only_pdf_and_custom_restore_never_replaced_by_default(self):
        page = Mock(extract_text=Mock(return_value='专用手册'))
        with patch.object(api, 'PdfReader', return_value=SimpleNamespace(pages=[page])):
            result = self.client.post('/build_agent', files={'file': ('demo.pdf', b'example')}).json()
        self.assertEqual(result['source'], 'custom')
        sid = result['session_id']
        self.store.get_agent_session.return_value = {'chunks': ['专用手册']}
        with patch.object(api, 'user_workflows', api.WorkflowCache(1)):
            for _ in range(2):
                existing = self.client.post('/sessions', data={'session_id': sid}).json()
                self.assertEqual(existing['source'], 'existing')
        self.assertEqual(self.create.call_count, 2)
        self.create.assert_called_with(sid, ['专用手册'])
        self.store.save_agent_session.assert_called_once()

    def test_csv_first_uses_same_session_when_no_pdf(self):
        sid = 'csv-first'
        res = self.client.post('/sessions', data={'session_id': sid})
        self.assertEqual(res.json(), {'status': 'success', 'session_id': sid, 'source': 'builtin'})
        self.assertIn(sid, api.user_workflows)

    def test_ownership_before_any_changes(self):
        self.assertEqual(self.client.post('/sessions', headers={'X-API-Key': ''}).status_code, 401)
        for endpoint in ('/sessions', '/build_agent', '/upload_csv'):
            r = self.client.post(endpoint, data={'session_id': 'private'}, headers={'X-API-Key': 'test-b'},
                                 files={'file': ('other', b'example')})
            self.assertEqual(r.status_code, 404)
        self.create.assert_not_called()
        self.store.save_agent_session.assert_not_called()

    def test_missing_manual_or_failed_database_never_publishes(self):
        with patch.object(api, 'BUILTIN_MANUAL', api.ROOT / 'does-not-exist.txt'):
            res = self.client.post('/sessions')
        self.assertEqual(res.status_code, 503)
        self.assertNotIn('does-not-exist', res.text)
        self.create.assert_not_called()
        self.store.save_agent_session.side_effect = RuntimeError('PRIVATE')
        res = self.client.post('/sessions')
        self.assertEqual(res.status_code, 503)
        self.assertNotIn('PRIVATE', res.text)
        self.assertEqual(len(api.user_workflows), 0)


class ChatPageTests(unittest.TestCase):
    def test_attach_after_question_and_forget_uploads_on_reset(self):
        from streamlit.testing.v1 import AppTest

        with patch('requests.post') as post:
            post.return_value.json.return_value = {'status': 'success', 'session_id': 'demo'}
            page = AppTest.from_file(str(api.ROOT / 'main.py'), default_timeout=20).run()
            page.session_state.session_id = 'demo'
            page.session_state.agent_ready = True
            page.session_state.chat_history = [('question', 'answer')]
            previous = page.session_state.conversation_id
            page.file_uploader[0].upload('demo.csv', b'Voltage,Current,Temperature\n3.7,1,20\n', 'text/csv').run()
            self.assertEqual(post.call_args.kwargs['data']['session_id'], 'demo')
            self.assertEqual(page.session_state.conversation_id, previous)
            self.assertEqual(len(page.session_state.chat_history), 1)
            page.file_uploader[1].upload('demo.pdf', b'example', 'application/pdf').run()
            self.assertEqual(post.call_count, 1)
            next(b for b in page.button if '使用这份手册' in b.label).click().run()
            self.assertTrue(post.call_args.args[0].endswith('/build_agent'))
            self.assertNotEqual(page.session_state.conversation_id, previous)
            self.assertEqual(page.session_state.manual_name, 'demo.pdf')
            next(b for b in page.button if '清空资料' in b.label).click().run()
            page.run()
            self.assertFalse(page.exception or page.error)
            self.assertIsNone(page.session_state.session_id)
            self.assertTrue(all(not widget.value for widget in page.file_uploader))
            self.assertEqual(post.call_count, 2)

    def test_no_files_first_message_and_reset(self):
        from streamlit.testing.v1 import AppTest

        calls = []

        def post(url, **kwargs):
            calls.append(url.rsplit('/', 1)[-1])
            result = Mock(status_code=200)
            result.json.return_value = {'status': 'success', 'session_id': 'demo'}
            result.__enter__ = Mock(return_value=result)
            result.__exit__ = Mock(return_value=False)
            result.iter_lines.return_value = [b'data: ' + json.dumps({'type': t, 'content': 'ok'}).encode()
                                              for t in ('status', 'token', 'done')]
            return result

        with patch('requests.post', post):
            page = AppTest.from_file(str(api.ROOT / 'main.py'), default_timeout=20).run()
            self.assertFalse(calls)
            for question in ('P3001 是什么故障？', '有什么原因？'):
                page.chat_input[0].set_value(question).run()
                self.assertFalse(page.exception or page.error)
            self.assertEqual(calls, ['sessions', 'diagnose_stream', 'diagnose_stream'])
            self.assertEqual(len(page.session_state.chat_history), 2)
            previous = page.session_state.conversation_id
            next(b for b in page.button if '新对话' in b.label).click().run()
            self.assertNotEqual(page.session_state.conversation_id, previous)
            self.assertEqual(page.session_state.session_id, 'demo')
            next(b for b in page.button if '清空资料' in b.label).click().run()
            self.assertIsNone(page.session_state.session_id)
            self.assertFalse(page.session_state.chat_history or page.session_state.agent_ready)
