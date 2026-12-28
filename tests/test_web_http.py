"""本机 HTTP 集成测试；仅用合成对话，绝不调用付费模型。"""
import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from http.server import ThreadingHTTPServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
from web_app import WebService, make_handler
from test_conversation_formats import ALPHA_CHAT, canonical_chat


class WebHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.service = WebService(self.root)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(self.service, 0))
        self.port = self.server.server_address[1]
        self.server.RequestHandlerClass = make_handler(self.service, self.port)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        result = response.status, response.read()
        connection.close()
        return result

    def test_private_api_requires_token_and_rejects_foreign_origin(self):
        self.assertEqual(self.request('GET', '/api/jobs')[0], 403)
        headers = {'X-Dialograph-Token': self.service.token, 'Origin': 'https://untrusted.example'}
        self.assertEqual(self.request('POST', '/api/jobs', '{}', headers)[0], 403)
        self.assertEqual(self.request('GET', '/api/bootstrap', headers={'Host': 'untrusted.example'})[0], 403)
        self.assertEqual(self.request('GET', '/.env')[0], 404)
        self.assertEqual(self.request('GET', '/talks/private.json')[0], 404)

    def test_rejected_post_does_not_parse_or_wait_for_missing_body(self):
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=2)
        self.addCleanup(connection.close)
        connection.request('POST', '/api/jobs', headers={'Content-Length': '256'})
        response = connection.getresponse()
        self.assertEqual(response.status, 403)
        self.assertIn('请求来源无效', json.loads(response.read())['error'])
        for _ in range(12):
            status, body = self.request('POST', '/api/jobs', b'{' * 8192)
            self.assertEqual(status, 403)
            self.assertIn('请求来源无效', json.loads(body)['error'])
        self.assertFalse(self.service.jobs)

    def test_frontend_modules_are_served_in_declared_order(self):
        frontend = self.root / 'frontend'
        frontend.mkdir()
        source = Path(__file__).resolve().parents[1] / 'frontend'
        for name in ('index.html', 'app.js', 'report-markdown.js', 'styles.css'):
            raw = (source / name).read_bytes()
            (frontend / name).write_bytes(raw)
            code, content = self.request('GET', '/' + name)
            self.assertEqual(code, 200, name)
            self.assertEqual(content, raw)
        html = (frontend / 'index.html').read_text(encoding='utf-8')
        self.assertLess(html.index('./report-markdown.js'), html.index('./app.js'))
        self.assertEqual(self.request('GET', '/report-markdown.js/../README.md')[0], 404)

    def test_import_preprocess_poll_and_download(self):
        fixture = Path(__file__).parent / 'fixtures' / 'web_smoke.json'
        self.assert_preprocess_upload('smoke.json', fixture.read_bytes(), 12)

    def test_alpha_and_canonical_import_preprocess_poll_and_download(self):
        self.assert_preprocess_upload('alpha.md', ALPHA_CHAT.encode('utf-8'), 3)
        self.assert_preprocess_upload('canonical.json', json.dumps(canonical_chat()).encode('utf-8'), 2)

    def test_custom_redaction_terms_reach_worker_and_downloaded_report(self):
        data = canonical_chat()
        data['messages'][0]['content'] = '合成单位 电话13800138000'
        job_id = self.assert_preprocess_upload('privacy.json', json.dumps(data).encode('utf-8'), 2,
                                               redaction_terms=['合成单位'])
        headers = {'X-Dialograph-Token': self.service.token}
        code, raw = self.request('GET', f'/api/outputs/{job_id}/preprocess', headers=headers)
        self.assertEqual(code, 200)
        content = json.loads(raw)['content']
        self.assertNotIn('合成单位', content)
        self.assertNotIn('13800138000', content)
        self.assertIn('[自定义1]', content)
        self.assertIn('[手机号1]', content)

    def assert_preprocess_upload(self, name, content, expected_count, redaction_terms=None):
        headers = {'X-Dialograph-Token': self.service.token, 'Content-Type': 'application/octet-stream'}
        code, raw = self.request('POST', '/api/import?name=' + name, content, headers)
        self.assertEqual(code, 201)
        chat = json.loads(raw)
        code, raw = self.request('POST', '/api/jobs', json.dumps({'chat_id': chat['id'], 'mode': 'preprocess',
                                                               'redaction_terms': redaction_terms or []}), headers)
        self.assertEqual(code, 202)
        job_id = json.loads(raw)['id']
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            code, raw = self.request('GET', f'/api/jobs/{job_id}', headers=headers)
            state = json.loads(raw)
            if state['status'] not in {'queued', 'running'}:
                break
            time.sleep(.05)
        self.assertEqual(state['status'], 'completed', state.get('message'))
        self.assertEqual(state['stats']['total_messages'], expected_count)
        code, raw = self.request('GET', f'/api/outputs/{job_id}/stats?download=1', headers=headers)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)['total_messages'], expected_count)
        self.assertEqual(self.request('GET', f'/api/outputs/{job_id}/secret', headers=headers)[0], 400)
        restored = WebService(self.root)
        self.assertEqual(restored.snapshot(job_id)['status'], 'completed')
        return job_id

    def test_invalid_json_shapes_return_errors_without_starting_a_job(self):
        headers = {'X-Dialograph-Token': self.service.token, 'Content-Type': 'application/json'}
        for data in [[], {'mode': []}, {'retry_of': []}, {'mode': 'preprocess', 'chunk_size': -1}]:
            with self.subTest(data=data):
                self.assertEqual(self.request('POST', '/api/jobs', json.dumps(data), headers)[0], 400)
        self.assertEqual(self.service.snapshot(), [])


if __name__ == '__main__':
    unittest.main()
