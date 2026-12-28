"""局部失败不能把未经核验的结论带进报告，也不能丢掉独立通过的结论。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
from claim_fixtures import claim_response, claim_revision, field_review_response, with_reviews
from claim_ledger import audit_claim_report, compile_claims, generate_claims, render_claim_report
from report_generation import prepare_final_input
from test_claim_retrieval import QUESTIONS, source


def draft(text, **options):
    return json.loads(claim_response(text, **options).split('\n<!--')[0])['claims'][0]


def response(*rows):
    return json.dumps({'claims': list(rows)}, ensure_ascii=False)


class PartialReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ledger = source(session_break=60, text_overrides={12: '收到甲', 14: '收到乙', 16: '收到丙'})
        self.prepared = prepare_final_input('合成', '', '', '', [], ledger=self.ledger, review_questions=QUESTIONS)
        self.valid = draft('这次愿意了解情况。', supporting_evidence=['P_79'])
        self.bad = draft('对方说“收到”。', supporting_evidence=['P_9'])

    def generate(self, request, reviewer=None, **kwargs):
        return generate_claims(self.prepared, self.ledger, 'analysis', request, attempt_dir=self.root,
                               review_mode='model' if reviewer else 'human', field_review=bool(reviewer),
                               review_request=reviewer, **kwargs)

    def audit(self, result, body):
        files = [self.root / name for name in ('claims.json', 'report.md', 'input.md')]
        for path, content in zip(files, (json.dumps(result), body, self.prepared.prompt)):
            path.write_text(content, encoding='utf-8')
        return audit_claim_report(files[0], files[1], self.ledger, '合成', files[2], 'analysis')

    def test_ambiguous_quote_is_not_guessed_and_survivors_are_reviewed(self):
        raw = response(self.bad, self.valid)
        with self.assertRaisesRegex(ValueError, '引语'):
            compile_claims(raw, self.ledger, self.prepared, 'analysis')
        request = Mock(return_value=raw)
        reviewer = Mock(side_effect=field_review_response)
        result = self.generate(request, reviewer)
        self.assertEqual(request.call_count, 2)
        repair = request.call_args.args[0]
        self.assertIn('本轮有3处逐字候选', repair)
        self.assertIn('P_13、P_15、P_17', repair)
        reviewer.assert_called_once()
        self.assertEqual(result['omitted_claims'], [{'number': 1, 'stage': 'structure'}])
        self.assertEqual([r['position'] for r in result['source_facts']], [79])
        body = render_claim_report(result, '合成')
        self.assertIn('部分结论未收录', body)
        self.assertNotIn('收到', body)
        self.assertEqual(self.audit(result, body), 1)
        with self.assertRaises(ValueError):
            self.audit({**result, 'omitted_claims': []}, body)
        with self.assertRaises(ValueError):
            self.audit({**result, 'omitted_claims': [{'number': 3, 'stage': 'structure'}]}, body)

    def test_final_review_uses_only_passing_cached_checks_and_original_numbers(self):
        raw = response(self.bad, draft('缺少文件出处。'), self.valid)
        request = Mock(side_effect=[raw, raw, claim_revision('仍缺少文件出处。', claim_number=1)])

        def review(prompt):
            checks = json.loads(field_review_response(prompt))
            if '缺少文件出处' in prompt.split('\n本条草稿及登记引用\n')[-1]:
                checks['field_checks'][0]['citations_complete'] = False
            return json.dumps(checks)

        reviewer = Mock(side_effect=review)
        result = self.generate(request, reviewer)
        self.assertEqual(request.call_count, 3)
        self.assertEqual(reviewer.call_count, 3)
        self.assertEqual(result['omitted_claims'], [{'number': 1, 'stage': 'structure'},
                                                   {'number': 2, 'stage': 'semantics'}])
        self.assertEqual(len(result['semantic_review']['reviews']), 1)
        self.assertEqual(result['claims'][0]['text'], self.valid['text'])
        self.assertEqual(self.audit(result, render_claim_report(result, '合成')), 1)

    def test_invalid_revised_item_does_not_discard_independent_pass(self):
        raw = response(self.valid, draft('待修订的判断。'))
        revision = claim_revision('错误引文“收到”。', claim_number=2)
        request = Mock(side_effect=[raw, revision, revision])

        def review(prompt):
            checks = json.loads(field_review_response(prompt))
            if '待修订的判断' in prompt:
                checks['field_checks'][0]['content_supported'] = False
            return json.dumps(checks)

        reviewer = Mock(side_effect=review)
        result = self.generate(request, reviewer)
        self.assertEqual(reviewer.call_count, 2)
        self.assertEqual(result['omitted_claims'], [{'number': 2, 'stage': 'revision_structure'}])
        self.assertEqual(self.audit(result, render_claim_report(result, '合成')), 1)

    def test_rejected_full_rewrite_cannot_replace_an_already_valid_claim(self):
        initial = response(self.valid, draft('待修订。'))
        unexpected = response(draft('不应替换原有结论。'), draft('未按协议修改。'))
        request = Mock(side_effect=[initial, unexpected, claim_revision('已收窄。', claim_number=2)])

        def review(prompt):
            checks = json.loads(field_review_response(prompt))
            if '待修订。' in prompt:
                checks['field_checks'][0]['content_supported'] = False
            return json.dumps(checks)

        result = self.generate(request, Mock(side_effect=review))
        self.assertEqual([row['text'] for row in result['claims']], [self.valid['text'], '已收窄。'])
        self.assertNotIn('omitted_claims', result)

    def test_malformed_review_is_isolated_after_retry_but_request_failure_propagates(self):
        raw = response(draft('缺少复核。'), self.valid)
        request = Mock(return_value=raw)

        def review(prompt):
            return '{}' if '缺少复核' in prompt else field_review_response(prompt)

        reviewer = Mock(side_effect=review)
        result = self.generate(request, reviewer)
        request.assert_called_once()
        self.assertEqual(reviewer.call_count, 3)
        self.assertEqual(result['omitted_claims'], [{'number': 1, 'stage': 'protocol'}])
        self.assertEqual(self.audit(result, render_claim_report(result, '合成')), 1)
        with self.assertRaisesRegex(RuntimeError, '网络不可用'):
            self.generate(request, Mock(side_effect=RuntimeError('网络不可用')))

    def test_no_survivors_invalid_json_and_strict_calls_still_stop(self):
        for raw, repair in [(response(self.bad), True), ('{"claims":[', True),
                            (response(self.bad, self.valid), False)]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.generate(Mock(return_value=raw), allow_repair=repair)

    def test_web_reports_and_resume_both_disclose_omissions(self):
        from test_web_app import sample_chat
        from web_worker import run_job
        job = self.root / 'job'
        job.mkdir()
        (job / 'input.json').write_text(json.dumps(sample_chat()), encoding='utf-8')
        chunk = json.dumps({key: [] for key in
            ('events', 'relation_signals', 'persona_signals', 'counter_evidence', 'uncertainties')})
        raw = response(draft('合成判断待确认。'), draft('未登记“短句”。'))
        config = SimpleNamespace(api_base='https://example.invalid', api_key='synthetic', model='test')
        for mode in ('human', 'model'):
            events = []
            with self.subTest(mode=mode), patch('web_worker.load_llm_config', return_value=config), \
                 patch('llm_client.call_llm', side_effect=with_reviews([chunk, raw, raw, raw, raw])) as request:
                for resume in (False, True):
                    result = run_job(self.root, job, {'mode': 'full', 'review_mode': mode,
                                                      'resume': resume}, events.append)
                    self.assertEqual(sum('部分结论未收录' in w for w in result['warnings']), 2)
                    self.assertIn('部分结论未收录', events[-1]['message'])
                    for kind in ('analysis', 'persona'):
                        body = (job / result['files'][kind]['path']).read_text(encoding='utf-8')
                        self.assertIn('部分结论未收录', body)
                        self.assertIn('合成判断待确认', body)
                        self.assertNotIn('未登记“短句”', body)
                        self.assertEqual('待人工确认' in body, mode == 'human')
                self.assertEqual(request.call_count, 5 if mode == 'human' else 7)
