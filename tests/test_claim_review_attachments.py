"""区分可见媒体背景、已登记消息类型和可用于动作判读的文本依据。"""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
from claim_field_review import (FIELD_REVIEW_MARKER, build_field_review_input,
                                parse_field_checks, review_claim_fields)
from claim_fixtures import claim_response, claim_revision
from claim_ledger import compile_claims, audit_claim_report, render_claim_report, generate_claims
from report_generation import prepare_final_input
from test_claim_field_review import passing_checks
from test_claim_retrieval import source


def fixture():
    ledger = source({77: '[文件] 练习.md', 78: '我会修改', 125: '[图片]'},
                    type_overrides={77: '文件消息', 125: '图片消息'}, session_break=80)
    questions = [{'proposition': '合成命题', 'support_queries': ['我会修改'],
                  'challenge_queries': ['不存在的原话']}]
    prepared = prepare_final_input('合成', '', '', '', [], ledger=ledger, review_questions=questions)
    prepared.prompt += '\n' + FIELD_REVIEW_MARKER
    response = claim_response('对方在文件讨论中表示会修改。', kind='fact',
                              supporting_evidence=['P_79'], counter_review='not_found_in_selected')
    compiled = compile_claims(response, ledger, prepared, 'analysis')
    return ledger, prepared, compiled


def response(data):
    checks = passing_checks(data)
    checks['field_checks'][0]['basis'] = [{
        'statement': '对方在文件讨论中表示会修改', 'sources': [
            {'id': 'P_79', 'quote': '我会修改', 'usage': 'assertion'},
            {'id': 'P_78', 'quote': '[文件] 练习.md', 'usage': 'context'}]}]
    return checks


class ClaimReviewAttachmentTests(unittest.TestCase):
    def setUp(self):
        self.ledger, self.prepared, self.compiled = fixture()
        self.prompt, self.data, _ = build_field_review_input(
            self.compiled['claims'][0], self.prepared, self.ledger)

    def test_visible_attachment_background_does_not_trigger_a_protocol_retry(self):
        self.assertIn('[文件] 练习.md', self.prompt)
        self.assertNotIn('P_126', self.data['_basis_sources'])
        result = parse_field_checks(json.dumps(response(self.data)), self.data)
        self.assertEqual(result['verdict'], 'pass')

    def test_attachment_contents_and_unselected_sources_still_fail(self):
        for change in ({'quote': '练习已完成'}, {'id': 'P_126', 'quote': '[图片]'}):
            checks = response(self.data)
            checks['field_checks'][0]['basis'][0]['sources'][1].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, '来源|引语'):
                parse_field_checks(json.dumps(checks), self.data)

    def test_attachment_assertion_is_not_registered_and_preserves_semantic_failure(self):
        checks = response(self.data)
        checks['field_checks'][0]['basis'][0]['sources'][1]['usage'] = 'assertion'
        checks['field_checks'][0].update(content_supported=False, reason='文件内容并未解析。')
        result = parse_field_checks(json.dumps(checks), self.data)
        self.assertEqual(result['verdict'], 'revise')
        self.assertEqual(result['checks'], checks)
        self.assertTrue(any(not row['citations_complete'] for row in result['failures']))
        self.assertTrue(any('media_evidence' in row['reason'] for row in result['failures']))
        with self.assertRaises(ValueError):
            compile_claims(claim_response('对方完成了练习。', kind='fact',
                supporting_evidence=['P_78'], counter_review='not_found_in_selected'),
                self.ledger, self.prepared, 'analysis')

    def test_registered_file_and_emoji_are_reviewed_and_audited_separately_from_text(self):
        ledger = source({76: '[动画表情]', 77: '[文件] 练习.md', 78: '我会修改'},
                        type_overrides={76: '动画表情', 77: '文件消息'})
        prepared = prepare_final_input('合成', '', '', '', [], ledger=ledger, review_questions=[
            {'proposition': '修改', 'support_queries': ['我会修改'], 'challenge_queries': ['放弃']}])
        text = '用户发来文件，对方发过动画表情并表示会修改。'
        options = dict(kind='fact', supporting_evidence=['P_79'], counter_review='not_found_in_selected')
        request = Mock(side_effect=[claim_response(text, **options),
                                    claim_revision(text, media_evidence=['P_78', 'P_77'], **options)])
        def review(prompt):
            data = json.loads(prompt.split('\n本条草稿及登记引用\n')[1])
            self.assertEqual([r['id'] for r in data['registered_citations']], ['P_79'])
            if request.call_count == 2:
                self.assertEqual([(r['id'], r['sender'], r['type']) for r in data['registered_media']],
                                 [('P_78', 'me', '文件消息'), ('P_77', 'other', '动画表情')])
            checks = passing_checks(data)
            checks['field_checks'][0]['basis'] = [
                {'statement': '用户发来文件', 'sources': [{'id': 'P_78', 'quote': '[文件]'}]},
                {'statement': '对方发过动画表情', 'sources': [{'id': 'P_77', 'quote': '[动画表情]'}]},
                {'statement': '会修改', 'sources': [{'id': 'P_79', 'quote': '我会修改'}]}]
            return json.dumps(checks)
        reviewer = Mock(side_effect=review)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compiled = generate_claims(prepared, ledger, 'analysis', request, attempt_dir=root,
                                       field_review=True, review_request=reviewer)
            self.assertEqual(request.call_count, 2)
            self.assertEqual(reviewer.call_count, 2)
            self.assertIn('P_78、P_77是媒体记录', request.call_args.args[0])
            claim = compiled['claims'][0]
            self.assertEqual(claim['coverage']['positions'], [79])
            self.assertEqual([r['position'] for r in compiled['source_facts']], [79])
            self.assertEqual(claim['media_evidence'], [ledger['source_messages'][i]['message_id'] for i in (77, 76)])
            report = render_claim_report(compiled, '合成')
            self.assertIn('媒体记录', report)
            cp, rp, ip = (root / name for name in ('claims.json', 'report.md', 'input.md'))
            cp.write_text(json.dumps(compiled), encoding='utf-8')
            rp.write_text(report, encoding='utf-8')
            ip.write_text(prepared.prompt, encoding='utf-8')
            self.assertEqual(audit_claim_report(cp, rp, ledger, '合成', ip, 'analysis'), 1)
            compiled['semantic_review']['reviews'][0]['field_checks'][0]['basis'][0]['sources'][0]['quote'] = '练习'
            cp.write_text(json.dumps(compiled), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '不能截取附件名'):
                audit_claim_report(cp, rp, ledger, '合成', ip, 'analysis')

    def test_misplaced_draft_media_is_not_promoted_to_text_support(self):
        request = Mock(return_value=claim_response('用户发送文件，对方表示会修改。', kind='fact',
                       supporting_evidence=['P_78', 'P_79'], counter_review='not_found_in_selected'))
        with tempfile.TemporaryDirectory() as temporary:
            compiled = generate_claims(self.prepared, self.ledger, 'analysis', request,
                                       attempt_dir=Path(temporary), allow_repair=False)
        self.assertEqual(compiled['claims'][0]['media_evidence'], [self.ledger['source_messages'][77]['message_id']])
        self.assertEqual(compiled['claims'][0]['coverage']['positions'], [79])
        request.assert_called_once()

    def test_media_require_actual_visibility_and_cannot_support_actions_or_quotes(self):
        for changes, reason in [
                ({'media_evidence': ['P_79']}, '可见媒体'),
                ({'media_evidence': ['P_126']}, '可见媒体'),
                ({'media_evidence': ['P_78', self.ledger['source_messages'][77]['message_id']]}, '重复'),
                ({'media_evidence': [78]}, '数组'),
                ({'supporting_evidence': []}, '支持证据'),
                ({'text': '原话为“练习.md”。'}, '引语'),
                ({'time_links': [{'from_id': 'P_78', 'to_id': 'P_79'}]}, '时间关系'),
                ({'actions': [dict(evidence_id='P_78', quote='练习.md', actor=None,
                                   target=None, state='reported_done', confirmation=None)]}, '支持引文')]:
            options = dict(kind='fact', supporting_evidence=['P_79'], counter_review='not_found_in_selected',
                           media_evidence=['P_78'])
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, reason):
                compile_claims(claim_response(**(options | changes)), self.ledger, self.prepared, 'analysis')
        self.prepared.prompt = self.prepared.prompt.replace('[文件] 练习.md', '[文件] 其他.md')
        with self.assertRaisesRegex(ValueError, '完整展示'):
            compile_claims(claim_response(**options), self.ledger, self.prepared, 'analysis')

    def test_registration_does_not_override_a_negative_semantic_verdict(self):
        checks = response(self.data)
        checks['field_checks'][0]['basis'][0]['sources'][1]['usage'] = 'assertion'
        checks['field_checks'][0].update(content_supported=False, reason='附件不能证明任务完成。')
        self.data['registered_media'] = [{'id': 'P_78', 'sender': 'me', 'type': '文件消息', 'position': 78}]
        result = parse_field_checks(json.dumps(checks), self.data)
        self.assertEqual(result['verdict'], 'revise')
        self.assertFalse(result['failures'][0]['content_supported'])

    def test_saved_attachment_background_is_rechecked_by_report_audit(self):
        calls = []

        def review(prompt):
            calls.append(prompt)
            data, _ = json.JSONDecoder().raw_decode(prompt.split('\n本条草稿及登记引用\n', 1)[1])
            return json.dumps(response(data))

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.compiled['semantic_review'] = review_claim_fields(
                self.compiled, self.prepared, self.ledger, review, directory, cache={})
            self.assertEqual(len(calls), 1)
            source = self.compiled['semantic_review']['reviews'][0]['field_checks'][0]['basis'][0]['sources'][1]
            self.assertEqual(source['id'], self.ledger['source_messages'][77]['message_id'])
            input_path, claim_path, report_path = [directory / name for name in ('input.md', 'claims.json', 'report.md')]
            input_path.write_text(self.prepared.prompt, encoding='utf-8')
            report_path.write_text(render_claim_report(self.compiled, '合成'), encoding='utf-8')
            claim_path.write_text(json.dumps(self.compiled), encoding='utf-8')
            self.assertEqual(audit_claim_report(claim_path, report_path, self.ledger,
                                               '合成', input_path, 'analysis'), 1)
            for change in ({'quote': '练习已完成'}, {'usage': 'assertion'}, {'id': 'M_unknown'}):
                changed = deepcopy(self.compiled)
                changed['semantic_review']['reviews'][0]['field_checks'][0]['basis'][0]['sources'][1].update(change)
                claim_path.write_text(json.dumps(changed), encoding='utf-8')
                with self.subTest(change=change), self.assertRaises(ValueError):
                    audit_claim_report(claim_path, report_path, self.ledger, '合成', input_path, 'analysis')
