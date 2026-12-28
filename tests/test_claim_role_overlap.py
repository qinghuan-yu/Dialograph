"""草稿中有理由的情境限制不重复计入支持，存量账本仍须严格校验。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'agent'))
from claim_fixtures import claim_response, claim_revision, field_review_response
from claim_ledger import audit_claim_report, compile_claims, generate_claims, render_claim_report
from report_generation import prepare_final_input, prepare_persona_input
from test_claim_retrieval import QUESTIONS, source


class ClaimRoleOverlapTests(unittest.TestCase):
    def setUp(self):
        self.data = source(session_break=60)
        self.prepared = prepare_final_input('合成', '', '', '', [], ledger=self.data, review_questions=QUESTIONS)
        self.aliases = self.prepared.retrieval['source_aliases']
        self.options = dict(kind='inference', subject='peer', supporting_evidence=['P_9', 'P_79'],
                            limiting_evidence=[{'evidence_id': 'P_9', 'reason': '当时忙碌，回应有条件。'}],
                            counter_review='not_found_in_selected')
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def generate(self, request, **kwargs):
        return generate_claims(self.prepared, self.data, 'analysis', request, attempt_dir=self.folder,
                               review_mode='human', **kwargs)

    def test_multiple_overlaps_keep_reasons_and_recompute_support_before_audit(self):
        base = json.loads(claim_response(**self.options).split('\n<!--')[0])['claims'][0]
        original = {'claims': [{**base, 'text': f'对方表示愿意了解情况，判断{i}。'} for i in range(8)]}
        original['claims'][1]['supporting_evidence'] = ['P_79', 'P_9']
        original['claims'][2]['limiting_evidence'] = [
            {'evidence_id': self.aliases['P_9'], 'reason': '当时忙碌，回应有条件。'}]
        original['claims'][3]['supporting_evidence'] = [
            self.data['documents'][0]['events'][1]['evidence_id'], 'P_79']
        original['claims'][4]['time_links'] = [{'from_id': 'P_9', 'to_id': 'P_79'}]
        request = Mock(return_value=json.dumps(original))
        result = self.generate(request)
        request.assert_called_once()
        self.assertEqual(json.loads((self.folder / 'attempt_01_response.json').read_text(encoding='utf-8')), original)
        self.assertEqual(len(result['claims']), 8)
        for claim in result['claims']:
            self.assertEqual(claim['supporting_evidence'], [self.aliases['P_79']])
            self.assertEqual(claim['limiting_evidence'], [
                {'evidence_id': self.aliases['P_9'], 'reason': '当时忙碌，回应有条件。'}])
            self.assertEqual(claim['coverage']['positions'], [79])
        self.assertEqual(len(result['claims'][4]['time_intervals']), 1)
        self.assertEqual([row['position'] for row in result['source_facts']], [9, 79])
        cp, rp, ip = (self.folder / name for name in ('claims.json', 'report.md', 'input.md'))
        cp.write_text(json.dumps(result), encoding='utf-8')
        rp.write_text(render_claim_report(result, '合成'), encoding='utf-8')
        ip.write_text(self.prepared.prompt, encoding='utf-8')
        self.assertEqual(audit_claim_report(cp, rp, self.data, '合成', ip, 'analysis'), 8)
        result['claims'][0]['supporting_evidence'].append(self.aliases['P_9'])
        cp.write_text(json.dumps(result), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '重复或重叠'):
            audit_claim_report(cp, rp, self.data, '合成', ip, 'analysis')

    def test_retry_uses_resolved_support_and_still_rejects_unknown_ids(self):
        bad = claim_response(**self.options, time_links=[{'from_id': 'P_9', 'to_id': 'P_9999'}])
        request = Mock(side_effect=[bad, claim_response(**self.options)])
        result = self.generate(request)
        self.assertEqual(request.call_count, 2)
        prompt = request.call_args.args[0]
        self.assertIn('time_links[0]', prompt)
        self.assertIn('"supporting_evidence": ["P_79"]', prompt)
        self.assertIn('"allowed_scopes_for_same_support": ["local"]', prompt)
        self.assertEqual(result['claims'][0]['coverage']['sessions'], 1)

    def test_overlaps_cannot_hide_other_errors_or_make_a_claim_eligible(self):
        counter = {'evidence_id': 'P_9', 'target': '回应', 'reason': '反向材料。'}
        action = dict(evidence_id='P_9', quote='晚点回复你', actor=None, target='你',
                      state='planned', confirmation=None)
        for changes, error in [
            ({'scope': 'repeated'}, '范围超出'),
            ({'supporting_evidence': ['P_9', 'P_6']}, '对方言语'),
            ({'supporting_evidence': ['P_9']}, '支持'),
            ({'actions': [action]}, '支持'),
            ({'counter_evidence': [counter], 'counter_review': 'found'}, '重复或重叠'),
            ({'supporting_evidence': ['P_9', 'P_9', 'P_79']}, '重复或重叠'),
            ({'limiting_evidence': self.options['limiting_evidence'] * 2}, '重复或重叠'),
            ({'limiting_evidence': [{'evidence_id': 'P_9', 'reason': ''}]}, '证据相关性说明'),
            ({'supporting_evidence': ['P_79', 'P_9999'],
              'limiting_evidence': [{'evidence_id': 'P_9999', 'reason': '限制。'}]}, '未知或未入选'),
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, error):
                self.generate(Mock(return_value=claim_response('对方愿意回应。', **(self.options | changes))),
                              allow_repair=False)

    def test_persona_and_semantic_revision_use_the_same_rule_before_review(self):
        prepared = prepare_persona_input('合成', '', '', '', [], '', ledger=self.data, review_questions=QUESTIONS)
        request = Mock(side_effect=[claim_response('愿意了解情况。', report_kind='persona', **self.options),
                                    claim_revision('本次表示愿意了解情况。', **self.options)])
        def review(prompt):
            draft, _ = json.JSONDecoder().raw_decode(prompt.split('\n本条草稿及登记引用\n', 1)[1])
            self.assertEqual(draft['supporting_evidence'], ['P_79'])
            self.assertEqual(draft['limiting_evidence'][0]['evidence_id'], 'P_9')
            reply = json.loads(field_review_response(prompt))
            if request.call_count == 1:
                reply['field_checks'][0].update(content_supported=False, reason='需明确本次。')
            return json.dumps(reply)
        result = generate_claims(prepared, self.data, 'persona', request, attempt_dir=self.folder,
                                 review_request=review, field_review=True)
        self.assertEqual(result['claims'][0]['text'], '本次表示愿意了解情况。')
        self.assertEqual(request.call_count, 2)

    def test_standalone_compiler_remains_strict(self):
        with self.assertRaisesRegex(ValueError, '重复或重叠'):
            compile_claims(claim_response(**self.options), self.data, self.prepared, 'analysis')
