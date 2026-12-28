"""结论生成、有限重试、报告渲染与审计；兼容原有导入入口。"""
from __future__ import annotations

import hashlib
import html
import json
import re

from privacy_redaction import current_redactor
from claim_semantic_review import REVIEW_MARKER, review_claims, audit_semantic_review, SemanticReviewError
from claim_facts import FACTS_MARKER, ACTION_STATES
from claim_compiler import (VERSION, LEGACY_VERSION, SECTIONS, MARKERS, KINDS, SCOPES, CONFIDENCES, ClaimValidationError,
    ReportInput, claim_contract, context_catalog, compile_claims, _evidence_index, _coverage,
    _reference_map, _parse_response, _compile_payload, _check_claim_text, _reviewed_references, _validate_claim)
from claim_repair import apply_claim_revisions, build_repair_prompt
from claim_human_review import HUMAN_REVIEW_MARKER, HUMAN_REVIEW_NOTICE, human_review_record


def _retain_checked_subset(payload, error, stage, omitted, attempt_dir, attempt):
    """按本轮草稿序号剔除失败项，后续修订用紧凑序号，披露保留原序号。"""
    claims = payload['claims']
    failed = error.claim_numbers
    if not failed or not (failed < set(range(1, len(claims) + 1))):
        raise error
    original = [i for i in range(1, len(claims) + len(omitted) + 1) if i not in omitted]
    for number in failed:
        omitted[original[number - 1]] = stage
    (attempt_dir / f'attempt_{attempt:02d}_{stage}_omitted.txt').write_text(str(error), encoding='utf-8')
    return {'claims': [row for n, row in enumerate(claims, 1) if n not in failed]}


def _omission_notice(ledger):
    if 'omitted_claims' not in ledger:
        return ''
    rows = ledger['omitted_claims']
    stages = {'structure': '出处或结构', 'revision_structure': '修订后出处或结构',
              'semantics': '逐字段复核', 'protocol': '复核响应格式'}
    count = len(ledger['claims'])
    if (not isinstance(rows, list) or not rows
            or any(not isinstance(row, dict) or set(row) != {'number', 'stage'}
                   or type(row['number']) is not int or not 1 <= row['number'] <= count + len(rows)
                   or not isinstance(row['stage'], str) or row['stage'] not in stages for row in rows)
            or [row['number'] for row in rows] != sorted({row['number'] for row in rows})):
        raise ValueError('结论省略记录无效。')
    details = '、'.join(f'第 {row["number"]} 条（{stages[row["stage"]]}）' for row in rows)
    title = '关系分析' if ledger['report_kind'] == 'analysis' else '人物侧写'
    return f'{title}部分结论未收录。草稿中的{details}在纠正后仍未通过检查。本报告保留 {count} 条。'


def generate_claims(prepared, ledger, report_kind, request, *, attempt_dir, allow_repair=True, review_request=None,
                    source_request=None, action_review_request=None, field_review=False, review_mode='model'):
    """用完纠正机会后仅保留逐条通过检查的结论，不发布空报告。"""
    attempt_dir.mkdir(parents=True, exist_ok=True)
    if review_mode not in ('model', 'human'):
        raise ValueError('报告确认方式必须为human或model。')
    if review_mode == 'human':
        if source_request is not None:
            raise ValueError('人工确认模式不能与来源归属实验混用。')
        prepared.prompt += '\n' + HUMAN_REVIEW_MARKER + '\n报告交由用户核对，仍须满足全部出处与结构约束。\n'
        review_request, action_review_request, field_review = None, None, False
    if review_request is None and action_review_request is not None and FACTS_MARKER in prepared.prompt:
        review_request = action_review_request
    if review_request is not None:
        prepared.prompt += '\n' + REVIEW_MARKER + '\n每条结论将独立核查证据角色、主体与适用范围。请一次只表达一个可核验判断。\n'
    if field_review:
        from claim_field_review import FIELD_REVIEW_MARKER, FieldReviewProtocolError, review_claim_fields
        if review_request is None or source_request is not None:
            raise ValueError('逐字段复核需要专用复核请求，来源提取实验须单独运行。')
        prepared.prompt += '\n' + FIELD_REVIEW_MARKER + '\n逐项检查叙述依据、自己的引用、动作与反证。\n'
    if source_request is not None:
        from claim_source_review import SOURCE_MARKER
        if review_request is None or prepared.retrieval is None:
            raise ValueError('来源独立核查须与完整会话检索及语义复核一起使用。')
        prepared.prompt += '\n' + SOURCE_MARKER + '\n人物归属不明的引用只用于明确存疑条目。\n'
    original_prompt = prepared.prompt
    semantic_repair = int(allow_repair and (review_request is not None or action_review_request is not None))
    repairs = {'structure': int(allow_repair), 'semantics': semantic_repair,
               'revision_structure': semantic_repair}
    max_attempts = 1 + sum(repairs.values())
    revision_base, revision_targets = None, None
    source_cache = {}
    field_cache = {}
    omitted = {}
    allow_subset = allow_repair and (review_mode == 'human' or field_review)
    for attempt in range(1, max_attempts + 1):
        (attempt_dir / f'attempt_{attempt:02d}_input.md').write_text(prepared.prompt, encoding='utf-8')
        response = request(prepared.prompt)
        (attempt_dir / f'attempt_{attempt:02d}_response.txt').write_text(
            current_redactor().response(response), encoding='utf-8')
        payload = None
        merged_revision = False
        stage = 'structure' if revision_targets is None else 'revision_structure'
        try:
            # 先解析并再次脱敏，避免把含转义私人值的原始字符串直接保存。
            payload = _parse_response(response, report_kind)
            (attempt_dir / f'attempt_{attempt:02d}_response.json').write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            if revision_targets is not None:
                payload = apply_claim_revisions(payload, revision_base, revision_targets)
                merged_revision = True
                (attempt_dir / f'attempt_{attempt:02d}_merged.json').write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
            try:
                compiled = _compile_payload(payload, ledger, prepared, report_kind, draft=True)
            except ClaimValidationError as exc:
                if repairs[stage] or not allow_subset:
                    raise
                payload = _retain_checked_subset(payload, exc, stage, omitted, attempt_dir, attempt)
                compiled = _compile_payload(payload, ledger, prepared, report_kind, draft=True)
            if review_mode == 'human':
                compiled['human_review'] = human_review_record(compiled)
            elif REVIEW_MARKER in prepared.prompt or any(claim.get('actions') for claim in compiled['claims']):
                reviewer = review_request or action_review_request
                if reviewer is None:
                    raise RuntimeError('动作判读须完成逐项语义复核后才能发布。')
                stage = 'semantics'
                if field_review:
                    review_dir = attempt_dir / f'review_{attempt:02d}'
                    while True:
                        try:
                            compiled['semantic_review'] = review_claim_fields(compiled, prepared, ledger, reviewer,
                                review_dir, cache=field_cache, collect_protocol_errors=allow_subset)
                            break
                        except (FieldReviewProtocolError, SemanticReviewError) as exc:
                            protocol = isinstance(exc, FieldReviewProtocolError)
                            if not allow_subset or (not protocol and repairs[stage]):
                                raise
                            reason = 'protocol' if protocol else stage
                            payload = _retain_checked_subset(payload, exc, reason, omitted, attempt_dir, attempt)
                        # 只能缩小集合。重算事实并按材料指纹复验剩余记录，不重新发起请求。
                        compiled = _compile_payload(payload, ledger, prepared, report_kind, draft=True)
                        reviewer = None
                        review_dir = attempt_dir / f'review_{attempt:02d}_after_{reason}'
                else:
                    compiled['semantic_review'] = review_claims(compiled, prepared, _evidence_index(ledger),
                        reviewer, attempt_dir / f'review_{attempt:02d}', source_request=source_request,
                        source_cache=source_cache)
            if omitted:
                compiled['omitted_claims'] = [{'number': n, 'stage': omitted[n]} for n in sorted(omitted)]
            return compiled
        except ValueError as exc:
            (attempt_dir / f'attempt_{attempt:02d}_errors.txt').write_text(str(exc), encoding='utf-8')
            if not repairs[stage]:
                raise
            repairs[stage] -= 1
            if stage == 'semantics' and REVIEW_MARKER not in original_prompt:
                original_prompt += '\n' + REVIEW_MARKER + '\n修订后的全部结论仍须完成语义复核。\n'
            if isinstance(exc, SemanticReviewError):
                revision_base, revision_targets = payload, exc.claim_numbers
            elif stage == 'revision_structure' and merged_revision:
                revision_base = payload
            if revision_base is not None:
                payload = revision_base
            label = '语义' if stage == 'semantics' else '结构'
            print(f'- 结论未通过{label}校验，使用本份报告的一次{label}纠正机会。', flush=True)
            prepared.prompt = build_repair_prompt(original_prompt, payload, exc,
                prepared=prepared, ledger=ledger, revision_targets=revision_targets)


def _plain(text):
    return re.sub(r'([\\`*_[\]{}|])', r'\\\1', text)


def _source_text(text):
    return _plain(html.escape(text, quote=False)).replace('\r\n', '\n').replace('\r', '\n').replace('\n', ' ⏎ ')


def render_claim_report(ledger, name):
    kind = ledger['report_kind']
    title = f'{name} 聊天关系分析报告' if kind == 'analysis' else f'人物侧写：{name}'
    lines = ['# ' + title]
    if 'human_review' in ledger:
        lines.append('\n' + HUMAN_REVIEW_NOTICE)
    notice = _omission_notice(ledger)
    if notice:
        lines.append('\n> ' + notice)
    facts_enabled = ledger['schema_version'] == VERSION
    if facts_enabled:
        if ledger['source_facts']:
            lines.append('\n## 原文事实')
        for fact in ledger['source_facts']:
            speaker = '我' if fact['sender'] == 'me' else '对方'
            quote = _source_text(fact['quote'][:160])
            suffix = '…（节选）' if len(fact['quote']) > 160 else ''
            lines.append(f'\n- {_source_text(fact["time"])} · {speaker} · {fact["evidence_id"]}\n  > {quote}{suffix}')
        lines.append('\n## 模型解释')
    for section, title in enumerate(SECTIONS[kind], 1):
        claims = [claim for claim in ledger['claims'] if claim['section'] == section]
        if not claims:
            continue
        heading = '###' if facts_enabled else '##'
        lines.append(f'\n{heading} {section}、{title}')
        for claim in claims:
            refs = ' '.join(claim['supporting_evidence']) or '暂无'
            counter = '；'.join(f'{entry["evidence_id"]}（削弱“{_plain(entry["target"])}”：{_plain(entry["reason"])}）'
                               for entry in claim['counter_evidence']) or ('待判断' if claim['counter_review'] == 'not_assessed' else '本次入选材料未找到相关反证')
            label = '原话概括' if facts_enabled and claim['kind'] == 'fact' else KINDS[claim['kind']]
            lines.extend((f'\n- 【{label}】{_plain(claim["text"])}',
                          f'  - 支持：{refs}；反证：{counter}'))
            if claim.get('media_evidence'):
                lines.append('  - 媒体记录（仅发送方和消息类型）：' + ' '.join(claim['media_evidence']))
            if facts_enabled:
                for interval in claim['time_intervals']:
                    elapsed = ('时间信息不足' if interval['calendar_days'] is None else
                               f'相隔{interval["calendar_days"]}个日历日，实际间隔{interval["elapsed_seconds"]}秒')
                    lines.append(f'  - 消息时间核算 {interval["from_id"]} → {interval["to_id"]}，{elapsed}')
                for action in claim['actions']:
                    actor = '主体待确认' if action['actor'] is None else '主体原文“' + _source_text(action['actor']) + '”'
                    target = '对象待确认' if action['target'] is None else '对象原文“' + _source_text(action['target']) + '”'
                    lines.append(f'  - 动作判读（模型）{ACTION_STATES[action["state"]]}，{actor}，{target} · {action["evidence_id"]}')
                    if action['confirmation']:
                        lines.append('  - 结果确认依据 ' + action['confirmation']['evidence_id'])
            if claim['limiting_evidence']:
                limits = '；'.join(f'{entry["evidence_id"]}（{_plain(entry["reason"])}）'
                                   for entry in claim['limiting_evidence'])
                lines.append(f'  - 情境限制：{limits}')
            lines.extend((
                          f'  - 范围：{SCOPES[claim["scope"]]}；可信度：{CONFIDENCES[claim["confidence"]]}',
                          f'  - 语境复核：{_plain(claim["context_review"])}',
                          f'  - 待确认：{_plain(claim["uncertainty"])}'))
    return '\n'.join(lines) + '\n\n' + MARKERS[kind] + '\n'


def audit_claim_report(claim_path, report_path, evidence_ledger, name, input_path, report_kind, *, on_warning=None):
    """重新校验账本，并核对报告完全来自该账本；不依赖模型给出的覆盖统计。"""
    stored = json.loads(claim_path.read_text(encoding='utf-8'))
    if stored['schema_version'] not in (VERSION, LEGACY_VERSION):
        raise ValueError('旧版或未知结论账本不能按当前反证/限制协议审计；旧文件保留，需新建运行。')
    if stored['source_id'] != evidence_ledger['source_id']:
        raise ValueError('结论账本版本或输入快照不一致。')
    kind = stored['report_kind']
    prompt = input_path.read_text(encoding='utf-8')
    if kind != report_kind or hashlib.sha256(prompt.encode('utf-8')).hexdigest() != stored['input_sha256']:
        raise ValueError('结论账本与保存的报告输入不一致。')
    prepared = ReportInput(prompt, set(stored['selected_evidence_ids']), set(stored['context_evidence_ids']),
                           retrieval=stored.get('retrieval'))
    context_lines = '\n'.join(re.findall(r'核验引文：([^\n]+)', prompt))
    visible_ids = set(re.findall(r'\b[EM]_[0-9a-f]{32}\b', context_lines))
    aliases = prepared.retrieval.get('source_aliases', {}) if prepared.retrieval is not None else {}
    messages = {message['message_id']: message for message in evidence_ledger['source_messages']}
    for alias, mid in aliases.items():
        message = messages.get(mid)
        if message is None:
            raise ValueError('原文短引用没有对应来源。')
        speaker = '我' if message['sender'] == 'me' else '对方'
        type_label = '' if message['type'] == '文本消息' else f'（{message["type"]}）'
        line = f'{message["position"]} {message["time_str"]}【{speaker}】{type_label} {alias}\n{message["content"]}'
        if line not in prompt:
            raise ValueError('原文短引用未在实际输入中完整展示。')
        visible_ids.add(mid)
    if (not prepared.context_ids <= prepared.evidence_ids
            or any(eid not in prompt and eid not in visible_ids for eid in prepared.evidence_ids)
            or not prepared.context_ids <= visible_ids):
        raise ValueError('结论输入的证据选择记录不一致。')
    raw = {'claims': [{key: value for key, value in claim.items() if key not in ('claim_id', 'coverage', 'time_intervals')}
                      for claim in stored['claims']]}
    rebuilt = compile_claims(json.dumps(raw, ensure_ascii=False) + MARKERS[kind], evidence_ledger, prepared, kind,
                             schema_version=stored['schema_version'])
    if rebuilt.get('source_facts') != stored.get('source_facts'):
        raise ValueError('原文事实与当前来源不一致。')
    if rebuilt['claims'] != stored['claims']:
        raise ValueError('结论编号或覆盖范围不一致。')
    audit_semantic_review(stored, prompt, prepared=prepared, evidence_index=_evidence_index(evidence_ledger),
                          source_messages=evidence_ledger['source_messages'])
    report = report_path.read_text(encoding='utf-8')
    # write_report 只在正文前加来源说明。
    body = report.split('\n\n', 1)[1] if report.startswith('> 来源说明：') else report
    if body.strip() != render_claim_report(stored, name).strip():
        raise ValueError('报告包含未登记或被改写的结论。')
    if on_warning and 'omitted_claims' in stored:
        on_warning(_omission_notice(stored))
    return len(stored['claims'])
