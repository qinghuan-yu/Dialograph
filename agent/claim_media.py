"""只登记入选原文中可核对的媒体消息类型和发送方，不把占位文字作为原话。"""
from __future__ import annotations

MEDIA_MARKER = '## 媒体记录（v1）'
MEDIA_TYPES = {'文件消息', '动画表情', '图片消息', '语音消息', '视频消息', '通话消息', '音视频通话'}
MEDIA_RULE = f'''{MEDIA_MARKER}
若陈述谁发了文件、图片或动画表情等，按媒体行左侧序号在本条单列media_evidence=["P_序号"]，多次出现须逐条列出。无须提及时省略该字段和相关断言。
媒体只登记消息类型与发送方，不放进支持、反证、限制、actions或time_links，不证明附件内容、表情含义、回传的是同一文件或任务已完成。对话中的其他动作仍需各自的文本依据。'''


def media_catalog(prepared, messages):
    """使用检索快照的位置核对可见范围，复核器额外看到的邻文不能在此登记。"""
    if prepared.retrieval is None or MEDIA_MARKER not in prepared.prompt:
        return {}
    positions = set(prepared.retrieval.get('source_positions', []))
    return {f'P_{m["position"]}': mid for mid, m in messages.items()
            if m['position'] in positions and m['type'] in MEDIA_TYPES}


def normalize_media(claim, catalog, messages, prompt, *, draft):
    """草稿误填到支持的媒体只转为类型记录。独立编译及审计拒绝误填。"""
    support = claim.get('supporting_evidence')
    media = claim.get('media_evidence', [])
    if not isinstance(media, list) or not all(isinstance(eid, str) for eid in media):
        raise ValueError('media_evidence须为媒体消息编号数组。')
    if draft and catalog and isinstance(support, list) and all(isinstance(eid, str) for eid in support):
        misplaced = [eid for eid in support if eid in catalog]
        if misplaced:
            claim['supporting_evidence'] = [eid for eid in support if eid not in catalog]
            media = media + misplaced
            claim['media_evidence'] = media
    if not media:
        return []
    selected = set(catalog.values())
    context = prompt.partition('## 入选证据的连续原文')[2].partition('\n## 本轮命题检索覆盖')[0]
    ids = []
    for eid in media:
        mid = catalog.get(eid, eid)
        if mid not in selected:
            raise ValueError(f'media_evidence编号{eid}不属于本轮可见媒体。核对消息类型与位置，或删去依赖它的描述。')
        m = messages[mid]
        speaker = '我' if m['sender'] == 'me' else '对方'
        line = f'{m["position"]} {m["time_str"]}【{speaker}】（{m["type"]}）\n{m["content"]}'
        if '\n' + line + '\n' not in context:
            raise ValueError('媒体记录未在本轮输入中完整展示。')
        if mid in ids:
            raise ValueError(f'media_evidence编号{eid}重复。')
        ids.append(mid)
    return ids


def media_records(claim, messages, *, aliases=False):
    """生成复核用的短编号或审计用的稳定编号。只暴露消息元数据。"""
    rows = []
    for mid in claim.get('media_evidence', []):
        m = messages[mid]
        rows.append({'id': f'P_{m["position"]}' if aliases else mid,
                     'position': m['position'], 'sender': m['sender'], 'type': m['type']})
    return rows
