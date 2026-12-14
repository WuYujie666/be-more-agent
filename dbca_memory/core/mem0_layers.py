"""SQLite relationships keyed by user and L2 memory ID."""
import re
import sqlite3
from dbca_memory.paths import DATABASE
from dbca_memory.core.facts import record

SCHEMA = DATABASE / 'mem0_layers.sql'
ABLATION_MODES = ('l2_only', 'l2_budget', 'l2_l3', 'l2_l1', 'l2_l3_l1')


def _tokens(text):
    parts = re.findall(r'[a-z0-9]+|[\u3400-\u9fff]+', (text or '').lower())
    return {
        word for p in parts for word in (
            [p] if p.isascii() or len(p) == 1 else [p[i:i + 2] for i in range(len(p) - 1)]
        )
    }


def connect(path=':memory:'):
    db = sqlite3.connect(path)
    db.execute('PRAGMA foreign_keys=ON')
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='episodes'").fetchone():
        db.executescript(SCHEMA.read_text(encoding='utf8'))
    return db


def save_session(db,user,ordinal,when,messages):
    db.execute('INSERT INTO sessions VALUES(?,?,?)',(user,ordinal,when))
    db.executemany('INSERT INTO messages VALUES(?,?,?,?,?)',
                   [(user,ordinal,i,t['role'],t['content']) for i,t in enumerate(messages)])


def link(db,user,mid,subject,attr,refs,claims):
    """Attach an L2 memory to one or more source turns. Claims are (predicate,value,single)."""
    if not refs:
        raise ValueError('Source required')
    db.execute('INSERT INTO episodes VALUES(?,?,?,?)',(user,mid,subject,attr))
    db.executemany('INSERT INTO sources VALUES(?,?,?,?)',
                   [(user,mid,i,j) for i,j in refs])
    when = db.execute("""SELECT max(observed_at) FROM sources JOIN sessions USING(user_id,ordinal)
                         WHERE user_id=? AND memory_id=?""",(user,mid)).fetchone()[0]
    for predicate,value,single in claims:
        record(db,user,subject,predicate,value,when,mid,single=single)


def attach_session(store,db,user,ordinal,when,messages,resolve):
    """Live mode: extract once with native Mem0. resolve supplies verified turn IDs and claims."""
    with db:
        save_session(db,user,ordinal,when,messages)
        results = store.add(messages,user_id=user,metadata={'session':ordinal,'observed_at':when})['results']
        try:
            for row in results:
                subject,attr,turns,claims = resolve(row,messages)
                link(db,user,row['id'],subject,attr,[(ordinal,j) for j in turns],claims)
        except Exception:
            # Qdrant cannot participate in SQLite rollback. Remove newly created points.
            for row in results:
                if row['event']=='ADD':
                    store.delete(row['id'])
            raise
    return results


def edit(store,db,user,mid,replacement=None):
    """Replace text and its lineage or remove the L2 entry. L1 is an independent archive."""
    with db:
        removed = db.execute('DELETE FROM episodes WHERE user_id=? AND memory_id=?',(user,mid))
        if not removed.rowcount:
            raise KeyError(mid)
        if replacement is None:
            store.delete(mid)
        else:
            text,subject,attr,refs,claims = replacement
            link(db,user,mid,subject,attr,refs,claims)
            store.update(mid,text=text)


def _format_hit_sources(db, user, hit):
    mid = hit['id']
    sources = db.execute("""SELECT ordinal,turn,observed_at,role,content
        FROM sources JOIN messages USING(user_id,ordinal,turn)
        JOIN sessions USING(user_id,ordinal) WHERE user_id=? AND memory_id=?
        ORDER BY ordinal,turn""", (user, mid)).fetchall()
    if not sources:
        raise ValueError(f'Unknown or stale L2 hit: {mid}')
    i, _, date, role, _ = sources[0]
    line = f'S{i} {date} {role} {hit["memory"]}'
    return line, sources


def _evidence_count(db, user, fact_id):
    return db.execute(
        'SELECT count(*) FROM fact_evidence WHERE user_id=? AND fact_id=?',
        (user, fact_id),
    ).fetchone()[0]


_STOP_TOKENS = {
    '用户', '助手', '什么', '哪里', '多少', '多久', '什么时候', '现在', '之前',
    '我们', '关于', '一下', '一个', '这个', '那个', '已经', '目前', '还是',
    '不是', '可以', '时候', '对话', '提到', '提醒', '请问', '你能', '知道',
    '如何', '怎么', '自己', '我的', '你的', '他的', '她的', '进行', '使用',
}


def query_current_facts(db, user, question, limit=4):
    """Direct SQLite lookup over current_facts using lexical token overlap."""
    q_tokens = _tokens(question) - _STOP_TOKENS
    if not q_tokens or limit <= 0:
        return []
    rows = db.execute("""SELECT cf.id, cf.subject, cf.predicate, cf.value, cf.content, cf.valid_from,
            (SELECT count(*) FROM fact_evidence fe WHERE fe.user_id=cf.user_id AND fe.fact_id=cf.id) AS ev_cnt
        FROM current_facts cf WHERE cf.user_id=? ORDER BY cf.valid_from DESC, cf.id DESC""", (user,)).fetchall()
    scored = []
    for row in rows:
        fid, subject, pred, val, content, valid_from, ev_cnt = row
        # Score predicate + subject higher than value so attribute queries match cleanly.
        pred_tokens = _tokens(f'{subject} {pred}') - _STOP_TOKENS
        all_tokens = _tokens(content) - _STOP_TOKENS
        overlap_pred = len(q_tokens & pred_tokens)
        overlap_all = len(q_tokens & all_tokens)
        score = overlap_pred * 2.0 + overlap_all
        if score >= 2.0:
            scored.append((score, ev_cnt, fid, content, valid_from))
    # Stable sort preserves SQL's newest-first order for equal scores and evidence counts.
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [(fid, content, vf, cnt) for _, cnt, fid, content, vf in scored[:limit]]


def ablation_contexts(
    db,
    user,
    hits,
    *,
    question=None,
    top_k=10,
    limit=4600,
    extra_hits=None,
    raw_char_limit=750,
    direct_l3_limit=4,
):
    """Build isolated ablation contexts for a single question.

    Modes:
      - l2_only:   top_k flat L2 summaries only.
      - l2_budget: flat L2 summaries expanded from extra_hits to match l2_l3_l1 char length.
      - l2_l3:     top_k L2 + SQLite L3 current facts (evidence-linked + direct query). No L1.
      - l2_l1:     top_k L2 + SQLite L1 raw turn provenance. No L3.
      - l2_l3_l1:  top_k L2 + L3 + L1 (full 3-layer).
    """
    primary_hits = list(hits[:top_k])
    pool_hits = list(extra_hits) if extra_hits is not None else list(hits)

    base = []
    linked_facts = {}
    superseded_ids = set()
    raw = {}

    for h in primary_hits:
        mid = h['id']
        line, sources = _format_hit_sources(db, user, h)
        base.append(line)
        for (fid,) in db.execute(
            'SELECT fact_id FROM fact_evidence WHERE user_id=? AND memory_id=?', (user, mid)
        ):
            for now_id, now_content, now_from, old_id, old_val, old_to in db.execute("""
                SELECT now.id, now.content, now.valid_from, old.id, old.value, old.valid_to
                FROM facts old
                JOIN current_facts now USING(user_id, subject, predicate)
                WHERE old.id=? AND (old.id=now.id OR old.valid_to IS NOT NULL)
            """, (fid,)):
                ev_cnt = _evidence_count(db, user, now_id)
                if old_to is not None and old_id != now_id:
                    superseded_ids.add(now_id)
                    linked_facts[now_id] = (
                        f'当前事实(已更新) {now_content} '
                        f'[生效于{now_from}，取代旧值：{old_val}，{ev_cnt}条证据]'
                    )
                elif now_id not in linked_facts:
                    linked_facts[now_id] = f'当前事实 {now_content} [记录于{now_from}，{ev_cnt}条证据]'
        for i, j, _date, role, body in sources:
            raw[(i, j)] = f'S{i} T{j} {role}原文 {body[:raw_char_limit]}'

    direct_facts = {}
    if question:
        for fid, content, vf, ev_cnt in query_current_facts(db, user, question, limit=direct_l3_limit):
            if fid not in linked_facts:
                direct_facts[fid] = f'当前事实(直接检索) {content} [记录于{vf}，{ev_cnt}条证据]'

    all_fact_lines = [*linked_facts.values(), *direct_facts.values()]
    raw_lines = list(raw.values())

    def join(lines):
        return '\n'.join(lines)[:limit]

    ctx_l2_only = join(base)
    ctx_l2_l3 = join([*base, *all_fact_lines])
    ctx_l2_l1 = join([*base, *raw_lines])
    ctx_l2_l3_l1 = join([*base, *all_fact_lines, *raw_lines])

    # Length-matched flat L2 baseline: expand with additional L2 hits up to len(l2_l3_l1).
    target_chars = min(limit, max(len(ctx_l2_l3_l1), len(ctx_l2_only)))
    seen_ids = {h['id'] for h in primary_hits}
    budget_lines = list(base)
    current_len = len(ctx_l2_only)
    for h in pool_hits:
        if current_len >= target_chars:
            break
        if h['id'] in seen_ids:
            continue
        seen_ids.add(h['id'])
        line, _ = _format_hit_sources(db, user, h)
        budget_lines.append(line)
        current_len += 1 + len(line)
    ctx_l2_budget = '\n'.join(budget_lines)[:target_chars]

    ctxs = {
        'l2_only': ctx_l2_only,
        'l2_budget': ctx_l2_budget,
        'l2_l3': ctx_l2_l3,
        'l2_l1': ctx_l2_l1,
        'l2_l3_l1': ctx_l2_l3_l1,
    }
    stats = {
        'chars': {m: len(t) for m, t in ctxs.items()},
        'l2_count': len(base),
        'l2_budget_count': len(budget_lines),
        'l3_linked_count': len(linked_facts),
        'l3_direct_count': len(direct_facts),
        'l3_superseded_count': len(superseded_ids),
        'l1_count': len(raw_lines),
    }
    return ctxs, stats
