"""Build SQLite layered relations and per-question ablation inputs from a Mem0 index."""
import argparse
import json
import shutil
from pathlib import Path
import sqlite3
from statistics import mean

from dbca_memory.benchmark.consolidate import load_causal_claims
from dbca_memory.benchmark.layer_pilot import CASES, OUT, ROOT
from dbca_memory.benchmark.alignment import source
from dbca_memory.core.mem0_layers import ABLATION_MODES, ablation_contexts, connect, link
from dbca_memory.paths import DEST


def build_ablation(
    index_name=None,
    *,
    output_name=None,
    l3_policy='causal',
    relations_path=None,
    top_k=10,
    limit=4600,
    raw_char_limit=750,
    direct_l3_limit=4,
    cases=None,
):
    """Build or reuse SQLite layered DB and assemble per-question ablation contexts.

    Policies keep all supported facts, only single-valued facts, or no facts.
    """
    if l3_policy not in ('causal', 'single_only', 'none'):
        raise ValueError(f'Unknown L3 policy: {l3_policy}')
    original_name = index_name or (DEST / 'latest.txt').read_text(encoding='utf8').strip()
    original = DEST / original_name
    if not (original / 'retrieval.json').exists():
        raise FileNotFoundError(f'Missing retrieval.json in {original}')

    suffix = 'ablation' if l3_policy == 'causal' else f'ablation-{l3_policy}'
    path = DEST / (output_name or f'{original_name}-{suffix}')
    path.mkdir(exist_ok=True)
    shutil.copyfile(original / 'retrieval.json', path / 'retrieval.json')

    cache = json.loads((path / 'retrieval.json').read_text(encoding='utf8'))
    old = source(OUT / 'memory_v2.sqlite3')
    gold = source(ROOT / 'evaluation.sqlite3')
    selected = cases if cases else list(CASES)

    if relations_path:
        shutil.copyfile(Path(relations_path), path / 'relations.sqlite3')
        db = source(path / 'relations.sqlite3')
        claim_sources = {u: 'reused_relations' for u in selected}
    else:
        db = connect()
        claim_sources = {}
        with db:
            db.executemany(
                'INSERT INTO sessions VALUES(?,?,?)',
                old.execute('SELECT user_id,ordinal,observed_at FROM sessions'),
            )
            db.executemany(
                'INSERT INTO messages VALUES(?,?,?,?,?)',
                old.execute("""SELECT m.user_id,s.ordinal,m.turn_index,m.role,m.content
                    FROM messages m JOIN sessions s ON s.id=m.session_id"""),
            )
            for user in selected:
                data = cache[user]
                facts = {} if l3_policy == 'none' else load_causal_claims(old, user)
                claim_sources[user] = 'l3_disabled' if l3_policy == 'none' else 'causal_per_session_l3'
                if l3_policy == 'single_only':
                    facts = {
                        eid: [c for c in clist if c[2]]
                        for eid, clist in facts.items()
                    }
                for eid, i, j, _role, subject, attr, _body in old.execute("""
                    SELECT e.id,s.ordinal,m.turn_index,m.role,e.subject,e.attribute,e.body
                    FROM episodes e JOIN messages m ON m.id=e.message_id JOIN sessions s ON s.id=m.session_id
                    WHERE e.user_id=? ORDER BY s.ordinal,m.turn_index,e.id""", (user,)):
                    claims = facts.get(eid, [])
                    link(db, user, data['mapping'][str(eid)], subject, attr, [(i, j)], claims)
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
        target = sqlite3.connect(path / 'relations.sqlite3')
        db.backup(target)
        target.close()

    items = []
    for qid in selected:
        data = cache[qid]
        kind, asked, question = gold.execute(
            'SELECT kind, asked, question FROM cases WHERE qid=?', (qid,)
        ).fetchone()
        hits = data['hits']
        search_cfg = data['search_config']
        pool = data['hits_pool']
        budget_source = f"mem0_pool(thr={search_cfg['pool_threshold']},n={len(pool)})"

        ctxs, stats = ablation_contexts(
            db,
            qid,
            hits,
            question=question,
            top_k=top_k,
            limit=limit,
            extra_hits=pool,
            raw_char_limit=raw_char_limit,
            direct_l3_limit=direct_l3_limit,
        )
        items.append({
            'qid': qid,
            'kind': kind,
            'is_abstention': qid.endswith('_abs'),
            'asked': asked,
            'question': question,
            'claims_source': claim_sources[qid],
            'budget_source': budget_source,
            'search_config': search_cfg,
            'contexts': ctxs,
            'stats': stats,
        })

    # Database summary stats
    db_stats = {
        table: db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
        for table in ('sessions', 'messages', 'episodes', 'sources', 'facts', 'fact_evidence')
    }
    db_stats['multi_evidence_facts'] = db.execute(
        'SELECT count(*) FROM (SELECT fact_id FROM fact_evidence GROUP BY fact_id HAVING count(*)>1)'
    ).fetchone()[0]
    db_stats['superseded_facts'] = db.execute(
        'SELECT count(*) FROM facts WHERE valid_to IS NOT NULL'
    ).fetchone()[0]

    out_payload = {
        'index': path.name,
        'modes': list(ABLATION_MODES),
        'l3_policy': l3_policy,
        'top_k': top_k,
        'limit': limit,
        'raw_char_limit': raw_char_limit,
        'direct_l3_limit': direct_l3_limit,
        'db_stats': db_stats,
        'items': items,
    }
    out_file = path / 'ablation_inputs.json'
    out_file.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding='utf8')

    print(f'Saved per-question ablation inputs -> {out_file}')
    print('DB stats:', db_stats)
    print('\nMode summary (average chars across', len(items), 'questions):')
    for m in ABLATION_MODES:
        avg_c = mean(it['stats']['chars'][m] for it in items)
        print(f'  {m:10s}: avg {avg_c:7.1f} chars')
    print(
        f"L3 coverage: linked>0 in {sum(it['stats']['l3_linked_count'] > 0 for it in items)}/{len(items)}, "
        f"direct>0 in {sum(it['stats']['l3_direct_count'] > 0 for it in items)}/{len(items)}, "
        f"superseded>0 in {sum(it['stats']['l3_superseded_count'] > 0 for it in items)}/{len(items)}"
    )

    for conn in (old, gold, db):
        conn.close()
    return out_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', nargs='?', default=None, help='Source index name under shared_mem0/')
    parser.add_argument('--output', default=None, help='Output index folder name')
    parser.add_argument('--l3-policy', choices=('causal', 'single_only', 'none'), default='causal')
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--limit', type=int, default=4600)
    parser.add_argument('--raw-char-limit', type=int, default=750)
    parser.add_argument('--direct-l3-limit', type=int, default=4)
    parser.add_argument('--cases', nargs='*', default=None)
    args = parser.parse_args()
    build_ablation(
        args.index,
        output_name=args.output,
        l3_policy=args.l3_policy,
        top_k=args.top_k,
        limit=args.limit,
        raw_char_limit=args.raw_char_limit,
        direct_l3_limit=args.direct_l3_limit,
        cases=args.cases,
    )


if __name__ == '__main__':
    main()
