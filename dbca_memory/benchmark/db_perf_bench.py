"""Offline relational database performance, storage, and consistency benchmark.

Runs with ZERO LLM calls on PC using an existing shared_mem0 index.
Measures:
  1. Storage footprint breakdown (SQLite relations vs Qdrant vectors vs Mem0 history.db)
  2. Query & context assembly latency (mean / p50 / p95 in ms) across L1/L2/L3 operations
  3. Relational integrity & temporal consistency checks (FK, partial unique index, triggers, rollback)
"""
import argparse
import json
from pathlib import Path
import sqlite3
from statistics import mean
import time
from unittest.mock import Mock

from dbca_memory.benchmark.alignment import source
from dbca_memory.core.facts import record
from dbca_memory.core.mem0_layers import ablation_contexts, connect, edit, link, query_current_facts, save_session
from dbca_memory.paths import DEST, ROOT


def _percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((len(ordered) - 1) * p)))
    return ordered[idx]


def _dir_bytes(path):
    path = Path(path)
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob('*') if f.is_file())


def run_consistency_suite():
    """Verify SQLite relational constraints that flat vector stores do not enforce."""
    checks = []
    db = connect()
    store = Mock()

    # 1. Single-value temporal overwrite & partial unique index
    with db:
        save_session(db, 'u', 1, '2026-01-01', [{'role': 'user', 'content': '我住在北京。'}])
        link(db, 'u', 'm1', '用户', '居住地', [(1, 0)], [('居住地', '北京', True)])
        save_session(db, 'u', 2, '2026-01-02', [{'role': 'user', 'content': '我也经常说自己住北京。'}])
        link(db, 'u', 'm2', '用户', '居住地', [(2, 0)], [('居住地', '北京', True)])
        save_session(db, 'u', 3, '2026-02-01', [{'role': 'user', 'content': '我搬到了上海。'}])
        link(db, 'u', 'm3', '用户', '居住地', [(3, 0)], [('居住地', '上海', True)])

    cur = db.execute("SELECT value FROM current_facts WHERE user_id='u' AND predicate='居住地'").fetchall()
    closed = db.execute("SELECT value, valid_to FROM facts WHERE user_id='u' AND valid_to IS NOT NULL").fetchall()
    ev_beijing = db.execute(
        "SELECT count(*) FROM fact_evidence fe JOIN facts f ON f.id=fe.fact_id WHERE f.value='北京'"
    ).fetchone()[0]
    checks.append({
        'name': 'temporal_single_value_overwrite',
        'passed': cur == [('上海',)] and len(closed) == 1 and closed[0][0] == '北京',
        'detail': f'current={cur}, closed={closed}',
    })
    checks.append({
        'name': 'multi_evidence_deduplication',
        'passed': ev_beijing == 2,
        'detail': f'beijing_evidence_count={ev_beijing}',
    })

    # 2. Partial unique index prevents two concurrent active single-valued facts even on raw SQL INSERT
    dup_blocked = False
    try:
        with db:
            db.execute(
                "INSERT INTO facts(user_id,subject,predicate,value,content,valid_from,is_single) "
                "VALUES('u','用户','居住地','深圳','用户的居住地：深圳','2026-03-01',1)"
            )
    except sqlite3.IntegrityError:
        dup_blocked = True
    checks.append({
        'name': 'unique_index_one_current_enforced',
        'passed': dup_blocked,
        'detail': 'SQLite partial unique index rejected conflicting active single-valued fact',
    })

    # 3. Cardinality consistency guard
    card_blocked = False
    try:
        with db:
            record(db, 'u', '用户', '居住地', '杭州', '2026-03-01', 'm3', single=False)
    except ValueError:
        card_blocked = True
    checks.append({
        'name': 'cardinality_conflict_rejected',
        'passed': card_blocked,
        'detail': 'Mixed single=True/False for same (subject, predicate) blocked',
    })

    # 4. Partial deletion keeps multi-evidence fact alive; deleting last evidence triggers prune
    edit(store, db, 'u', 'm1')
    still_there = db.execute("SELECT count(*) FROM facts WHERE value='北京'").fetchone()[0]
    edit(store, db, 'u', 'm2')
    pruned = db.execute("SELECT count(*) FROM facts WHERE value='北京'").fetchone()[0]
    l1_preserved = db.execute("SELECT count(*) FROM messages WHERE user_id='u'").fetchone()[0]
    checks.append({
        'name': 'trigger_prune_on_last_evidence_only',
        'passed': still_there == 1 and pruned == 0 and l1_preserved == 3,
        'detail': f'after_1st_del={still_there}, after_2nd_del={pruned}, l1_messages={l1_preserved}',
    })

    # 5. Atomic rollback on invalid edit (bad foreign key)
    rollback_ok = False
    try:
        edit(store, db, 'u', 'm3', ('错误更新', '用户', '居住地', [(999, 0)], []))
    except sqlite3.IntegrityError:
        rollback_ok = (
            db.execute("SELECT value FROM current_facts WHERE user_id='u'").fetchall() == [('上海',)]
            and not store.update.called
        )
    checks.append({
        'name': 'invalid_edit_atomic_rollback',
        'passed': rollback_ok,
        'detail': 'Foreign key violation rolled back SQLite and skipped Qdrant update',
    })

    fk_errors = db.execute('PRAGMA foreign_key_check').fetchall()
    checks.append({
        'name': 'foreign_key_integrity',
        'passed': len(fk_errors) == 0,
        'detail': f'fk_violations={len(fk_errors)}',
    })
    db.close()
    return checks


def benchmark(index_name=None, repeats=5):
    idx_name = index_name or (DEST / 'latest_ablation.txt').read_text(encoding='utf8').strip()
    idx_dir = DEST / idx_name
    rel_path = idx_dir / 'relations.sqlite3'
    ret_path = idx_dir / 'retrieval.json'
    if not rel_path.exists() or not ret_path.exists():
        raise FileNotFoundError(f'Expected relations.sqlite3 and retrieval.json in {idx_dir}')

    db = source(rel_path)
    gold = source(ROOT / 'evaluation.sqlite3')
    retrieval = json.loads(ret_path.read_text(encoding='utf8'))

    row_counts = {
        t: db.execute(f'SELECT count(*) FROM {t}').fetchone()[0]
        for t in ('sessions', 'messages', 'episodes', 'sources', 'facts', 'fact_evidence', 'current_facts')
    }
    store_name, = {data['vecstore'] for data in retrieval.values()}
    store = DEST / store_name
    if not (store / 'vectors').is_dir():
        raise FileNotFoundError(store / 'vectors')
    storage_bytes = {
        'relations_sqlite': rel_path.stat().st_size,
        'qdrant_vectors': _dir_bytes(store / 'vectors'),
        'mem0_history_db': (store / 'history.db').stat().st_size if (store / 'history.db').exists() else 0,
    }

    # Measure SQLite query latencies over real questions
    l1_ms, l3_join_ms, l3_direct_ms, full_ctx_ms = [], [], [], []
    for _ in range(repeats):
        for qid, data in retrieval.items():
            hits = data['hits']
            q = gold.execute('SELECT question FROM cases WHERE qid=?', (qid,)).fetchone()[0]

            t0 = time.perf_counter()
            for h in hits:
                db.execute("""SELECT ordinal,turn,observed_at,role,content
                    FROM sources JOIN messages USING(user_id,ordinal,turn)
                    JOIN sessions USING(user_id,ordinal) WHERE user_id=? AND memory_id=?
                    ORDER BY ordinal,turn""", (qid, h['id'])).fetchall()
            l1_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            for h in hits:
                db.execute("""SELECT now.id, now.content, now.valid_from, old.value, old.valid_to
                    FROM fact_evidence fe JOIN facts old ON old.id=fe.fact_id
                    JOIN current_facts now USING(user_id, subject, predicate)
                    WHERE fe.user_id=? AND fe.memory_id=?""", (qid, h['id'])).fetchall()
            l3_join_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            query_current_facts(db, qid, q, limit=4)
            l3_direct_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            ablation_contexts(db, qid, hits, question=q, top_k=data['search_config']['top_k'], extra_hits=data['hits_pool'])
            full_ctx_ms.append((time.perf_counter() - t0) * 1000.0)

    def _agg(arr):
        return {
            'mean_ms': round(mean(arr), 3),
            'p50_ms': round(_percentile(arr, 0.50), 3),
            'p95_ms': round(_percentile(arr, 0.95), 3),
        }

    latencies = {
        'l1_provenance_join': _agg(l1_ms),
        'l3_evidence_join': _agg(l3_join_ms),
        'l3_direct_query': _agg(l3_direct_ms),
        'ablation_contexts_all5': _agg(full_ctx_ms),
    }
    consistency = run_consistency_suite()
    fk_live = db.execute('PRAGMA foreign_key_check').fetchall()

    db.close()
    gold.close()

    report = {
        'index': idx_name,
        'questions': len(retrieval),
        'repeats': repeats,
        'row_counts': row_counts,
        'storage_bytes': storage_bytes,
        'live_fk_violations': len(fk_live),
        'latencies': latencies,
        'consistency_checks': consistency,
    }
    out_path = idx_dir / 'db_perf_report.json'
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')

    print(f'=== DB Performance & Consistency Benchmark ({idx_name}) ===')
    print('Row counts:', row_counts)
    print(
        f"Storage: SQLite relations={storage_bytes['relations_sqlite']/1024:.1f} KB | "
        f"Qdrant vectors={storage_bytes['qdrant_vectors']/1024:.1f} KB | "
        f"Mem0 history.db={storage_bytes['mem0_history_db']/1024:.1f} KB"
    )
    print('\nQuery latency (ms per question):')
    for k, v in latencies.items():
        print(f"  {k:24s}: mean={v['mean_ms']:6.3f} ms | p50={v['p50_ms']:6.3f} ms | p95={v['p95_ms']:6.3f} ms")
    print(f'\nConsistency checks ({sum(c["passed"] for c in consistency)}/{len(consistency)} passed, live FK violations={len(fk_live)}):')
    for c in consistency:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}: {c['detail']}")
    print(f'\nSaved -> {out_path}')
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', nargs='?', default=None)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    benchmark(args.index, repeats=args.repeats)


if __name__ == '__main__':
    main()
