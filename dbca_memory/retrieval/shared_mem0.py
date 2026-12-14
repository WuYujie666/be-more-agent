"""Build and reuse isolated Mem0 vector stores from frozen L2 extractions.

Decouples:
  1. `ensure_vector_store`: embeds & indexes frozen L2 episodes into Qdrant ONCE per
     unique L2 dataset fingerprint (`DEST / vecstore-<fp>`).
  2. `search_vector_store`: reopens an existing `vecstore-<fp>` without re-embedding to
     execute fast hybrid retrieval for any `(top_k, pool_k, threshold, pool_threshold)`.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

from dbca_memory.benchmark.inputs import questions as question_digest
from dbca_memory.benchmark.layer_pilot import CASES, dump
from dbca_memory.benchmark.alignment import source
from dbca_memory.paths import DEST, OUT, ROOT


@contextmanager
def offline(directory):
    os.environ['MEM0_TELEMETRY'] = 'false'
    from dbca_memory.retrieval.store import create_store
    from dbca_memory.retrieval.zh_keywords import mem0_zh
    with patch.dict(os.environ, MEM0_DIR=str(Path(directory) / 'meta')), mem0_zh():
        store = create_store(directory)
        try:
            with patch.object(store.llm, 'generate_response', side_effect=RuntimeError('Offline replay')):
                yield store
        finally:
            store.vector_store.client.close()
            store.close()


def compute_l2_fingerprint(v2_db_path, selected_cases):
    """Compute SHA-256 over all frozen L2 episodes for the selected cases + embedder config."""
    src = source(Path(v2_db_path))
    rows_by_user = {}
    for user in sorted(selected_cases):
        rows = src.execute("""SELECT e.id, e.body, s.ordinal, m.turn_index, m.role
            FROM episodes e JOIN messages m ON m.id=e.message_id
            JOIN sessions s ON s.id=m.session_id WHERE e.user_id=? ORDER BY e.id""", (user,)).fetchall()
        rows_by_user[user] = rows
    src.close()
    payload = {
        'embedder': 'BAAI/bge-small-zh-v1.5',
        'sparse': 'Qdrant/bm25+jieba-0.42.1',
        'episodes': rows_by_user,
    }
    return hashlib.sha256(dump(payload).encode('utf8')).hexdigest()


def ensure_vector_store(cases=None, *, force=False):
    """Build or reuse persistent Qdrant vector index for the frozen L2 episodes."""
    selected = list(cases) if cases else list(CASES)
    v2_path = OUT / 'memory_v2.sqlite3'
    vec_fp = compute_l2_fingerprint(v2_path, selected)
    store_dir = DEST / f'vecstore-{vec_fp[:12]}'
    manifest_path = store_dir / 'store_manifest.json'
    mapping_path = store_dir / 'mapping.json'

    if not force and manifest_path.exists() and mapping_path.exists() and (store_dir / 'vectors').is_dir():
        mf = json.loads(manifest_path.read_text(encoding='utf8'))
        if mf.get('l2_fingerprint') == vec_fp:
            print(f'[shared_mem0] Reusing persistent vector store {store_dir.name} (0s rebuild)', flush=True)
            return store_dir, vec_fp, json.loads(mapping_path.read_text(encoding='utf8')), True

    import shutil
    if store_dir.exists():
        shutil.rmtree(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    src = source(v2_path)
    all_mappings = {}
    total_docs = 0
    with offline(store_dir) as store:
        for user in selected:
            mapping = {}
            docs = src.execute("""SELECT e.id,e.body,s.ordinal,m.turn_index,m.role
                FROM episodes e JOIN messages m ON m.id=e.message_id
                JOIN sessions s ON s.id=m.session_id WHERE e.user_id=? ORDER BY e.id""", (user,)).fetchall()
            for eid, body, session, turn, role in docs:
                row, = store.add(
                    [dict(role=role, content=body)],
                    user_id=user,
                    infer=False,
                    metadata=dict(session=session, turn=turn),
                )['results']
                mapping[str(eid)] = row['id']
            all_mappings[user] = mapping
            total_docs += len(docs)
            print(f'[vecstore] indexed {user}: {len(docs)} L2 episodes', flush=True)
    src.close()
    elapsed = round(time.perf_counter() - t0, 3)

    mapping_path.write_text(dump(all_mappings), encoding='utf8')
    manifest = {
        'l2_fingerprint': vec_fp,
        'cases': selected,
        'total_episodes': total_docs,
        'build_wall_s': elapsed,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'[shared_mem0] Built vector store {store_dir.name} ({total_docs} docs in {elapsed}s)', flush=True)
    return store_dir, vec_fp, all_mappings, False


def search_vector_store(
    store_dir,
    vec_fp,
    all_mappings,
    *,
    top_k=10,
    pool_k=40,
    threshold=0.1,
    pool_threshold=None,
    cases=None,
    force=False,
    publish_latest=True,
):
    """Run hybrid search against an already-built persistent vector store without re-indexing."""
    if pool_threshold is None:
        pool_threshold = threshold
    selected = list(cases) if cases else list(CASES)
    search_cfg = {
        'top_k': top_k,
        'pool_k': pool_k,
        'threshold': threshold,
        'pool_threshold': pool_threshold,
        'cases': sorted(selected),
        'questions': question_digest(selected),
    }
    ret_fp = hashlib.sha256(dump({'vec_fp': vec_fp, 'search': search_cfg}).encode('utf8')).hexdigest()
    index_dir = DEST / f'index-{vec_fp[:8]}-{ret_fp[:8]}'
    ret_path = index_dir / 'retrieval.json'

    if not force and ret_path.exists():
        print(f'[shared_mem0] Reusing cached retrieval {index_dir.name} (0ms search)', flush=True)
        if publish_latest:
            (DEST / 'latest.txt').write_text(index_dir.name, encoding='utf8')
        return index_dir, True

    t0 = time.perf_counter()
    index_dir.mkdir(parents=True, exist_ok=True)
    questions = source(ROOT / 'evaluation.sqlite3')
    cache = {}
    with offline(store_dir) as store:
        for user in selected:
            mapping = all_mappings[user]
            q = questions.execute('SELECT question FROM cases WHERE qid=?', (user,)).fetchone()[0]
            hits = store.search(q, filters={'user_id': user}, top_k=top_k, threshold=threshold, explain=True)['results']
            hits_pool = store.search(q, filters={'user_id': user}, top_k=pool_k, threshold=pool_threshold, explain=True)['results']
            if not hits or not all(h['id'] in mapping.values() for h in hits):
                raise ValueError(f'Missing or unscoped results for {user}')
            cache[user] = dict(
                mapping=mapping,
                hits=hits,
                hits_pool=hits_pool,
                search_config=dict(top_k=top_k, threshold=threshold, pool_k=pool_k, pool_threshold=pool_threshold),
                vecstore=store_dir.name,
                l2_fingerprint=vec_fp,
                retrieval_fingerprint=ret_fp,
            )
            print(user, len(mapping), len(hits), len(hits_pool), f'(thr={threshold}, pool_thr={pool_threshold})', flush=True)
    questions.close()
    elapsed = round(time.perf_counter() - t0, 3)

    ret_path.write_text(dump(cache), encoding='utf8')
    (index_dir / 'retrieval_manifest.json').write_text(
        json.dumps({
            'vecstore': store_dir.name,
            'l2_fingerprint': vec_fp,
            'retrieval_fingerprint': ret_fp,
            'search_config': search_cfg,
            'search_wall_s': elapsed,
        }, ensure_ascii=False, indent=2),
        encoding='utf8',
    )
    if publish_latest:
        (DEST / 'latest.txt').write_text(index_dir.name, encoding='utf8')
    print(f'[shared_mem0] Saved retrieval snapshot -> {index_dir.name} ({elapsed}s)', flush=True)
    return index_dir, False


def build(top_k=10, pool_k=40, threshold=0.1, pool_threshold=None, cases=None, force_index=False, force_search=False):
    DEST.mkdir(parents=True, exist_ok=True)
    store_dir, vec_fp, mappings, reused = ensure_vector_store(cases=cases, force=force_index)
    index_dir, _ = search_vector_store(
        store_dir,
        vec_fp,
        mappings,
        top_k=top_k,
        pool_k=pool_k,
        threshold=threshold,
        pool_threshold=pool_threshold,
        cases=cases,
        force=force_search or not reused,
    )
    return index_dir


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='*', default=None)
    parser.add_argument('--top-k', type=int, default=int(os.environ.get('DBCA_TOP_K', '10')))
    parser.add_argument('--pool-k', type=int, default=int(os.environ.get('DBCA_POOL_K', '40')))
    parser.add_argument('--threshold', type=float, default=float(os.environ.get('DBCA_THRESHOLD', '0.1')))
    parser.add_argument('--pool-threshold', type=float, default=None,
                        help='Score threshold for l2_budget extra candidate pool (defaults to --threshold for fairness)')
    parser.add_argument('--force-index', action='store_true', help='Rebuild Qdrant vector store from scratch')
    parser.add_argument('--force-search', action='store_true', help='Re-run search even if retrieval fingerprint exists')
    args = parser.parse_args()
    build(
        top_k=args.top_k,
        pool_k=args.pool_k,
        threshold=args.threshold,
        pool_threshold=args.pool_threshold,
        cases=args.cases,
        force_index=args.force_index,
        force_search=args.force_search,
    )
