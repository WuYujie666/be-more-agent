"""Paired offline retrieval benchmark. Uses a disposable copy of the frozen index."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time

import numpy as np
from mem0.utils.scoring import get_bm25_params, normalize_bm25, score_and_rank

from dbca_memory.benchmark.alignment import source
from dbca_memory.paths import ROOT
from dbca_memory.retrieval.shared_mem0 import offline
from dbca_memory.retrieval.sqlite_hybrid import build, candidates
from dbca_memory.retrieval.zh_keywords import segment


def points(store, cache):
    offset = None
    while True:
        batch, offset = store.client.scroll(store.collection_name, limit=256, offset=offset,
                                            with_vectors=True, with_payload=True)
        for point in batch:
            user = point.payload['user_id']
            if user not in cache:
                raise ValueError('Snapshot contains unrelated users')
            yield user, str(point.id), point.payload['data'], point.vector['']
        if offset is None:
            break


def retrieve(engine, db, store, user, question, vec, k, threshold):
    tokens = segment(question)
    limit = max(60, k * 4)
    if engine == 'sqlite':
        dense, lexical = candidates(db, user, vec, tokens, limit)
    else:
        scope = {'user_id': user}
        hits = store.search(question, vec, limit, scope)
        dense = [(str(h.id), h.score) for h in hits]
        lexical = {str(h.id): h.score for h in store.keyword_search(tokens, limit, scope)}
    params = get_bm25_params(question, lemmatized=tokens)
    ranked = score_and_rank([dict(id=mid, score=s) for mid, s in dense],
                            {m: normalize_bm25(s, *params) for m, s in lexical.items() if s > 0},
                            {}, threshold, k)
    ids = [r['id'] for r in ranked]
    if engine == 'sqlite' and ids:
        marks = ','.join('?' * len(ids))
        bodies = dict(db.execute(f'SELECT mid,body FROM docs WHERE user_id=? AND mid IN ({marks})',
                                 (user, *ids)))
    elif ids:
        bodies = {str(h.id): h.payload['data'] for h in hits}
    else:
        bodies = {}
    return [(m, bodies[m]) for m in ids], [m for m, _ in dense[:k]]


def timings(samples):
    return dict(zip(('p50_ms', 'p95_ms'), np.percentile(samples, [50, 95]).round(4).tolist()))


def replay(index, repeats, tmp):
    cache = json.loads((index / 'retrieval.json').read_bytes())
    name, = {v['vecstore'] for v in cache.values()}
    original = index.parent / name / 'vectors'
    size = sum(f.stat().st_size for f in original.rglob('*') if f.is_file())
    shutil.copytree(original, tmp / 'vectors')
    file = tmp / 'l2.sqlite3'
    report = dict(index=index.name, repeats_per_question=repeats, qdrant_vector_bytes=size, cases={})
    with offline(tmp) as memory, closing(sqlite3.connect(file)) as db, \
            closing(source(ROOT / 'evaluation.sqlite3')) as gold, \
            closing(source(index.parent.parent / 'memory_v2.sqlite3')) as src:
        store = memory.vector_store
        build(db, points(store, cache))
        report['sqlite_l2_bytes'] = file.stat().st_size
        for user, data in cache.items():
            mapping = data['mapping']
            turns = {mapping[str(eid)]: (ordinal, turn) for eid, ordinal, turn in src.execute("""
                SELECT e.id,s.ordinal,m.turn_index FROM episodes e JOIN messages m ON m.id=e.message_id
                JOIN sessions s ON s.id=m.session_id WHERE e.user_id=?""", (user,))}
            if set(turns) != {m for m, in db.execute('SELECT mid FROM docs WHERE user_id=?', (user,))}:
                raise ValueError('Mismatched memory IDs')
            q, = gold.execute('SELECT question FROM cases WHERE qid=?', (user,)).fetchone()
            vec = memory.embedding_model.embed(q, 'search')
            cfg = data['search_config']
            k = cfg['top_k']
            args = db, store, user, q, vec, k, cfg['threshold']
            engines = ['qdrant', 'sqlite']
            results = {e: retrieve(e, *args) for e in engines}
            if results['qdrant'][0] != [(h['id'], h['memory']) for h in data['hits']]:
                raise ValueError(f'{user}: replay did not reproduce frozen Mem0 top-k')
            samples = {e: [] for e in engines}
            for i in range(repeats):
                for engine in engines[::1 if i % 2 else -1]:
                    start = time.perf_counter_ns()
                    out = retrieve(engine, *args)
                    samples[engine].append((time.perf_counter_ns() - start) / 1e6)
                    if out != results[engine]:
                        raise ValueError('Unstable replay')
            ids, evidence = gold.execute('SELECT ids,evidence FROM cases WHERE qid=?', (user,)).fetchone()
            expected = {i for i, sid in enumerate(json.loads(ids)) if sid in json.loads(evidence)}
            (a, da), (b, db_ids) = results.values()
            case = dict(memories=len(turns), k=k, threshold=cfg['threshold'],
                        dense_overlap=len(set(da) & set(db_ids)), overlap=len(set(a) & set(b)),
                        same_position=sum(x == y for x, y in zip(a, b)), evidence_sessions=sorted(expected))
            for e, (hits, _) in results.items():
                positions = [turns[m] for m, _ in hits]
                found = [i for i, _ in positions]
                case[e] = dict(**timings(samples[e]), top_session_turns=positions,
                               evidence_hits=sorted(set(found) & expected))
            report['cases'][user] = case
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=Path)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        result = replay(args.index.resolve(), args.repeats, Path(folder))
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + '\n', encoding='utf8')
