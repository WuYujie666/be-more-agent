"""Shared frozen L2 for the PC ablations. The orchestration imports no ML libraries."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile

from dbca_memory.benchmark.alignment import source
from dbca_memory.benchmark.inputs import digest, questions
from dbca_memory.benchmark.llm_runner import _atomic_write_json
from dbca_memory.paths import DEST, OUT, PACKAGE, ROOT

MODEL = 'BAAI/bge-small-zh-v1.5'


def index_paths(selected, top_k, pool_k, threshold, pool_threshold):
    from hashlib import sha256
    h = sha256(b'sqlite-fts5-jieba-v1:' + MODEL.encode())
    with closing(source(OUT / 'memory_v2.sqlite3')) as src:
        for user in sorted(selected):
            for row in src.execute('SELECT id,user_id,body FROM episodes WHERE user_id=? ORDER BY id', (user,)):
                h.update(digest(row).encode())
    vec_fp = h.hexdigest()
    config = dict(top_k=top_k, pool_k=pool_k, threshold=threshold, pool_threshold=pool_threshold)
    ret_fp = digest([vec_fp, sorted(selected), questions(selected), config])
    return DEST / f'l2-{vec_fp[:16]}.sqlite3', DEST / f'index-{ret_fp[:16]}', config


def _rows(src, selected, model):
    for user in sorted(selected):
        docs = src.execute('SELECT id,body FROM episodes WHERE user_id=? ORDER BY id', (user,)).fetchall()
        if not docs:
            raise ValueError(f'No grounded L2 memories for {user}')
        vectors = model.embed([body.replace('\n', ' ') for _, body in docs])
        for (eid, body), vec in zip(docs, vectors, strict=True):
            yield user, str(eid), body, vec


def build(selected, top_k=10, pool_k=40, threshold=0.1, pool_threshold=None):
    from fastembed import TextEmbedding
    from dbca_memory.retrieval.sqlite_hybrid import build as populate, search

    if pool_threshold is None:
        pool_threshold = threshold
    path, folder, config = index_paths(selected, top_k, pool_k, threshold, pool_threshold)
    folder.mkdir(parents=True, exist_ok=True)
    model = TextEmbedding(model_name=MODEL, threads=2, providers=['CPUExecutionProvider'],
                          cache_dir=str(PACKAGE.parent / 'cache/memory-models'))
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=DEST) as tmp:
            stage = Path(tmp) / path.name
            with closing(sqlite3.connect(stage)) as db, closing(source(OUT / 'memory_v2.sqlite3')) as src:
                populate(db, _rows(src, selected, model))
            os.replace(stage, path)

    results = {}
    with closing(source(path)) as db, closing(source(ROOT / 'evaluation.sqlite3')) as gold:
        for user in selected:
            question, = gold.execute('SELECT question FROM cases WHERE qid=?', (user,)).fetchone()
            vector = next(iter(model.embed([question.replace('\n', ' ')])))
            hits, pool = search(db, user, question, vector, config)
            if not hits:
                raise ValueError(f'No L2 hits for {user} at threshold {threshold}')
            results[user] = dict(hits=hits, hits_pool=pool, search_config=config, sqlite_index=path.name)
    _atomic_write_json(folder / 'retrieval.json', results)
    (DEST / 'latest.txt').write_text(folder.name, encoding='utf8')
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', required=True)
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--pool-k', type=int, default=40)
    parser.add_argument('--threshold', type=float, default=0.1)
    parser.add_argument('--pool-threshold', type=float)
    args = parser.parse_args()
    print(build(args.cases, args.top_k, args.pool_k, args.threshold, args.pool_threshold))
