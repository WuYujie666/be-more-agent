"""Content fingerprints shared by Windows orchestration and WSL workers."""
from contextlib import closing
import hashlib
import json
import sqlite3

from dbca_memory.paths import ROOT


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def histories(cases, db=None):
    if db is None:
        with closing(sqlite3.connect((ROOT / 'sessions.sqlite3').as_uri() + '?mode=ro', uri=True)) as src:
            return histories(cases, src)
    rows = {}
    for qid in sorted(cases):
        h = hashlib.sha256()
        for i, date, messages in db.execute(
                'SELECT ordinal,observed,messages FROM sessions JOIN transcripts USING(hash) '
                'WHERE qid=? ORDER BY ordinal', (qid,)):
            h.update(digest([i, date, json.loads(messages)]).encode())
        rows[qid] = h.hexdigest()
    return digest(rows)


def questions(cases, *, references=False):
    # Reference answers must never participate in retrieval or reader cache keys.
    fields = 'kind,question,answer' if references else 'kind,asked,question'
    with closing(sqlite3.connect((ROOT / 'evaluation.sqlite3').as_uri() + '?mode=ro', uri=True)) as db:
        return digest({qid: db.execute(f'SELECT {fields} FROM cases WHERE qid=?', (qid,)).fetchone()
                       for qid in sorted(cases)})


def native_search_key(cases, top_k, threshold, limit, effort, endpoint):
    return digest([histories(cases), questions(cases), top_k, threshold, limit,
                   effort, endpoint, 'pc-store-v4-observed-order'])[:16]
