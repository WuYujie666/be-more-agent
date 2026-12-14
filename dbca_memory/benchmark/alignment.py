"""Align each extracted memory to one source turn within its own session."""
from contextlib import closing
import json
import re
import sqlite3

from dbca_memory.benchmark.layer_pilot import history, dump
from dbca_memory.paths import DATABASE, OUT, ROOT


def source(path):
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)


def tokens(s):
    parts = re.findall(r'[a-z0-9]+|[\u3400-\u9fff]+', s.lower())
    return [word for p in parts for word in
            ([p] if p.isascii() or len(p)==1 else [p[i:i+2] for i in range(len(p)-1)])]


def _ingest(db, src, cases):
    errors, aligned = [], []
    for k in cases:
        memory = json.loads((OUT / f'{k}.json').read_bytes())
        for i, date, turns in history(src, k):
            when = date[:10].replace('/', '-') + 'T' + date[-5:]
            sid = db.execute('INSERT INTO sessions VALUES(NULL,?,?,?)', (k, i, when)).lastrowid
            mids = [db.execute('INSERT INTO messages VALUES(NULL,?,?,?,?,?)',
                               (k, sid, j, turn['role'], turn['content'])).lastrowid
                    for j, turn in enumerate(turns)]
            for entry in memory[str(i)]:
                fields = [v.strip() for v in entry.split('|', 3)]
                if len(fields) != 4 or not all(fields) or not fields[0].isdecimal():
                    errors.append([k, i, entry])
                    continue
                pos, subject, attr, body = fields
                pos = int(pos)
                role = 'assistant' if subject == '助手' or attr == '回复' else 'user'
                # Lexical grounding is a heuristic; it cannot establish entailment.
                words = set(tokens(body)) - {'用户','助手'}
                candidates = [(len(words.intersection(tokens(t['content']))), -abs(j-pos), j)
                              for j, t in enumerate(turns) if t['role'] == role]
                hits, _, best = max(candidates, default=(0, 0, -1))
                if hits < max(1, len(words) * .2):
                    errors.append([k, i, entry])
                    continue
                if best != pos:
                    aligned.append([k, i, entry, best])
                    pos = best
                db.execute("""INSERT INTO episodes(user_id,message_id,subject,attribute,body)
                    VALUES(?,?,?,?,?) ON CONFLICT(message_id,subject,attribute,body) DO NOTHING""",
                           (k, mids[pos], subject, attr, body))
    (OUT / 'rejected.json').write_text(dump(errors), encoding='utf8')
    (OUT / 'alignment.json').write_text(dump(aligned), encoding='utf8')


def align(cases):
    with closing(source(ROOT / 'sessions.sqlite3')) as src, closing(sqlite3.connect(':memory:')) as db:
        db.executescript((DATABASE / 'alignment.sql').read_text(encoding='utf8'))
        with db:
            _ingest(db, src, cases)
        with closing(sqlite3.connect(OUT / 'memory_v2.sqlite3')) as target:
            db.backup(target)
