"""Offline L2 snapshot. SQLite holds text, dense vectors and the FTS5 index."""
import numpy as np

from dbca_memory.retrieval.zh_keywords import segment


def unit(vector):
    v = np.asarray(vector, dtype='<f4')
    norm = np.linalg.norm(v)
    if v.ndim != 1 or not np.isfinite(norm) or norm == 0:
        raise ValueError('Expected a finite nonzero embedding')
    return v / norm


def build(db, rows):
    """Populate an empty snapshot in one transaction, including tokenized postings."""
    with db:
        db.execute('BEGIN')
        db.execute("""CREATE TABLE docs(
            user_id TEXT NOT NULL, mid TEXT NOT NULL, body TEXT NOT NULL,
            embedding BLOB NOT NULL, PRIMARY KEY(user_id,mid))""")
        db.execute("CREATE VIRTUAL TABLE terms USING fts5(tokens,content='')")
        for user, mid, body, vector in rows:
            cur = db.execute('INSERT INTO docs VALUES(?,?,?,?)',
                             (user, mid, body, unit(vector).tobytes()))
            db.execute('INSERT INTO terms(rowid,tokens) VALUES(?,?)',
                       (cur.lastrowid, segment(body)))


def candidates(db, user, vector, tokens, limit):
    rows = db.execute('SELECT mid,embedding FROM docs WHERE user_id=? ORDER BY rowid',
                      (user,)).fetchall()
    if not rows:
        return [], {}
    query = unit(vector)
    matrix = np.frombuffer(b''.join(v for _, v in rows), dtype='<f4').reshape(len(rows), len(query))
    scores = matrix @ query
    dense = [(rows[i][0], float(scores[i])) for i in np.argsort(-scores, kind='stable')[:limit]]
    match = ' OR '.join('"' + word.replace('"', '""') + '"' for word in tokens.split())
    lexical = {}
    if match:
        lexical = dict(db.execute("""SELECT d.mid,-rank FROM terms
            JOIN docs d ON d.rowid=terms.rowid WHERE terms MATCH ? AND d.user_id=?
            ORDER BY rank,terms.rowid LIMIT ?""", (match, user, limit)))
    return dense, lexical


def search(db, user, question, vector, config):
    from mem0.utils.scoring import get_bm25_params, normalize_bm25, score_and_rank

    tokens = segment(question)
    params = get_bm25_params(question, lemmatized=tokens)
    k, pool_k = config['top_k'], config['pool_k']
    if min(k, pool_k) <= 0 or not all(0 <= config[t] <= 1 for t in ('threshold', 'pool_threshold')):
        raise ValueError('Positive top-k and thresholds in [0,1] required')
    dense, lexical = candidates(db, user, vector, tokens, max(60, 4 * max(k, pool_k)))

    def ranked(count, threshold):
        limit = max(60, 4 * count)
        return score_and_rank(
            [dict(id=m, score=s) for m, s in dense[:limit]],
            {m: normalize_bm25(s, *params) for m, s in list(lexical.items())[:limit] if s > 0},
            {}, threshold, count, explain=True)

    hits = ranked(k, config['threshold'])
    pool = ranked(pool_k, config['pool_threshold'])
    ids = sorted({h['id'] for h in hits + pool})
    if ids:
        marks = ','.join('?' for _ in ids)
        bodies = dict(db.execute(f'SELECT mid,body FROM docs WHERE user_id=? AND mid IN ({marks})',
                                 [user, *ids]))
        for hit in hits + pool:
            hit['memory'] = bodies[hit['id']]
            hit['user_id'] = user
            del hit['payload']
    return hits, pool
