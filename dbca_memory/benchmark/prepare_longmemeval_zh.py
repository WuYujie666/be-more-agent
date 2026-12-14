"""Prepare the pinned LongMemEval-S Chinese corpus without any model calls."""
import hashlib
import json
from dbca_memory.paths import ROOT
import sqlite3
from urllib.request import urlretrieve

URL = ('https://huggingface.co/datasets/justis-xu/memory-eval-zh/resolve/'
       'e209267490c686980b29c1bd9571a01edcde1877/longmemeval-s/longmemeval_s_cleaned_zh.json')
SHA = '94bfa0a214aa86ca901e364b8e67c327e833914a197a1012a2e1cee186b14af3'


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'zh.json'
    if not source.exists():
        urlretrieve(URL, source)
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError('Chinese corpus checksum mismatch')
    questions = json.loads(data)
    del data
    db = sqlite3.connect(ROOT / 'sessions.sqlite3')
    db.execute("ATTACH DATABASE ? AS gold", (str(ROOT / 'evaluation.sqlite3'),))
    db.execute('BEGIN')
    with db:
        db.execute('CREATE TABLE IF NOT EXISTS transcripts(hash TEXT PRIMARY KEY, messages TEXT NOT NULL)')
        db.execute('''CREATE TABLE IF NOT EXISTS sessions(
            qid TEXT, ordinal INTEGER, observed TEXT, hash TEXT,
            PRIMARY KEY(qid,ordinal)) WITHOUT ROWID''')
        db.execute('''CREATE TABLE IF NOT EXISTS gold.cases(
            qid TEXT PRIMARY KEY, kind TEXT, asked TEXT, question TEXT, answer TEXT,
            ids TEXT, evidence TEXT)''')
        for q in questions:
            qid = q['question_id']
            ids = q['haystack_session_ids']
            evidence = q['answer_session_ids']
            if not set(evidence).issubset(ids):
                raise ValueError(qid)
            db.execute('INSERT OR REPLACE INTO gold.cases VALUES(?,?,?,?,?,?,?)',
                       (qid, q['question_type'], q['question_date'], q['question'],
                        json.dumps(q['answer'], ensure_ascii=False), json.dumps(ids), json.dumps(evidence)))
            # Keep source IDs and has_answer annotations out of extraction inputs.
            for i, (date, turns) in enumerate(zip(q['haystack_dates'], q['haystack_sessions'], strict=True)):
                body = json.dumps([dict(role=t['role'], content=t['content']) for t in turns],
                                  ensure_ascii=False, separators=(',', ':'))
                key = hashlib.sha256(body.encode()).hexdigest()
                db.execute('INSERT OR IGNORE INTO transcripts VALUES(?,?)', (key, body))
                db.execute('INSERT OR REPLACE INTO sessions VALUES(?,?,?,?)', (qid, i, date, key))
            if len(ids) != len(q['haystack_sessions']):
                raise ValueError(qid)
        print('questions, sessions, distinct texts, dated texts:', db.execute(
            "SELECT count(DISTINCT qid),count(*),count(DISTINCT hash),count(DISTINCT hash||observed) FROM sessions"
        ).fetchone())
        for table in ('transcripts', 'sessions JOIN transcripts USING(hash)'):
            print(table, 'turns, JSON chars:', db.execute(
                f'SELECT sum(json_array_length(messages)), sum(length(messages)) FROM {table}').fetchone())
    db.close()


if __name__ == '__main__':
    main()
