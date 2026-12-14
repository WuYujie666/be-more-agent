"""Store model-provided facts and maintain time-ordered evidence."""


def record(db, user, subject, predicate, value, when, episode, *, single):
    """Call inside a transaction, in chronological order. Repetition adds evidence."""
    key = user, subject, predicate
    prior = db.execute('''SELECT is_single FROM facts WHERE user_id=? AND subject=?
                            AND predicate=? LIMIT 1''', key).fetchone()
    if prior and prior[0] != single:
        raise ValueError('Inconsistent cardinality for the same attribute')
    if single:
        db.execute("""UPDATE facts SET valid_to=? WHERE user_id=? AND subject=?
            AND predicate=? AND valid_to IS NULL AND value<>?""", (when, *key, value))
    row = db.execute("""SELECT id FROM current_facts WHERE user_id=? AND subject=?
        AND predicate=? AND value=?""", (*key, value)).fetchone()
    if row:
        fid = row[0]
    else:
        fid = db.execute("""INSERT INTO facts(user_id,subject,predicate,value,content,valid_from,is_single)
            VALUES(?,?,?,?,?,?,?)""", (*key, value, f'{subject}的{predicate}：{value}', when, single)).lastrowid
    db.execute('INSERT OR IGNORE INTO fact_evidence VALUES(?,?,?)', (user,fid,episode))
    return fid
