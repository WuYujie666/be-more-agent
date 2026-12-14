"""Link per-session L3 candidates to grounded L2 episodes without extra model calls."""
import json

from dbca_memory.paths import OUT


def load_causal_claims(db, user):
    """Keep candidates supported by a user turn from the same session."""
    raw_by_session = json.loads((OUT / f'{user}.claims.json').read_bytes())
    rows = db.execute("""SELECT e.id, s.ordinal, e.subject, e.attribute, e.body
        FROM episodes e JOIN messages m ON m.id=e.message_id JOIN sessions s ON s.id=m.session_id
        WHERE e.user_id=? AND m.role='user' ORDER BY s.ordinal, m.turn_index, e.id""", (user,)).fetchall()

    by_key = {}
    for eid, ordinal, subj, attr, body in rows:
        by_key.setdefault((str(ordinal), subj, attr, body), []).append(eid)

    claims = {}
    modes = {}
    skipped = 0
    total = 0
    # Resolve cardinality using the first observation, even for out-of-order sessions.
    for (ordinal,) in db.execute('SELECT ordinal FROM sessions WHERE user_id=? ORDER BY observed_at,ordinal', (user,)):
        ordinal_str = str(ordinal)
        records = raw_by_session.get(ordinal_str, [])
        for rec in records:
            key = (str(ordinal_str), rec['subject'], rec['attribute'], rec['body'])
            eids = by_key.get(key)
            if not eids:
                skipped += len(rec.get('claims') or [])
                continue
            eid = eids[0]
            for c in (rec.get('claims') or []):
                pred = str(c.get('predicate', '')).strip()
                val = str(c.get('value', '')).strip()
                single = bool(c.get('single', False))
                if not pred or not val:
                    skipped += 1
                    continue
                slot = (rec['subject'], pred)
                if modes.setdefault(slot, single) != single:
                    skipped += 1
                    continue
                claims.setdefault(eid, []).append((pred, val, single))
                total += 1
    print(f'{user} [causal_l3]: {total} claims across {len(claims)} episodes, skipped {skipped}', flush=True)
    return claims
