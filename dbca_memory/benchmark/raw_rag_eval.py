"""Pure L1 raw-message hybrid RAG baseline (l1_raw_rag) with persistent Qdrant store.

Decouples:
  1. Raw chunk vector indexing (`store_<fp>/` + `store_manifest.json`), built ONCE per
     `(cases, granularity)` so changing `top_k`, `threshold`, or `budget` never re-embeds!
  2. Fast retrieval & context formatting (`raw_rag_budget_inputs.json` & `raw_rag_top10_inputs.json`).
"""
import argparse
from dbca_memory.benchmark.inputs import histories
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from statistics import mean
import time

from dbca_memory.benchmark.layer_pilot import CASES, OUT, ROOT, dump, history
from dbca_memory.paths import DEST
from dbca_memory.retrieval.shared_mem0 import offline


def _dir_bytes(path):
    path = Path(path)
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def group_turn_pairs(turns):
    """Group conversation turns into (start_turn, end_turn, role_label, combined_text) chunks."""
    chunks = []
    i = 0
    n = len(turns)
    while i < n:
        t = turns[i]
        role = t.get('role', 'user')
        content = (t.get('content') or '').strip()
        if not content:
            i += 1
            continue
        if role == 'user':
            parts = [f'user: {content}']
            end = i
            j = i + 1
            while j < n and turns[j].get('role') == 'assistant':
                a_text = (turns[j].get('content') or '').strip()
                if a_text:
                    parts.append(f'assistant: {a_text}')
                    end = j
                j += 1
            label = 'user+assistant' if end > i else 'user'
            chunks.append((i, end, label, '\n'.join(parts)))
            i = j
        else:
            chunks.append((i, i, role, f'{role}: {content}'))
            i += 1
    return chunks


def _ensure_raw_store(target_dir, sessions_db, selected, granularity, *, force_index=False):
    fp_payload = {
        'histories': histories(selected, sessions_db),
        'cases': sorted(selected),
        'granularity': granularity,
        'embedder': 'BAAI/bge-small-zh-v1.5+Qdrant/bm25+jieba',
    }
    store_fp = hashlib.sha256(dump(fp_payload).encode('utf8')).hexdigest()
    store_dir = target_dir / f'store_{store_fp[:10]}'
    manifest_path = store_dir / 'store_manifest.json'

    # Older stores lack a source digest. Leave them intact.
    if not force_index and manifest_path.exists() and (store_dir / 'vectors').is_dir():
        mf = json.loads(manifest_path.read_text(encoding='utf8'))
        if mf.get('store_fingerprint') == store_fp:
            print(f'[l1_raw_rag] Reusing persistent raw chunk store {store_dir.name} (0s rebuild)', flush=True)
            return store_dir, store_fp, mf, True

    if store_dir.exists():
        shutil.rmtree(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)

    t0_all = time.perf_counter()
    per_case_chunks = {}
    per_case_s = {}
    total_chunks = 0
    with offline(store_dir) as store:
        for qid in selected:
            t_ingest = time.perf_counter()
            chunk_count = 0
            for ordinal, date, turns in history(sessions_db, qid):
                when = date[:10].replace('/', '-') + 'T' + date[-5:]
                if granularity == 'turn_pair':
                    units = group_turn_pairs(turns)
                else:
                    units = [
                        (idx, idx, t.get('role', 'user'), (t.get('content') or '').strip())
                        for idx, t in enumerate(turns) if (t.get('content') or '').strip()
                    ]
                for start_t, end_t, role_label, body in units:
                    store.add(
                        [{'role': 'user', 'content': body}],
                        user_id=qid,
                        infer=False,
                        metadata={
                            'session': ordinal,
                            'turn': start_t,
                            'turn_end': end_t,
                            'role': role_label,
                            'observed_at': when,
                        },
                    )
                    chunk_count += 1
            per_case_s[qid] = round(time.perf_counter() - t_ingest, 3)
            per_case_chunks[qid] = chunk_count
            total_chunks += chunk_count
            print(f'[l1_raw_rag:{granularity}] indexed {qid}: {chunk_count} chunks ({per_case_s[qid]}s)', flush=True)

    manifest = {
        'store_fingerprint': store_fp,
        'granularity': granularity,
        'cases': sorted(selected),
        'per_case_chunks': per_case_chunks,
        'per_case_ingest_s': per_case_s,
        'total_chunks': total_chunks,
        'ingest_wall_s': round(time.perf_counter() - t0_all, 3),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
    return store_dir, store_fp, manifest, False


def build_raw_rag(
    *,
    ablation_index=None,
    cases=None,
    granularity='turn_pair',
    top_k=30,
    threshold=0.1,
    raw_char_limit=1200,
    default_budget=2600,
    max_limit=4600,
    force_index=False,
):
    selected = list(cases) if cases else list(CASES)
    budgets = {}
    if ablation_index:
        ab_path = DEST / ablation_index / 'ablation_inputs.json'
        if ab_path.exists():
            ab_data = json.loads(ab_path.read_text(encoding='utf8'))
            for it in ab_data.get('items', []):
                budgets[it['qid']] = it['stats']['chars'].get('l2_l3_l1', default_budget)

    target_dir = OUT / f'l1_raw_rag_{granularity}'
    target_dir.mkdir(parents=True, exist_ok=True)

    sessions_db = sqlite3.connect((ROOT / 'sessions.sqlite3').as_uri() + '?mode=ro', uri=True)
    gold_db = sqlite3.connect((ROOT / 'evaluation.sqlite3').as_uri() + '?mode=ro', uri=True)

    store_dir, store_fp, manifest, reused_store = _ensure_raw_store(
        target_dir, sessions_db, selected, granularity, force_index=force_index
    )

    items = []
    with offline(store_dir) as store:
        for qid in selected:
            kind, asked, question, ids_json, ev_json = gold_db.execute(
                'SELECT kind, asked, question, ids, evidence FROM cases WHERE qid=?', (qid,)
            ).fetchone()
            relevant = set(json.loads(ev_json))
            gold_sessions = {i for i, sid in enumerate(json.loads(ids_json)) if sid in relevant}

            t_search = time.perf_counter()
            hits = store.search(
                question,
                filters={'user_id': qid},
                top_k=top_k,
                threshold=threshold,
                explain=True,
            )['results']
            search_ms = round((time.perf_counter() - t_search) * 1000.0, 2)

            def _fmt(h, cap=None):
                meta = h.get('metadata') or {}
                s = meta.get('session')
                t0 = meta.get('turn')
                t1 = meta.get('turn_end', t0)
                t_tag = f'T{t0}' if t0 == t1 else f'T{t0}-{t1}'
                when = meta.get('observed_at', '')
                role = meta.get('role', 'user')
                body = h.get('memory') or ''
                if cap is not None:
                    body = body[:cap]
                return s, f'S{s} {t_tag} {when} {role}原文 {body}'

            top10_lines, top10_sessions = [], []
            for h in hits[:10]:
                s, line = _fmt(h, cap=None)
                top10_lines.append(line)
                if s not in top10_sessions:
                    top10_sessions.append(s)
            ctx_uncapped = '\n'.join(top10_lines)

            target_chars = min(max_limit, budgets.get(qid, default_budget))
            lines, used_sessions = [], []
            cur_len = 0
            for h in hits:
                s, line = _fmt(h, cap=raw_char_limit)
                if lines and cur_len + 1 + len(line) > target_chars:
                    remain = target_chars - cur_len - 1
                    if remain > 60:
                        lines.append(line[:remain])
                        if s not in used_sessions:
                            used_sessions.append(s)
                    break
                lines.append(line)
                cur_len += (1 if len(lines) > 1 else 0) + len(line)
                if s not in used_sessions:
                    used_sessions.append(s)
            ctx = '\n'.join(lines)[:target_chars]

            ranked_sessions = []
            for h in hits:
                s = (h.get('metadata') or {}).get('session')
                if s is not None and s not in ranked_sessions:
                    ranked_sessions.append(s)
            chunk_count = (manifest.get('per_case_chunks') or {}).get(qid, 0)
            ingest_s = (manifest.get('per_case_ingest_s') or {}).get(qid, 0.0)
            row = {
                'qid': qid,
                'kind': kind,
                'asked': asked,
                'question': question,
                'granularity': granularity,
                'threshold': threshold,
                'indexed_chunks': chunk_count,
                'ingest_s': ingest_s,
                'reused_store': reused_store,
                'search_ms': search_ms,
                'target_budget_chars': target_chars,
                'context_chars': len(ctx),
                'uncapped_chars': len(ctx_uncapped),
                'used_chunks': len(lines),
                'used_sessions': used_sessions,
                'top10_sessions': top10_sessions,
                'ranked_sessions': ranked_sessions[:10],
                'context': ctx,
                'context_uncapped': ctx_uncapped,
            }
            if not qid.endswith('_abs') and gold_sessions:
                row['recall5'] = len(gold_sessions.intersection(ranked_sessions[:5])) / len(gold_sessions)
                row['recall10'] = len(gold_sessions.intersection(ranked_sessions[:10])) / len(gold_sessions)
                row['in_ctx_recall'] = len(gold_sessions.intersection(used_sessions)) / len(gold_sessions)
                row['top10_recall'] = len(gold_sessions.intersection(top10_sessions)) / len(gold_sessions)
            items.append(row)
            print(
                f'[l1_raw_rag:{granularity}] {qid}: search={search_ms}ms (reused_store={reused_store}), '
                f'budget={len(ctx)}/{target_chars} chars, uncapped_top10={len(ctx_uncapped)} chars',
                flush=True,
            )

    sessions_db.close()
    gold_db.close()

    disk_bytes = {
        'vectors': _dir_bytes(store_dir / 'vectors'),
        'history_db': (store_dir / 'history.db').stat().st_size if (store_dir / 'history.db').exists() else 0,
        'total': _dir_bytes(store_dir),
    }
    total_chunks = manifest.get('total_chunks', 0)
    mode_prefix = 'l1_raw_rag' if granularity == 'turn_pair' else f'l1_raw_rag_{granularity}'
    common_meta = {
        'granularity': granularity,
        'threshold': threshold,
        'top_k': top_k,
        'store_fingerprint': store_fp,
        'reused_store': reused_store,
        'ablation_index': ablation_index,
        'total_indexed_chunks': total_chunks,
        'disk_bytes': disk_bytes,
        'avg_search_ms': round(mean(it['search_ms'] for it in items), 2),
    }
    payload_budget = {
        'mode': f'{mode_prefix}_budget',
        **common_meta,
        'avg_context_chars': round(mean(it['context_chars'] for it in items), 1),
        'items': [{k: v for k, v in it.items() if k != 'context_uncapped'} for it in items],
    }
    payload_uncapped = {
        'mode': f'{mode_prefix}_top10',
        **common_meta,
        'avg_context_chars': round(mean(it['uncapped_chars'] for it in items), 1),
        'items': [
            {**{k: v for k, v in it.items() if k not in ('context', 'context_uncapped')},
             'context': it['context_uncapped'], 'context_chars': it['uncapped_chars']}
            for it in items
        ],
    }
    out_budget = target_dir / 'raw_rag_budget_inputs.json'
    out_uncapped = target_dir / 'raw_rag_top10_inputs.json'
    out_budget.write_text(json.dumps(payload_budget, ensure_ascii=False, indent=2), encoding='utf8')
    out_uncapped.write_text(json.dumps(payload_uncapped, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'\nSaved -> {out_budget}\nSaved -> {out_uncapped}')
    return out_uncapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ablation-index', default=None)
    parser.add_argument('--cases', nargs='*', default=None)
    parser.add_argument('--granularity', choices=('turn_pair', 'message'), default='turn_pair')
    parser.add_argument('--top-k', type=int, default=30)
    parser.add_argument('--threshold', type=float, default=0.1)
    parser.add_argument('--raw-char-limit', type=int, default=1200)
    parser.add_argument('--default-budget', type=int, default=2600)
    parser.add_argument('--force-index', action='store_true')
    args = parser.parse_args()
    build_raw_rag(
        ablation_index=args.ablation_index,
        cases=args.cases,
        granularity=args.granularity,
        top_k=args.top_k,
        threshold=args.threshold,
        raw_char_limit=args.raw_char_limit,
        default_budget=args.default_budget,
        force_index=args.force_index,
    )


if __name__ == '__main__':
    main()
