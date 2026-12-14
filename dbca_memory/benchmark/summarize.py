"""Summarize ablation and native Mem0 benchmark results into metrics.json and summary.md."""
import argparse
import json
from pathlib import Path
from statistics import mean

from dbca_memory.benchmark.layer_pilot import CASES
from dbca_memory.benchmark.alignment import source
from dbca_memory.paths import DEST, ROOT


def _find_scores(base, judge_folder=None):
    if judge_folder:
        path = base / judge_folder / 'scores.json'
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    candidates = sorted(base.glob('judge_*/scores.json'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f'No judge_*/scores.json found under {base}')
    return candidates[0]


def summarize(index_dir, *, subdir='reader_v3', judge_folder=None):
    index_dir = Path(index_dir)
    base = index_dir / subdir
    scores_path = _find_scores(base, judge_folder)
    votes = json.loads(scores_path.read_bytes())
    labels = {(v['group'], v['question_id']): bool(v['label']) for v in votes}
    modes = []
    for v in votes:
        if v['group'] not in modes:
            modes.append(v['group'])

    retrieval = json.loads((index_dir / 'retrieval.json').read_bytes()) if (index_dir / 'retrieval.json').exists() else {}
    ablation = json.loads((index_dir / 'ablation_inputs.json').read_bytes()) if (index_dir / 'ablation_inputs.json').exists() else None
    ablation_by_qid = {it['qid']: it for it in ablation['items']} if ablation else {}

    answers_by_mode = {m: json.loads((base / f'{m}.json').read_bytes()) for m in modes}
    qids = sorted({v['question_id'] for v in votes}, key=lambda q: CASES.index(q) if q in CASES else 9999)
    db = source(ROOT / 'evaluation.sqlite3')
    relations = source(index_dir / 'relations.sqlite3') if retrieval else None
    rows = []
    for qid in qids:
        kind, question, ids, evidence = db.execute(
            'SELECT kind,question,ids,evidence FROM cases WHERE qid=?', (qid,)
        ).fetchone()
        relevant = set(json.loads(evidence))
        gold = {i for i, sid in enumerate(json.loads(ids)) if sid in relevant}
        row = dict(qid=qid, kind=kind, is_abstention=qid.endswith('_abs'), question=question)
        if qid in retrieval:
            hits = retrieval[qid]['hits']
            # SQLite L2 hits carry a memory ID. Resolve the original turn from its evidence.
            sessions = [relations.execute(
                'SELECT ordinal FROM sources WHERE user_id=? AND memory_id=? ORDER BY ordinal,turn LIMIT 1',
                (qid, h['id'])).fetchone()[0] for h in hits]
            row['sessions'] = sessions
            if not qid.endswith('_abs') and gold:
                row['missing'] = sorted(gold.difference(sessions))
                for k in (5, 10):
                    row[f'recall{k}'] = len(gold.intersection(sessions[:k])) / len(gold)
        if qid in ablation_by_qid:
            row['ablation_stats'] = ablation_by_qid[qid]['stats']
        for m in modes:
            if (m, qid) in labels:
                row[m] = labels[(m, qid)]
            rec = answers_by_mode.get(m, {}).get(qid, {})
            if 'context_chars' in rec:
                row[f'{m}_chars'] = rec['context_chars']
            if 'latency_s' in rec:
                row[f'{m}_latency_s'] = rec['latency_s']
        rows.append(row)
    db.close()
    if relations is not None:
        relations.close()

    (base / 'metrics.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf8')

    # Build Markdown summary report
    lines = [
        f'# 消融与对比评测汇总（{index_dir.name} / {subdir}）',
        '',
        f'- 裁判结果：`{scores_path.parent.name}/scores.json`',
        f'- 评测题数：{len(rows)}（可回答 {sum(not r["is_abstention"] for r in rows)}，拒答 {sum(r["is_abstention"] for r in rows)}）',
    ]
    if any('recall10' in r for r in rows):
        r5 = mean(r['recall5'] for r in rows if 'recall5' in r)
        r10 = mean(r['recall10'] for r in rows if 'recall10' in r)
        full = sum(r.get('recall10') == 1 for r in rows)
        ans_n = sum('recall10' in r for r in rows)
        lines.append(f'- 共享 L2 检索召回：Recall@5 = {r5:.1%}，Recall@10 = {r10:.1%}，完全覆盖 = {full}/{ans_n}')
    def _render_table(selected_modes):
        tbl = ['| 组别 | 总体准确率 | 可回答题 | 拒答题 | 平均上下文字符 | 平均延迟(s) |', '|---|---:|---:|---:|---:|---:|']
        for m in selected_modes:
            sub = [r for r in rows if m in r]
            ans = [r for r in sub if not r['is_abstention']]
            ab = [r for r in sub if r['is_abstention']]
            acc = f'{sum(r[m] for r in sub)}/{len(sub)} ({100*sum(r[m] for r in sub)/len(sub):.1f}%)' if sub else '-'
            acc_ans = f'{sum(r[m] for r in ans)}/{len(ans)}' if ans else '-'
            acc_ab = f'{sum(r[m] for r in ab)}/{len(ab)}' if ab else '-'
            chars = [r[f'{m}_chars'] for r in sub if f'{m}_chars' in r]
            lats = [r[f'{m}_latency_s'] for r in sub if f'{m}_latency_s' in r]
            avg_c = f'{mean(chars):.0f}' if chars else '-'
            avg_l = f'{mean(lats):.2f}' if lats else '-'
            tbl.append(f'| `{m}` | {acc} | {acc_ans} | {acc_ab} | {avg_c} | {avg_l} |')
        return tbl

    ablation_order = ('l2_only', 'l2_l3', 'l2_l1', 'l2_l3_l1', 'l2_budget', 'flat', 'layered')
    main_modes = [m for m in ablation_order if m in modes]
    ext_modes = [m for m in modes if m not in main_modes]

    if main_modes:
        lines.extend(['', '## 主实验：共享 L2 检索的分层消融', ''] + _render_table(main_modes))
    if ext_modes:
        lines.extend(['', '## 外部端到端对照基线（Native Mem0 / Pure Raw RAG）', ''] + _render_table(ext_modes))
    if not main_modes and not ext_modes:
        lines.extend(['', '## 总体对比', ''] + _render_table(modes))

    ordered_modes = main_modes + ext_modes
    lines.extend(['', '## 按题型拆解', ''])
    header = '| 题型 | 题数 | ' + ' | '.join(f'`{m}`' for m in ordered_modes) + ' |'
    sep = '|---|---:|' + '---:|' * len(ordered_modes)
    lines.extend([header, sep])
    for kind in sorted({r['kind'] for r in rows}):
        grp = [r for r in rows if r['kind'] == kind]
        cols = [f'{sum(r.get(m, False) for r in grp)}/{sum(m in r for r in grp)}' for m in ordered_modes]
        lines.append(f'| {kind} | {len(grp)} | ' + ' | '.join(cols) + ' |')

    # Pairwise ablation diffs
    pairs = [
        ('l2_only', 'l2_l3', '单独加 L3（关系型当前事实）相对 L2'),
        ('l2_only', 'l2_l1', '单独加 L1（原文溯源）相对 L2'),
        ('l1_raw_rag_budget', 'l2_l3_l1', '完整三层相对等字数纯原文 RAG'),
        ('l1_raw_rag_top10', 'l2_l3_l1', '完整三层相对不限字数纯原文 Top-10 RAG'),
        ('l2_budget', 'l2_l3_l1', '完整三层相对等字数扁平 L2'),
        ('native_mem0', 'l2_l3_l1', '完整三层相对原生 Mem0'),
    ]
    diff_lines = []
    for base_m, target_m, desc in pairs:
        if base_m in modes and target_m in modes:
            gained = [r['qid'] for r in rows if base_m in r and target_m in r and (not r[base_m]) and r[target_m]]
            lost = [r['qid'] for r in rows if base_m in r and target_m in r and r[base_m] and (not r[target_m])]
            diff_lines.append(f'- **{desc}** (`{target_m}` vs `{base_m}`): +{len(gained)} {gained} / -{len(lost)} {lost}')
    if diff_lines:
        lines.extend(['', '## 消融净增益拆解', ''] + diff_lines)

    report = '\n'.join(lines) + '\n'
    (base / 'summary.md').write_text(report, encoding='utf8')
    print(report)
    return base / 'summary.md'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', nargs='?', default=None)
    parser.add_argument('--subdir', default='reader_v3')
    parser.add_argument('--judge-folder', default=None)
    args = parser.parse_args()
    idx = args.index or (DEST / 'latest.txt').read_text(encoding='utf8').strip()
    summarize(DEST / idx, subdir=args.subdir, judge_folder=args.judge_folder)


if __name__ == '__main__':
    main()
