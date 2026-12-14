"""Score independent per-question answers with official LongMemEval judge templates."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sqlite3
from urllib.request import urlopen

from dbca_memory.benchmark.layer_pilot import OUT, ROOT
from dbca_memory.benchmark.llm_runner import (
    default_judge_model,
    format_stage_metrics,
    run_cached,
    sanitize_tag,
    set_max_concurrency,
    downstream_workers,
    concurrency_defaults,
    track_stage,
)

URL = 'https://raw.githubusercontent.com/xiaowu0162/LongMemEval/main/src/evaluation/evaluate_qa.py'
SHA = 'ecce9c4c79dc89d99534ac17b383a5cbb5b9f0c69ee98adaf0684742e3d95251'


def find_official_script(target_path):
    """Reuse an already-verified official.py in the workspace if present, else download."""
    if target_path.exists():
        return target_path
    for existing in ROOT.rglob('official.py'):
        if hashlib.sha256(existing.read_bytes()).hexdigest() == SHA:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(existing.read_bytes())
            return target_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(URL, timeout=30) as response:
        target_path.write_bytes(response.read())
    return target_path


def templates(path):
    path = find_official_script(Path(path))
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError('Official script changed; review before updating SHA')
    # Only read literal template strings, never execute downloaded code.
    ordered = [
        node.value.value for node in sorted(
            (n for n in ast.walk(ast.parse(raw)) if isinstance(n, ast.Assign)
             and getattr(n.targets[0], 'id', '') == 'template'), key=lambda n: n.lineno)
    ]
    basic, time_t, update, preference, abstain = ordered
    return dict(zip(
        ('single-session-user', 'single-session-assistant', 'multi-session',
         'temporal-reasoning', 'knowledge-update', 'single-session-preference', 'abs'),
        (basic, basic, basic, time_t, update, preference, abstain),
    ))


def _parse_yes_no(text):
    clean = text.strip().lower()
    if clean in ('yes', 'no'):
        return clean
    first = clean.split()[0].strip('.,!?:;"\'') if clean else ''
    if first in ('yes', 'no'):
        return first
    raise ValueError(f'Judge output is not yes/no: {text!r}')


def judge_answers(
    index_name,
    *,
    subdir='reader_v3',
    modes=None,
    cases=None,
    backend='codex',
    model=None,
    base_url=None,
    api_key_env=None,
    reasoning_effort='low',
    workers=None,
    max_llm_concurrency=None,
    dry_run=False,
    force=False,
):
    if workers is None:
        workers = downstream_workers(backend, 'judge')
    set_max_concurrency(concurrency_defaults(backend)[2] if max_llm_concurrency is None else max_llm_concurrency)
    model = model or default_judge_model(backend)
    base = OUT / 'shared_mem0' / index_name / subdir
    if not base.is_dir():
        raise FileNotFoundError(f'Missing reader directory: {base}')

    manifest_path = base / 'manifest.json'
    if manifest_path.exists():
        mf = json.loads(manifest_path.read_text(encoding='utf8'))
        if mf.get('backend') == backend and mf.get('model') == model:
            print(
                f'[WARN] Self-judging detected: judge ({backend}/{model}) matches reader model. '
                f'Prefer an independent stronger judge model (default: {default_judge_model(backend)}).',
                flush=True,
            )

    tag = f'judge_{sanitize_tag(backend)}_{sanitize_tag(model)}'
    folder = base / tag
    folder.mkdir(parents=True, exist_ok=True)
    prompts = templates(base / 'official.py')

    db = sqlite3.connect((ROOT / 'evaluation.sqlite3').as_uri() + '?mode=ro', uri=True)
    jobs = []

    selected_modes = list(modes) if modes else json.loads(manifest_path.read_bytes())['modes']
    for mode in selected_modes:
        ans_path = base / f'{mode}.json'
        if not ans_path.exists():
            raise FileNotFoundError(f'Missing answers file for mode {mode}: {ans_path}')
        answers = json.loads(ans_path.read_text(encoding='utf8'))
        for qid, rec in answers.items():
            if cases and qid not in cases:
                continue
            kind, q, a = db.execute('SELECT kind,question,answer FROM cases WHERE qid=?', (qid,)).fetchone()
            if rec.get('question') and rec['question'] != q:
                raise ValueError(f'Question mismatch for {qid}')
            tpl = prompts['abs' if '_abs' in qid else kind]
            jobs.append((mode, qid, tpl.format(q, json.loads(a), rec['answer'])))
    db.close()

    def _exec(job):
        mode, qid, prompt = job
        rec = run_cached(
            prompt,
            cache_dir=folder / 'cache',
            prefix=f'{mode}-{qid}',
            backend=backend,
            model=model,
            base_url=base_url,
            api_key_env=api_key_env,
            reasoning_effort=reasoning_effort,
            dry_run=dry_run,
            force=force,
            timeout=150,
            validate=_parse_yes_no,
        )
        if dry_run:
            return dict(group=mode, question_id=qid, label=None, key=rec['key'], cached=rec['cached'])
        vote = _parse_yes_no(rec['text'])
        print(f'[judge:{mode}] {qid} -> {vote}', flush=True)
        return dict(group=mode, question_id=qid, label=(vote == 'yes'), key=rec['key'],
                    backend=backend, model=model)

    with track_stage('judge') as stage_stats:
        with ThreadPoolExecutor(max_workers=1 if dry_run else workers) as pool:
            rows = list(pool.map(_exec, jobs))

    if dry_run:
        cached_n = sum(1 for r in rows if r['cached'])
        print(f'[DRY-RUN] Judge {backend}/{model}: {len(rows)} jobs (cached={cached_n}) -> {folder}')
        return folder, stage_stats

    print(format_stage_metrics(stage_stats), flush=True)
    (folder / 'scores.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf8')
    (folder / 'judge_metrics.json').write_text(json.dumps(stage_stats, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'\nJudge summary ({backend}/{model}) -> {folder / "scores.json"}:')
    for mode in selected_modes:
        mode_rows = [r for r in rows if r['group'] == mode]
        if mode_rows:
            correct = sum(r['label'] for r in mode_rows)
            print(f'  {mode:16s}: {correct}/{len(mode_rows)} ({100.0 * correct / len(mode_rows):.1f}%)')
    return folder, stage_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', nargs='?', default=None)
    parser.add_argument('--subdir', default='reader_v3')
    parser.add_argument('--modes', nargs='*', default=None)
    parser.add_argument('--cases', nargs='*', default=None)
    parser.add_argument('--backend', choices=('codex', 'agy', 'acp', 'gemini', 'openai'), default='codex')
    parser.add_argument('--model', default=None)
    parser.add_argument('--base-url', default=None)
    parser.add_argument('--api-key-env', default=None)
    parser.add_argument('--reasoning-effort', default='low')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--max-llm-concurrency', type=int, default=None)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    index = args.index or (OUT / 'shared_mem0' / 'latest.txt').read_text(encoding='utf8').strip()
    judge_answers(
        index,
        subdir=args.subdir,
        modes=args.modes,
        cases=args.cases,
        backend=args.backend,
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        reasoning_effort=args.reasoning_effort,
        workers=args.workers,
        max_llm_concurrency=args.max_llm_concurrency,
        dry_run=args.dry_run,
        force=args.force,
    )


if __name__ == '__main__':
    main()
