"""Lightweight fingerprint-driven incremental benchmark pipeline.

History, question and reference hashes are separate dependencies. The reader
and judge can reuse identical responses even when an upstream stage rebuilds.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from dbca_memory.benchmark.inputs import histories, questions, native_search_key
from dbca_memory.benchmark.compare_mem0_layers import build_ablation
from dbca_memory.benchmark.layer_pilot import (
    CASES,
    SINGLE_SESSION_PROMPT,
    SINGLE_SESSION_SCHEMA,
    dump,
    extract_online,
)
from dbca_memory.benchmark.alignment import align
from dbca_memory.benchmark.llm_runner import (
    _atomic_write_json,
    _resolve_openai_url_and_key,
    api_cache_id,
    default_judge_model,
    default_model,
    concurrency_defaults,
    set_max_concurrency,
)
from dbca_memory.benchmark.mem0_judge import SHA as JUDGE_SCRIPT_SHA, judge_answers
from dbca_memory.benchmark.mem0_reader import SINGLE_QUESTION_PROMPT, run_reader
from dbca_memory.benchmark.summarize import summarize
from dbca_memory.paths import DEST, OUT, PACKAGE, RUN


def _sha(obj):
    raw = obj if isinstance(obj, str) else dump(obj)
    return hashlib.sha256(raw.encode('utf8')).hexdigest()


def _files_sha(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).name.encode('utf8'))
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def _answer_files(directory):
    try:
        manifest = json.loads((directory / 'manifest.json').read_bytes())
        files = [directory / f'{mode}.json' for mode in manifest['modes']]
        if files and all(set(json.loads(f.read_bytes())) == set(manifest['qids']) for f in files):
            return files
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return []


def _in_wsl():
    return os.name != 'nt'


def _run_in_wsl(module, args_list):
    """Execute a Qdrant/Mem0 module inside .venv-wsl when invoked from Windows."""
    repo_root = PACKAGE.parent
    if _in_wsl():
        cmd = [sys.executable, '-m', module, *args_list]
        subprocess.run(cmd, cwd=repo_root, check=True)
        return
    # Keep credentials out of process arguments and CalledProcessError logs.
    env = dict(os.environ, DBCA_RUN=RUN)
    names = ['DBCA_RUN', 'DBCA_QWEN', 'DBCA_LLM_CONCURRENCY', 'CLOUD_LLM_BASE_URL', 'OPENAI_BASE_URL',
             'CLOUD_LLM_MODEL', 'CLOUD_LLM_API_KEY', 'GEMINI_API_KEY', 'OPENAI_API_KEY']
    forward = [key for key in names if env.get(key)]
    if env.get('LOCALAPPDATA'):
        forward.append('LOCALAPPDATA/p')
    if env.get('DBCA_GLOBAL_CACHE_DIR'):
        forward.append('DBCA_GLOBAL_CACHE_DIR/p')
    env['WSLENV'] = ':'.join(filter(None, [env.get('WSLENV'), *forward]))
    cmd = ['wsl.exe', '-e', '.venv-wsl/bin/python', '-m', module, *args_list]
    subprocess.run(cmd, cwd=repo_root, check=True, env=env)


def run_pipeline(
    *,
    cases=None,
    backend=None,
    extract_model=None,
    reader_model=None,
    judge_backend=None,
    judge_model=None,
    reasoning_effort='low',
    workers=None,
    reader_workers=None,
    judge_workers=None,
    max_llm_concurrency=None,
    l3_policy='causal',
    top_k=10,
    pool_k=40,
    threshold=0.1,
    pool_threshold=None,
    limit=4600,
    raw_char_limit=750,
    direct_l3_limit=4,
    modes=None,
    reader_prompt_file=None,
    with_native=False,
    native_workers=None,
    with_raw_rag=False,
    raw_granularity='turn_pair',
    scores_only=False,
):
    backend = backend or ('openai' if os.environ.get('DBCA_QWEN') == '1' else 'agy')
    if with_native and backend not in ('agy', 'acp', 'openai'):
        raise ValueError('Native Mem0 supports --backend agy, acp or openai')
    if RUN in ('medium7', 'low30'):
        raise RuntimeError(
            f'Refusing to run incremental pipeline directly inside legacy directory {RUN!r}. '
            f'Use an isolated DBCA_RUN (e.g. {RUN}_causal).'
        )
    extract_default, native_default, limit_default = concurrency_defaults(backend)
    extract_workers = workers if workers is not None else extract_default
    native_workers = native_workers if native_workers is not None else native_default
    if max_llm_concurrency is None:
        max_llm_concurrency = limit_default
    set_max_concurrency(max_llm_concurrency)
    OUT.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)

    selected = list(cases) if cases else list(CASES)
    ext_mdl = extract_model or default_model(backend)
    rdr_mdl = reader_model or ext_mdl
    jdg_backend = judge_backend or backend
    jdg_mdl = judge_model or default_judge_model(jdg_backend)
    pool_thr = threshold if pool_threshold is None else pool_threshold
    rdr_tpl = Path(reader_prompt_file).read_text(encoding='utf8') if reader_prompt_file else SINGLE_QUESTION_PROMPT

    requested = selected.copy()
    source_fp = histories(selected)
    question_fp = questions(selected)
    endpoint = api_cache_id(_resolve_openai_url_and_key(None, None)[0]) if backend == 'openai' else ''
    state_path = OUT / 'pipeline_state.json'
    state = json.loads(state_path.read_text(encoding='utf8')) if state_path.exists() else {}
    telemetry = []

    def _record(stage, status, wall_s, llm_metrics=None, detail=''):
        entry = {
            'stage': stage,
            'status': status,
            'wall_s': round(wall_s, 3),
            'detail': detail,
        }
        if llm_metrics:
            entry['llm'] = llm_metrics
        telemetry.append(entry)

    # ---------------- Stage 1: Causal L2 + L3 Extraction ----------------
    s1_fp = _sha({
        'cases': sorted(selected),
        'source': source_fp, 'endpoint': endpoint,
        'prompt': SINGLE_SESSION_PROMPT,
        'schema': SINGLE_SESSION_SCHEMA,
        'backend': backend,
        'model': ext_mdl,
        'effort': reasoning_effort if backend in ('codex', 'agy', 'acp') else '',
    })
    l2_files = [OUT / f'{q}.json' for q in selected]
    l3_files = [OUT / f'{q}.claims.json' for q in selected]
    t0 = time.perf_counter()
    if (state.get('s1_fp') == s1_fp and all(p.exists() for p in l2_files + l3_files)
            and state.get('s1_outputs') == _files_sha(l2_files + l3_files)):
        _record('1_extract_l2_l3', 'REUSED', time.perf_counter() - t0, detail=f'fp={s1_fp[:10]}')
    else:
        _, m1 = extract_online(
            cases=selected, backend=backend, model=ext_mdl,
            reasoning_effort=reasoning_effort, workers=extract_workers,
            max_llm_concurrency=max_llm_concurrency,
        )
        incomplete = {entry['qid'] for entry in m1.get('unresolved', [])}
        if incomplete:
            state.pop('s1_fp', None)
            selected = [q for q in selected if q not in incomplete]
            if not selected:
                raise RuntimeError('No complete histories. See extract_l2_l3_failures.json')
            source_fp = histories(selected)
            l2_files = [OUT / f'{q}.json' for q in selected]
            l3_files = [OUT / f'{q}.claims.json' for q in selected]
        else:
            state['s1_fp'] = s1_fp
            state['s1_outputs'] = _files_sha(l2_files + l3_files)
        _atomic_write_json(state_path, state)
        _record('1_extract_l2_l3', 'EXECUTED', time.perf_counter() - t0, llm_metrics=m1, detail=f'fp={s1_fp[:10]}')

    # ---------------- Stage 2: Lexical Turn Alignment (memory_v2.sqlite3) ----------------
    l2_content_fp = _files_sha(l2_files)
    s2_fp = _sha({'source': source_fp, 'l2_content_fp': l2_content_fp, 'cases': sorted(selected)})
    v2_db_path = OUT / 'memory_v2.sqlite3'
    t0 = time.perf_counter()
    if state.get('s2_fp') == s2_fp and v2_db_path.exists():
        _record('2_align_l2', 'REUSED', time.perf_counter() - t0, detail=f'fp={s2_fp[:10]}')
    else:
        align(selected)
        state['s2_fp'] = s2_fp
        _atomic_write_json(state_path, state)
        _record('2_align_l2', 'EXECUTED', time.perf_counter() - t0, detail=f'fp={s2_fp[:10]}')

    # ---------------- Stage 3 & 5a: Vector Store + Hybrid Retrieval ----------------
    from dbca_memory.retrieval.sqlite_index import index_paths
    index_file, ret_index_dir, _ = index_paths(selected, top_k, pool_k, threshold, pool_thr)
    vec_existed = index_file.is_file()
    vec_fp, ret_fp = index_file.stem, ret_index_dir.name
    ret_existed = vec_existed and (ret_index_dir / 'retrieval.json').exists()

    t0 = time.perf_counter()
    if vec_existed and ret_existed:
        (DEST / 'latest.txt').write_text(ret_index_dir.name, encoding='utf8')
        _record('3_vector_index', 'REUSED', 0.0, detail=index_file.name)
        _record('5a_retrieve_l2', 'REUSED', time.perf_counter() - t0, detail=ret_index_dir.name)
    else:
        _run_in_wsl('dbca_memory.retrieval.sqlite_index', [
            '--cases', *selected,
            '--top-k', str(top_k),
            '--pool-k', str(pool_k),
            '--threshold', str(threshold),
            '--pool-threshold', str(pool_thr),
        ])
        elapsed_wsl = time.perf_counter() - t0
        _record('3_vector_index', 'REUSED' if vec_existed else 'EXECUTED',
                0.0 if vec_existed else elapsed_wsl, detail=index_file.name)
        _record('5a_retrieve_l2', 'REUSED' if ret_existed else 'EXECUTED',
                elapsed_wsl if vec_existed else 0.0, detail=ret_index_dir.name)

    # ---------------- Stage 4: SQLite Layered Memory Management (L1+L2+L3) ----------------
    claims_fp = _files_sha(l3_files) if all(p.exists() for p in l3_files) else 'no_causal_claims'
    l3_fp = _sha({'order': 'observed_at,ordinal', 'alignment': s2_fp, 'vec_fp': vec_fp, 'claims_fp': claims_fp, 'l3_policy': l3_policy})
    rel_cache_path = DEST / f'relations-{l3_fp[:12]}.sqlite3'

    # ---------------- Stage 5b: Context Assembly ----------------
    asm_fp = _sha({
        'direct_l3_order': 'score_evidence_newest_v2',
        'ret_fp': ret_fp,
        'results': _files_sha([ret_index_dir / 'retrieval.json']),
        'l3_fp': l3_fp,
        'top_k': top_k,
        'limit': limit,
        'raw_char_limit': raw_char_limit,
        'direct_l3_limit': direct_l3_limit,
    })
    ablation_dir_name = f'{ret_index_dir.name}-ablation-{asm_fp[:8]}'
    ablation_dir = DEST / ablation_dir_name

    t0 = time.perf_counter()
    rel_existed = rel_cache_path.exists()
    asm_existed = all((ablation_dir / f).is_file() for f in ('ablation_inputs.json', 'relations.sqlite3'))
    if rel_existed and asm_existed:
        _record('4_sqlite_layers', 'REUSED', 0.0, detail=f'{rel_cache_path.name} (policy={l3_policy})')
        _record('5b_context_assemble', 'REUSED', time.perf_counter() - t0, detail=ablation_dir_name)
    else:
        build_ablation(
            ret_index_dir.name,
            output_name=ablation_dir_name,
            l3_policy=l3_policy,
            relations_path=rel_cache_path if rel_existed else None,
            top_k=top_k,
            limit=limit,
            raw_char_limit=raw_char_limit,
            direct_l3_limit=direct_l3_limit,
            cases=selected,
        )
        if not rel_existed and (ablation_dir / 'relations.sqlite3').exists():
            import shutil
            shutil.copyfile(ablation_dir / 'relations.sqlite3', rel_cache_path)
        dt = time.perf_counter() - t0
        _record('4_sqlite_layers', 'REUSED' if rel_existed else 'EXECUTED',
                0.0 if rel_existed else dt, detail=f'{rel_cache_path.name} (policy={l3_policy})')
        _record('5b_context_assemble', 'EXECUTED', dt if rel_existed else 0.0, detail=ablation_dir_name)

    # ---------------- Stage 5c: Optional External End-to-End Baselines ----------------
    native_file = None
    extra_files = []
    ext_fps = {}

    if with_native:
        t0 = time.perf_counter()
        nat_search_fp = native_search_key(selected, top_k, threshold, limit, reasoning_effort, endpoint)
        from dbca_memory.benchmark.llm_runner import sanitize_tag
        nat_dir = OUT / f'native_mem0_pure_{sanitize_tag(backend)}_{sanitize_tag(ext_mdl)}'
        nat_versioned = nat_dir / f'native_inputs_{nat_search_fp}.json'
        if (nat_versioned.exists() and not json.loads(nat_versioned.read_bytes())
                .get('stage_metrics', {}).get('unresolved')):
            native_file = nat_versioned
            _record('5c_native_mem0', 'REUSED', time.perf_counter() - t0, detail=nat_versioned.name)
        else:
            _run_in_wsl('dbca_memory.benchmark.native_mem0_eval', [
                '--cases', *selected,
                '--backend', backend,
                '--model', ext_mdl,
                '--reasoning-effort', reasoning_effort,
                '--workers', str(native_workers),
                '--max-llm-concurrency', str(max_llm_concurrency),
                '--top-k', str(top_k),
                '--threshold', str(threshold),
                '--limit', str(limit),
            ])
            native_file = nat_versioned
            nat_data = json.loads(native_file.read_text(encoding='utf8'))
            _record('5c_native_mem0', 'EXECUTED', time.perf_counter() - t0,
                    llm_metrics=nat_data.get('stage_metrics'), detail=native_file.name)
        ext_fps['native_mem0'] = _files_sha([native_file])

    if with_raw_rag:
        t0 = time.perf_counter()
        raw_dir = OUT / f'l1_raw_rag_{raw_granularity}'
        raw_b = raw_dir / 'raw_rag_budget_inputs.json'
        raw_t = raw_dir / 'raw_rag_top10_inputs.json'
        need_raw = True
        if raw_b.exists() and raw_t.exists():
            rb_meta = json.loads(raw_b.read_text(encoding='utf8'))
            if (rb_meta.get('ablation_index') == ablation_dir_name
                    and rb_meta.get('threshold') == threshold
                    and rb_meta.get('top_k') == max(30, top_k)):
                need_raw = False
        if not need_raw:
            _record('5d_raw_rag', 'REUSED', time.perf_counter() - t0, detail=raw_dir.name)
        else:
            _run_in_wsl('dbca_memory.benchmark.raw_rag_eval', [
                '--cases', *selected,
                '--ablation-index', ablation_dir_name,
                '--granularity', raw_granularity,
                '--top-k', str(max(30, top_k)),
                '--threshold', str(threshold),
            ])
            _record('5d_raw_rag', 'EXECUTED', time.perf_counter() - t0, detail=raw_dir.name)
        extra_files.extend([raw_b, raw_t])
        ext_fps['raw_rag'] = _files_sha([raw_b, raw_t])

    # ---------------- Stage 6: Reader ----------------
    rdr_fp = _sha({
        'asm_fp': asm_fp, 'endpoint': endpoint,
        'inputs': _files_sha([ablation_dir / 'ablation_inputs.json']),
        'ext_fps': ext_fps,
        'prompt': rdr_tpl,
        'backend': backend,
        'model': rdr_mdl,
        'effort': reasoning_effort if backend in ('codex', 'agy', 'acp') else '',
        'modes': sorted(modes) if modes else 'ALL',
    })
    reader_subdir = f'reader_{rdr_fp[:10]}'
    reader_dir = ablation_dir / reader_subdir
    t0 = time.perf_counter()
    if _answer_files(reader_dir):
        _record('6_reader', 'REUSED', time.perf_counter() - t0, detail=reader_subdir)
    else:
        _, m6 = run_reader(
            ablation_dir_name,
            modes=modes,
            cases=selected,
            backend=backend,
            model=rdr_mdl,
            reasoning_effort=reasoning_effort,
            workers=reader_workers if reader_workers is not None else workers,
            max_llm_concurrency=max_llm_concurrency,
            prompt_template=rdr_tpl,
            native_file=native_file,
            extra_files=extra_files,
            out_subdir=reader_subdir,
        )
        _record('6_reader', 'EXECUTED', time.perf_counter() - t0, llm_metrics=m6, detail=reader_subdir)

    # ---------------- Stage 7: Judge + Summarize ----------------
    from dbca_memory.benchmark.llm_runner import sanitize_tag
    judge_tag = f'judge_{sanitize_tag(jdg_backend)}_{sanitize_tag(jdg_mdl)}'
    scores_path = reader_dir / judge_tag / 'scores.json'
    t0 = time.perf_counter()
    manifest = json.loads((reader_dir / 'manifest.json').read_bytes())
    answers = [reader_dir / f'{mode}.json' for mode in manifest['modes']]
    judge_fp = _sha([JUDGE_SCRIPT_SHA, questions(selected, references=True),
                     _files_sha(answers), jdg_backend, jdg_mdl, reasoning_effort,
                     api_cache_id(_resolve_openai_url_and_key(None, None)[0]) if jdg_backend == 'openai' else ''])
    judge_key = f'j_fp_{reader_subdir}_{judge_tag}'
    if scores_path.exists() and state.get(judge_key) == [judge_fp, _files_sha([scores_path])]:
        _record('7_judge', 'REUSED', time.perf_counter() - t0, detail=f'{judge_tag}')
    else:
        _, m7 = judge_answers(
            ablation_dir_name,
            subdir=reader_subdir,
            modes=modes,
            cases=selected,
            backend=jdg_backend,
            model=jdg_mdl,
            reasoning_effort=reasoning_effort,
            workers=judge_workers if judge_workers is not None else workers,
            max_llm_concurrency=max_llm_concurrency,
        )
        if m7.get('unresolved'):
            state.pop(judge_key, None)
        else:
            state[judge_key] = [judge_fp, _files_sha([scores_path])]
        _atomic_write_json(state_path, state)
        _record('7_judge', 'EXECUTED', time.perf_counter() - t0, llm_metrics=m7, detail=judge_tag)

    summary_md = None if scores_only else summarize(
        ablation_dir, subdir=reader_subdir, judge_folder=judge_tag)
    scores = json.loads(scores_path.read_bytes())
    scored = {(row['group'], row['question_id']) for row in scores}
    missing = {mode: [q for q in requested if (mode, q) not in scored] for mode in manifest['modes']}
    report = {
        'requested_cases': requested,
        'missing_by_mode': missing,
        'complete': not any(missing.values()),
        'run': RUN,
        'cases': selected,
        'ablation_dir': str(ablation_dir),
        'reader_subdir': reader_subdir,
        'judge_folder': judge_tag,
        'summary_md': str(summary_md) if summary_md else None,
        'scores': str(scores_path),
        'stages': telemetry,
    }
    (DEST / 'latest_ablation.txt').write_text(ablation_dir_name, encoding='utf8')
    report_path = reader_dir / 'pipeline_report.json'
    _atomic_write_json(report_path, report)

    print('\n=== Incremental Pipeline Execution Telemetry ===')
    for st in telemetry:
        llm = st.get('llm')
        llm_str = ''
        if llm:
            llm_str = (
                f" | reqs={llm['total_requests']} api={llm['actual_llm_calls']} "
                f"hit={100*llm['cache_hit_rate']:.1f}% fail={100*llm['failure_rate']:.1f}% "
                f"tput={llm['effective_req_per_s']:.2f}/s"
            )
        print(f"  {st['stage']:22s}: {st['status']:8s} ({st['wall_s']:6.2f}s) {st['detail']}{llm_str}")
    print(f'Report -> {report_path}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='*', default=None)
    parser.add_argument('--backend', choices=('codex', 'agy', 'acp', 'gemini', 'openai'), default=None)
    parser.add_argument('--extract-model', default=None)
    parser.add_argument('--reader-model', default=None)
    parser.add_argument('--judge-backend', choices=('codex', 'agy', 'acp', 'gemini', 'openai'), default=None)
    parser.add_argument('--judge-model', default=None)
    parser.add_argument('--reasoning-effort', default='low')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--reader-workers', type=int, help='Override --workers for answering')
    parser.add_argument('--judge-workers', type=int, help='Override --workers for grading')
    parser.add_argument('--max-llm-concurrency', type=int)
    parser.add_argument('--l3-policy', choices=('causal', 'single_only', 'none'),
                        default='causal')
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--pool-k', type=int, default=40)
    parser.add_argument('--threshold', type=float, default=0.1)
    parser.add_argument('--pool-threshold', type=float, default=None)
    parser.add_argument('--limit', type=int, default=4600)
    parser.add_argument('--raw-char-limit', type=int, default=750)
    parser.add_argument('--direct-l3-limit', type=int, default=4)
    parser.add_argument('--modes', nargs='*', default=None)
    parser.add_argument('--reader-prompt-file', default=None)
    parser.add_argument('--scores-only', action='store_true', help='Save individual verdicts without accuracy summaries')
    parser.add_argument('--with-native', action='store_true')
    parser.add_argument('--native-workers', type=int)
    parser.add_argument('--with-raw-rag', action='store_true')
    parser.add_argument('--raw-granularity', choices=('turn_pair', 'message'), default='turn_pair')
    args = parser.parse_args()
    run_pipeline(
        cases=args.cases,
        backend=args.backend,
        extract_model=args.extract_model,
        reader_model=args.reader_model,
        judge_backend=args.judge_backend,
        judge_model=args.judge_model,
        reasoning_effort=args.reasoning_effort,
        workers=args.workers,
        reader_workers=args.reader_workers,
        judge_workers=args.judge_workers,
        max_llm_concurrency=args.max_llm_concurrency,
        l3_policy=args.l3_policy,
        top_k=args.top_k,
        pool_k=args.pool_k,
        threshold=args.threshold,
        pool_threshold=args.pool_threshold,
        limit=args.limit,
        raw_char_limit=args.raw_char_limit,
        direct_l3_limit=args.direct_l3_limit,
        modes=args.modes,
        reader_prompt_file=args.reader_prompt_file,
        scores_only=args.scores_only,
        with_native=args.with_native,
        native_workers=args.native_workers,
        with_raw_rag=args.with_raw_rag,
        raw_granularity=args.raw_granularity,
    )


if __name__ == '__main__':
    main()
