"""Unified cached LLM runner with global content-addressed cache, singleflight dedup,
global concurrency limiting, exponential backoff retries, and stage-level telemetry.
"""
from contextlib import contextmanager
from concurrent.futures import Future, ThreadPoolExecutor
from queue import SimpleQueue
import atexit
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import threading
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GLOBAL_CACHE = REPO_ROOT / 'runtime' / 'longmemeval' / '_llm_cache'

_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT = {}  # full_hash -> Future shared by concurrent callers
_QUOTA_STOP = threading.Event()
_STAGE_STOP = threading.Event()


class QuotaExhausted(RuntimeError):
    """A provider explicitly reported an exhausted budget. Resume in a new stage."""


def is_exhausted(exc):
    if isinstance(exc, QuotaExhausted):
        return True
    msg = f"{getattr(exc, 'code', '')} {exc}".lower()
    if any(x in msg for x in ('insufficient_quota', 'insufficient balance', 'insufficient_balance',
                              'billing_hard_limit', 'credit balance is too low', '余额不足', '额度已用完')):
        return True
    if ('quota' in msg or 'limit' in msg) and any(x in msg for x in ('per day', 'perday', 'per_day', 'daily', 'monthly')):
        return True
    if any(x in msg for x in ('per minute', 'per_minute', 'perminute', 'per second', 'rate limit')):
        return False
    return any(x in msg for x in ('quota exhausted', 'quota_exhausted', 'exhausted your quota',
                                  'daily limit reached', 'daily quota exceeded', 'out of credits',
                                  'exceeded your current quota', 'quota has been exhausted'))


def check_quota():
    if _STAGE_STOP.is_set():
        raise RuntimeError('Stage stopped after a global failure')
    if _QUOTA_STOP.is_set():
        raise QuotaExhausted('Quota exhausted. Completed responses are cached. Resume after reset.')


def stop_for_quota(exc):
    if is_exhausted(exc):
        _QUOTA_STOP.set()
        raise QuotaExhausted('Quota exhausted. Resume the same run after reset.') from exc


_LIMITER_LOCK = threading.Lock()
_MAX_CONCURRENCY = int(os.environ.get('DBCA_LLM_CONCURRENCY', '8'))
_SEMAPHORE = threading.BoundedSemaphore(_MAX_CONCURRENCY)

_STATS_LOCK = threading.Lock()
_STATS = {
    'total_requests': 0,
    'global_cache_hits': 0,
    'local_cache_hits': 0,
    'inflight_dedup_hits': 0,
    'actual_llm_calls': 0,
    'attempts': 0,
    'retries': 0,
    'failures': 0,
    'llm_latency_sum_s': 0.0,
}


def concurrency_defaults(backend):
    """Return extraction workers, native users and process-wide request limit."""
    qwen = backend == 'openai' and os.environ.get('DBCA_QWEN') == '1'
    workers, native = (32, 16) if qwen else (8, 2)
    return workers, native, int(os.environ.get('DBCA_LLM_CONCURRENCY', workers))


def downstream_workers(backend, stage):
    if backend == 'openai' and os.environ.get('DBCA_QWEN') == '1':
        return {'reader': 16, 'judge': 32}[stage]
    return 8


def set_max_concurrency(n):
    """Set process-wide upper bound on simultaneous in-flight external LLM calls."""
    global _MAX_CONCURRENCY, _SEMAPHORE
    n = max(1, int(n))
    with _LIMITER_LOCK:
        if _MAX_CONCURRENCY == n:
            return n
        _MAX_CONCURRENCY = n
        _SEMAPHORE = threading.BoundedSemaphore(n)
    return n


def get_max_concurrency():
    return _MAX_CONCURRENCY


def _get_semaphore():
    with _LIMITER_LOCK:
        return _SEMAPHORE


@contextmanager
def _quota_guard():
    check_quota()
    try:
        yield
    except Exception as exc:
        # Signal queued workers before releasing the concurrency slot.
        stop_for_quota(exc)
        raise


def _bump(field, delta=1):
    with _STATS_LOCK:
        _STATS[field] = _STATS.get(field, 0) + delta


def snapshot_stats():
    with _STATS_LOCK:
        return dict(_STATS)


@contextmanager
def track_stage(stage_name):
    """Capture wall time, LLM calls, cache hit rate, failure rate, and throughput for a stage."""
    _QUOTA_STOP.clear()
    _STAGE_STOP.clear()
    before = snapshot_stats()
    t0 = time.perf_counter()
    report = {'stage': stage_name}
    try:
        yield report
    finally:
        wall_s = max(1e-6, time.perf_counter() - t0)
        after = snapshot_stats()
        diff = {k: after[k] - before[k] for k in before}
        total = diff['total_requests']
        cache_hits = diff['global_cache_hits'] + diff['local_cache_hits'] + diff['inflight_dedup_hits']
        actual = diff['actual_llm_calls']
        failures = diff['failures']
        attempts = diff['attempts']
        report.update({
            'wall_s': round(wall_s, 3),
            'max_concurrency': get_max_concurrency(),
            'total_requests': total,
            'cache_hits': cache_hits,
            'global_cache_hits': diff['global_cache_hits'],
            'local_cache_hits': diff['local_cache_hits'],
            'inflight_dedup_hits': diff['inflight_dedup_hits'],
            'actual_llm_calls': actual,
            'attempts': attempts,
            'retries': diff['retries'],
            'failures': failures,
            'cache_hit_rate': round(cache_hits / total, 4) if total else 0.0,
            'failure_rate': round(failures / (failures + actual), 4) if failures + actual else 0.0,
            'effective_req_per_s': round(total / wall_s, 3) if total else 0.0,
            'actual_calls_per_s': round(actual / wall_s, 3) if actual else 0.0,
            'avg_llm_latency_s': round(diff['llm_latency_sum_s'] / actual, 3) if actual else 0.0,
        })


def format_stage_metrics(m):
    return (
        f"[{m.get('stage', 'stage')}] wall={m.get('wall_s', 0):.2f}s | "
        f"reqs={m.get('total_requests', 0)} | api_calls={m.get('actual_llm_calls', 0)} | "
        f"cache_hits={m.get('cache_hits', 0)} ({100*m.get('cache_hit_rate', 0):.1f}%) | "
        f"retries={m.get('retries', 0)} | failures={m.get('failures', 0)} ({100*m.get('failure_rate', 0):.1f}%) | "
        f"throughput={m.get('effective_req_per_s', 0):.2f} req/s (api={m.get('actual_calls_per_s', 0):.2f}/s)"
    )


def global_cache_root():
    override = os.environ.get('DBCA_GLOBAL_CACHE_DIR')
    return Path(override) if override else DEFAULT_GLOBAL_CACHE


def load_dotenv(path=None):
    """Read simple KEY=VALUE lines from .env without shell expansion."""
    env_path = Path(path) if path else REPO_ROOT / '.env'
    values = {}
    if not env_path.is_file():
        return values
    for raw in env_path.read_text(encoding='utf8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def _env_or_dotenv(name, dotenv, default=''):
    return os.environ.get(name) or dotenv.get(name, default)


def sanitize_tag(text):
    return re.sub(r'[^a-zA-Z0-9._-]+', '_', text).strip('_') or 'default'


def default_model(backend):
    if backend == 'codex':
        return 'gpt-6-luna'
    if backend in ('agy', 'acp'):
        return 'gemini-4-hydrogen-low'
    if backend == 'gemini':
        return 'gemini-2.5-flash'
    if backend == 'openai':
        if os.environ.get('DBCA_QWEN') == '1':
            return 'qwen3.7-flash'
        dotenv = load_dotenv()
        return _env_or_dotenv('CLOUD_LLM_MODEL', dotenv, 'deepseek-chat')
    raise ValueError(f'Unknown backend: {backend}')


def default_judge_model(backend):
    """Stronger independent judge model default to reduce self-judging bias."""
    if backend == 'codex':
        return 'gpt-6.2-sol'
    if backend in ('agy', 'acp'):
        return 'gemini-4-neon-low'
    if backend == 'gemini':
        return 'gemini-2.5-pro'
    if backend == 'openai':
        if os.environ.get('DBCA_QWEN') == '1':
            return 'qwen3.8-flash'
        dotenv = load_dotenv()
        return _env_or_dotenv('CLOUD_JUDGE_MODEL', dotenv) or default_model(backend)
    raise ValueError(f'Unknown backend: {backend}')


def _extract_json(text):
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


def _matches(value, schema):
    """Validate the subset of JSON Schema used by the benchmark."""
    kind = schema.get('type')
    types = {'string': str, 'integer': int, 'boolean': bool, 'array': list, 'object': dict}
    if kind in types and type(value) is not types[kind]:
        return False
    if 'enum' in schema and value not in schema['enum']:
        return False
    if isinstance(value, list):
        return (len(value) >= schema.get('minItems', 0)
                and all(_matches(item, schema.get('items', {})) for item in value))
    if isinstance(value, dict):
        props = schema.get('properties', {})
        if not set(schema.get('required', ())).issubset(value):
            return False
        if schema.get('additionalProperties') is False and value.keys() - props.keys():
            return False
        return all(_matches(value[k], props[k]) for k in value.keys() & props.keys())
    return True


def _validate_record_payload(record, schema, validate=None):
    if not isinstance(record, dict):
        return False
    text = record.get('text')
    if not isinstance(text, str) or not text.strip():
        return False
    try:
        if validate:
            validate(text)
        return schema is None or (isinstance(record.get('parsed'), dict)
                                  and _matches(record['parsed'], schema))
    except (ValueError, TypeError):
        return False


def _atomic_write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    unique = f'{os.getpid()}_{threading.get_ident()}_{ random.randint(1000, 9999) }'
    tmp = path.with_name(f'.{path.name}.{unique}.tmp')
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


class ItemFailure(ValueError):
    """A malformed answer that cannot be used as a successful result."""


def run_stage_jobs(fn, jobs, workers, report, folder, describe, *, dry_run=False):
    """Retry isolated provider failures once at stage end, preserving input order."""
    if dry_run:
        return [fn(job) for job in jobs]
    pending = list(range(len(jobs)))
    results = {}
    failed = {}
    path = Path(folder) / (report['stage'] + '_failures.json')
    history = []

    def save():
        report['unresolved'] = list(failed.values())
        _atomic_write_json(path, {'history': history, 'unresolved': report['unresolved']})

    def execute(i):
        check_quota()
        return fn(jobs[i])

    streak = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for attempt in (1, 2):
            indices = iter(pending)
            completed = SimpleQueue()
            futures = {}

            def submit_next():
                i = next(indices, None)
                if i is not None:
                    future = pool.submit(execute, i)
                    futures[future] = i
                    future.add_done_callback(completed.put)

            for _ in range(min(workers, len(pending))):
                submit_next()
            try:
                while futures:
                    future = completed.get()
                    i = futures.pop(future)
                    try:
                        results[i] = future.result()
                    except Exception as exc:
                        status = getattr(exc, 'status_code', None)
                        code = getattr(exc, 'code', None)
                        if (is_exhausted(exc) or status in (401, 402, 403)
                                or isinstance(exc, _PermanentLLMError)):
                            raise
                        if not (isinstance(exc, (ItemFailure, _SchemaMismatch, json.JSONDecodeError))
                                or _is_transient_error(exc) or status in (400, 408, 413, 422, 429)):
                            raise
                        info = dict(describe(jobs[i]), attempt=attempt, error=type(exc).__name__,
                                    status=status, code=str(code)[:80] if code else None)
                        if hasattr(exc, 'session_ordinal'):
                            info['session'] = exc.session_ordinal
                        history.append(info)
                        failed[i] = info
                        save()
                        print(f"[{report['stage']}] failed {info}", flush=True)
                        streak += 1
                        if streak >= 10:
                            raise RuntimeError('10 consecutive job failures; see ' + str(path)) from exc
                    else:
                        streak = 0
                        failed.pop(i, None)
                    submit_next()
            except BaseException:
                _STAGE_STOP.set()
                for future in futures:
                    future.cancel()
                raise
            pending = sorted(failed)
            if not pending:
                break
    save()
    report['retry_jobs'] = sum(entry['attempt'] == 1 for entry in history)
    return [results[i] for i in sorted(results)]


def compute_cache_hash(
    *,
    backend,
    model,
    reasoning_effort,
    prompt,
    schema=None,
    base_url=None,
    temperature=0.0,
):
    """Identify an exact request, including endpoint and reasoning settings."""
    eff_v2 = reasoning_effort if backend in ('codex', 'agy', 'acp') else ''
    v2_payload = {
        'v': 2,
        'backend': backend,
        'model': model,
        'reasoning_effort': eff_v2,
        'base_url': (base_url or '') if backend == 'openai' else '',
        'temperature': temperature,
        'schema': schema,
        'prompt': prompt,
    }
    return hashlib.sha256(
        json.dumps(v2_payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf8')
    ).hexdigest()


def _global_cache_path(full_hash):
    root = global_cache_root()
    return root / full_hash[:2] / f'{full_hash}.json'


class _PermanentLLMError(RuntimeError):
    """Non-retryable configuration error (missing binary, missing API key, etc.)."""


class _SchemaMismatch(ValueError):
    pass


def _is_transient_error(exc):
    if is_exhausted(exc) or isinstance(exc, _PermanentLLMError):
        return False
    if isinstance(exc, subprocess.TimeoutExpired):
        return True
    if isinstance(exc, (json.JSONDecodeError, _SchemaMismatch)):
        return True
    msg = str(exc).lower()
    transient_markers = (
        '429', 'rate limit', 'rate_limit', 'per minute', 'perminute', 'timeout', 'timed out', 'no such host',
        'temporary', 'reset', 'eof', '500', '502', '503', '504',
        'connection', 'unavailable', 'overloaded', 'try again',
    )
    return any(m in msg for m in transient_markers)


def _call_codex(prompt, *, model, schema, workdir, log_path, timeout, reasoning_effort='low'):
    exe = shutil.which('codex.exe') or shutil.which('codex')
    if not exe:
        raise _PermanentLLMError('codex CLI not found on PATH')
    unique = f'{os.getpid()}_{threading.get_ident()}'
    pending = log_path.with_name(f'{log_path.stem}.{unique}.pending')
    cmd = [
        exe, 'exec', '--ephemeral', '--sandbox', 'read-only',
        '--model', model, '-c', f'model_reasoning_effort="{reasoning_effort}"',
        '-o', pending.name, '-',
    ]
    if schema is not None:
        schema_path = log_path.with_suffix('.schema')
        schema_path.write_text(json.dumps(schema, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
        cmd[-2:-2] = ['--output-schema', schema_path.name]
    try:
        with log_path.open('wb') as log:
            subprocess.run(
                cmd, cwd=workdir, input=prompt.encode('utf8'),
                stdout=subprocess.DEVNULL, stderr=log, check=True, timeout=timeout,
            )
        return pending.read_text(encoding='utf8').strip()
    finally:
        pending.unlink(missing_ok=True)


def _find_agy():
    exe = shutil.which('agy.exe') or shutil.which('agy')
    if exe:
        return exe
    local_app = os.environ.get('LOCALAPPDATA')
    if local_app:
        candidate = Path(local_app) / 'agy' / 'bin' / 'agy.exe'
        if candidate.is_file():
            return str(candidate)
    return None


def _schema_prompt(prompt, schema):
    full_prompt = prompt
    if schema is not None:
        full_prompt += (
            '\n\n请严格只输出符合以下 JSON Schema 的合法 JSON 对象，不要输出任何额外文字：\n'
            + json.dumps(schema, ensure_ascii=False, separators=(',', ':'))
        )
    return full_prompt


def _call_acp(prompt, *, model, schema, timeout, reasoning_effort):
    from dbca_memory.benchmark.acp_pool import pool
    exe = _find_agy()
    if not exe:
        raise _PermanentLLMError('AGY CLI not found')
    if not model.endswith('-' + reasoning_effort):
        raise _PermanentLLMError('ACP requires an explicit model ID matching the effort suffix')
    root = REPO_ROOT / 'runtime' / 'acp'
    root.mkdir(parents=True, exist_ok=True)
    text = pool.ask([exe, 'acp', '--disable-telemetry', '--sandbox'], root, model,
                    'Do not use tools. Answer only from the provided input.\n' +
                    _schema_prompt(prompt, schema), timeout)
    return text, None


def _call_agy(prompt, *, model, schema, workdir, log_path, timeout, reasoning_effort='low'):
    exe = _find_agy()
    if not exe:
        raise _PermanentLLMError(
            'Antigravity CLI (agy) not found. Install in PowerShell: irm https://antigravity.google/cli/install.ps1 | iex'
        )
    cmd = [
        exe,
        '--input-format', 'stream-json',
        '--output-format', 'stream-json',
        '--disable-slash-commands',
        '--effort', reasoning_effort,
    ]
    if model:
        cmd.extend(['--model', model])
    if schema is not None:
        schema_path = log_path.with_suffix('.schema.json')
        schema_path.write_text(json.dumps(schema, ensure_ascii=False, separators=(',', ':')), encoding='utf8')
        cmd.extend(['--json-schema', schema_path.name])
    payload = json.dumps({'event': 'user', 'message': {'content': prompt}}, ensure_ascii=False) + '\n'
    proc = subprocess.run(
        cmd, cwd=workdir, input=payload.encode('utf8'),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
    )
    log_path.write_bytes(proc.stderr)
    if proc.returncode != 0:
        err_msg = proc.stderr.decode('utf8', 'ignore')
        raise RuntimeError(f'agy CLI failed (exit {proc.returncode}): {err_msg[:400]}')
    result_event = None
    for line in proc.stdout.decode('utf8', 'ignore').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get('event') == 'result':
            result_event = ev.get('result') if isinstance(ev.get('result'), dict) else ev
        elif 'response' in ev and 'status' in ev:
            result_event = ev
    if not result_event:
        raise RuntimeError(f'No result event in agy output: {proc.stdout.decode("utf8", "ignore")[:400]}')
    if result_event.get('status') not in (None, 'SUCCESS'):
        raise RuntimeError(f'agy returned status={result_event.get("status")}: {result_event.get("error")}')
    if schema is not None and result_event.get('structured_output') is not None:
        return json.dumps(result_event['structured_output'], ensure_ascii=False), result_event.get('usage')
    return (result_event.get('response') or '').strip(), result_event.get('usage')


def _call_gemini(prompt, *, model, schema, workdir, log_path, timeout):
    exe = shutil.which('gemini.cmd') or shutil.which('gemini.exe') or shutil.which('gemini')
    if not exe:
        raise _PermanentLLMError('gemini CLI not found on PATH.')
    full_prompt = prompt
    if schema is not None:
        full_prompt += (
            '\n\n请严格只输出符合以下 JSON Schema 的纯 JSON 对象，不要包含 Markdown 代码块或额外解释：\n'
            + json.dumps(schema, ensure_ascii=False, separators=(',', ':'))
        )
    cmd = [exe, '-m', model, '-p', '']
    proc = subprocess.run(
        cmd, cwd=workdir, input=full_prompt.encode('utf8'),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
    )
    log_path.write_bytes(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f'gemini CLI failed (exit {proc.returncode}): {proc.stderr.decode("utf8", "ignore")[:400]}')
    return proc.stdout.decode('utf8').strip()


def api_options():
    return {'extra_body': {'enable_thinking': False}} if os.environ.get('DBCA_QWEN') == '1' else {}


def api_cache_id(url):
    # Include transport options in cache keys without modifying the actual request URL.
    return url + '#enable_thinking=false' if url and api_options() else url


def _resolve_openai_url_and_key(base_url=None, api_key_env=None):
    if os.environ.get('DBCA_QWEN') == '1':
        endpoint = 'https://maas.qianwenaiapi.com/compatible-mode/v1'
        if (base_url and base_url.rstrip('/') != endpoint) or api_key_env:
            raise ValueError('DBCA_QWEN uses only the official endpoint and local key file')
        key = (REPO_ROOT / 'dbca_memory' / 'qwenAPI.txt').read_text(encoding='utf-8-sig').strip()
        return endpoint, key
    dotenv = load_dotenv()
    if api_key_env:
        api_key = _env_or_dotenv(api_key_env, dotenv)
    else:
        api_key = (
            _env_or_dotenv('CLOUD_LLM_API_KEY', dotenv)
            or _env_or_dotenv('GEMINI_API_KEY', dotenv)
            or _env_or_dotenv('OPENAI_API_KEY', dotenv)
        )
    url = (
        base_url
        or _env_or_dotenv('CLOUD_LLM_BASE_URL', dotenv)
        or _env_or_dotenv('OPENAI_BASE_URL', dotenv)
        or 'https://api.deepseek.com'
    )
    return url, api_key


_CLIENT_LOCK = threading.Lock()
_CLIENTS = {}


def shared_client(url, api_key):
    """One thread-safe SDK connection pool per endpoint and credential in this process."""
    from openai import OpenAI

    identity = (url, api_key)
    with _CLIENT_LOCK:
        client = _CLIENTS.get(identity)
        if client is None:
            client = OpenAI(base_url=url, api_key=api_key, timeout=180, max_retries=0)
            _CLIENTS[identity] = client
        return client


@atexit.register
def _close_clients():
    with _CLIENT_LOCK:
        clients = list(_CLIENTS.values())
        _CLIENTS.clear()
    for client in clients:
        client.close()


def _strict_qwen_schema(model, schema):
    return (schema is not None and bool(api_options())
            and model.startswith(('qwen3.7-flash', 'qwen3.8-flash')))


def _call_openai(prompt, *, model, schema, base_url=None, api_key_env=None, timeout=180):
    url, api_key = _resolve_openai_url_and_key(base_url, api_key_env)
    if not api_key:
        raise _PermanentLLMError(
            'Missing API key. Set CLOUD_LLM_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY in environment or .env'
        )
    strict = _strict_qwen_schema(model, schema)
    full_prompt = prompt if strict else _schema_prompt(prompt, schema)
    client = shared_client(url, api_key)
    kwargs = {
        'model': model,
        'messages': [{'role': 'user', 'content': full_prompt}],
        'temperature': 0.0,
    }
    if strict:
        kwargs['response_format'] = {
            'type': 'json_schema',
            'json_schema': {'name': 'memory_extraction', 'strict': True, 'schema': schema},
        }
    elif schema is not None:
        kwargs['response_format'] = {'type': 'json_object'}
    resp = client.chat.completions.create(timeout=timeout, **kwargs, **api_options())
    usage = None
    if getattr(resp, 'usage', None) is not None:
        usage = {
            'input_tokens': getattr(resp.usage, 'prompt_tokens', 0),
            'output_tokens': getattr(resp.usage, 'completion_tokens', 0),
            'total_tokens': getattr(resp.usage, 'total_tokens', 0),
        }
    return (resp.choices[0].message.content or '').strip(), usage


def _try_read_valid_cache(path, schema, validate=None):
    if not path or not Path(path).is_file():
        return None
    try:
        rec = json.loads(Path(path).read_text(encoding='utf8'))
    except Exception:
        return None
    if _validate_record_payload(rec, schema, validate):
        return rec
    return None


def run_cached(
    prompt,
    *,
    cache_dir=None,
    prefix='',
    backend='codex',
    model=None,
    schema=None,
    base_url=None,
    api_key_env=None,
    reasoning_effort='low',
    timeout=240,
    max_retries=3,
    validate=None,
    generate=None,
    dry_run=False,
    force=False,
):
    """Execute a single LLM prompt with global content-addressed cache + singleflight dedup.

    - Global cache key: SHA-256(v2, backend, model, reasoning_effort, base_url, temp, schema, prompt)
    - Recover local receipts only when the full request hash is available
    - Deduplicates identical concurrent in-flight requests within the same process
    - Bounds total concurrent external LLM executions via process-wide BoundedSemaphore
    - Retries transient errors with exponential backoff + jitter; NEVER caches failed/empty results
    """
    _bump('total_requests')
    model = model or default_model(backend)
    resolved_url = _resolve_openai_url_and_key(base_url, api_key_env)[0] if backend == 'openai' else ''
    full_hash = compute_cache_hash(
        backend=backend,
        model=model,
        reasoning_effort=reasoning_effort,
        prompt=prompt,
        schema=schema,
        base_url=api_cache_id(resolved_url),
    )
    strict = backend == 'openai' and _strict_qwen_schema(model, schema)
    if strict:
        # Resume validated local JSON-mode receipts without sharing them as strict results.
        if cache_dir and not force:
            old_path = Path(cache_dir) / f'{prefix + "-" if prefix else ""}{full_hash[:16]}.json'
            old = _try_read_valid_cache(old_path, schema, validate)
            if old and old.get('cache_hash') == full_hash:
                _bump('local_cache_hits')
                return dict(old, cached=True, cache_source='local_json_object')
        full_hash = hashlib.sha256(f'json_schema:strict:{full_hash}'.encode()).hexdigest()
    short16 = full_hash[:16]
    stem = f'{prefix}-{short16}' if prefix else short16

    local_dir = Path(cache_dir) if cache_dir else None
    local_result_path = (local_dir / f'{stem}.json') if local_dir else None
    local_prompt_path = (local_dir / f'{stem}.prompt') if local_dir else None
    if local_dir:
        local_dir.mkdir(parents=True, exist_ok=True)
        if not local_prompt_path.exists():
            local_prompt_path.write_text(prompt, encoding='utf8')

    g_path = _global_cache_path(full_hash)

    def _sync_local(rec):
        if local_result_path and not _try_read_valid_cache(local_result_path, schema, validate):
            _atomic_write_json(local_result_path, rec)

    if not force:
        # 1. Global content-addressed cache lookup
        hit = _try_read_valid_cache(g_path, schema, validate)
        if hit is not None:
            _bump('global_cache_hits')
            _sync_local(hit)
            out = dict(hit, cached=True, cache_source='global')
            return out

        # Restore an exact local receipt if the global cache was cleared.
        hit = _try_read_valid_cache(local_result_path, schema, validate)
        if hit is not None and hit.get('cache_hash') == full_hash:
            _bump('local_cache_hits')
            _atomic_write_json(g_path, hit)
            return dict(hit, cached=True, cache_source='local')

    if dry_run:
        return {
            'text': '',
            'parsed': None,
            'latency_s': 0.0,
            'cached': False,
            'dry_run': True,
            'key': stem,
            'cache_hash': full_hash,
            'prompt_chars': len(prompt),
            'backend': backend,
            'model': model,
            'reasoning_effort': reasoning_effort,
        }

    check_quota()
    # 3. Singleflight deduplication for concurrent identical requests
    future = None
    if not force:
        with _INFLIGHT_LOCK:
            future = _INFLIGHT.get(full_hash)
            leader = future is None
            if leader:
                future = _INFLIGHT[full_hash] = Future()
        if not leader:
            hit = future.result()
            if not _validate_record_payload(hit, schema, validate):
                raise ValueError('Shared response failed validation')
            _bump('inflight_dedup_hits')
            _sync_local(hit)
            return dict(hit, cached=True, cache_source='inflight_dedup')

    try:
        if future is not None:
            # Another leader may have finished between the initial read and registration.
            hit = _try_read_valid_cache(g_path, schema, validate)
            if hit is not None:
                future.set_result(hit)
                _bump('global_cache_hits')
                _sync_local(hit)
                return dict(hit, cached=True, cache_source='global')
        work_dir = local_dir if local_dir else (global_cache_root() / '_work')
        work_dir.mkdir(parents=True, exist_ok=True)
        log_path = work_dir / f'{stem}.log'
        last_exc = None
        for attempt in range(max_retries + 1):
            try:
                with _get_semaphore(), _quota_guard():
                    _bump('attempts')
                    t0 = time.perf_counter()
                    usage = None
                    if generate is not None:
                        # A library-owned request retains its original message roles and options.
                        text = generate()
                    elif backend == 'codex':
                        text = _call_codex(
                            prompt, model=model, schema=schema, workdir=work_dir,
                            log_path=log_path, timeout=timeout, reasoning_effort=reasoning_effort,
                        )
                    elif backend == 'acp':
                        text, usage = _call_acp(
                            prompt, model=model, schema=schema, timeout=timeout,
                            reasoning_effort=reasoning_effort,
                        )
                    elif backend == 'agy':
                        text, usage = _call_agy(
                            prompt, model=model, schema=schema, workdir=work_dir,
                            log_path=log_path, timeout=timeout, reasoning_effort=reasoning_effort,
                        )
                    elif backend == 'gemini':
                        text = _call_gemini(
                            prompt, model=model, schema=schema, workdir=work_dir,
                            log_path=log_path, timeout=timeout,
                        )
                    elif backend == 'openai':
                        text, usage = _call_openai(
                            prompt, model=model, schema=schema,
                            base_url=base_url, api_key_env=api_key_env, timeout=timeout,
                        )
                    else:
                        raise _PermanentLLMError(f'Unsupported backend: {backend}')
                    elapsed = round(time.perf_counter() - t0, 3)

                if not (text or '').strip():
                    raise ItemFailure('Empty LLM response text')
                parsed = _extract_json(text) if schema is not None else None
                record = {
                    'text': text,
                    'parsed': parsed,
                    'latency_s': elapsed,
                    'cached': False,
                    'key': stem,
                    'cache_hash': full_hash,
                    'prompt_chars': len(prompt),
                    'backend': backend,
                    'model': model,
                    'reasoning_effort': reasoning_effort,
                }
                if strict:
                    record['response_format'] = 'json_schema_strict'
                if usage:
                    record['usage'] = usage
                if not _validate_record_payload(record, schema, validate):
                    if backend == 'openai' and schema and api_options():
                        raise _SchemaMismatch(f'Invalid Qwen schema for {stem}')
                    raise ItemFailure(f'LLM output failed validation for {stem}')

                _bump('actual_llm_calls')
                _bump('llm_latency_sum_s', elapsed)
                _atomic_write_json(g_path, record)
                if local_result_path:
                    _atomic_write_json(local_result_path, record)
                if future is not None:
                    future.set_result(record)
                return record
            except Exception as exc:
                last_exc = exc
                if attempt < max_retries and _is_transient_error(exc):
                    _bump('retries')
                    backoff = (2 ** attempt) * 1.5 + random.uniform(0.0, 0.5)
                    _QUOTA_STOP.wait(backoff)
                    continue
                _bump('failures')
                raise
        _bump('failures')
        raise last_exc
    except BaseException as exc:
        if future is not None and not future.done():
            future.set_exception(exc)
        raise
    finally:
        if future is not None:
            with _INFLIGHT_LOCK:
                _INFLIGHT.pop(full_hash, None)
