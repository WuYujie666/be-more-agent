"""Offline regression tests for shared experiment controls."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

from dbca_memory.benchmark import inputs, llm_runner as ll, native_mem0_eval as native
from dbca_memory.benchmark.layer_pilot import SINGLE_SESSION_SCHEMA
from dbca_memory.benchmark.mem0_judge import _parse_yes_no


class SharedControls(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.enterContext(patch.dict(os.environ, DBCA_GLOBAL_CACHE_DIR=str(self.tmp)))
        self.addCleanup(ll.set_max_concurrency, ll.get_max_concurrency())
        self.addCleanup(ll._QUOTA_STOP.clear)
        ll._QUOTA_STOP.clear()

    def test_exhaustion_stops_waiters_but_allows_resume(self):
        ll.set_max_concurrency(1)
        for backend, fn, message in [('agy', '_call_agy', 'Daily quota exceeded'),
                                     ('openai', '_call_openai', '429 insufficient_quota')]:
            with patch.object(ll, fn, side_effect=RuntimeError(message)) as call, \
                    ll.track_stage('limited') as stats, ThreadPoolExecutor(6) as pool:
                jobs = [pool.submit(ll.run_cached, str(i), backend=backend) for i in range(12)]
                for job in jobs:
                    with self.assertRaises(ll.QuotaExhausted):
                        job.result()
            self.assertEqual(call.call_count, 1)
            self.assertEqual(stats['retries'], 0)
            with ll.track_stage('resume'), patch.object(ll, fn, return_value=('ok', None)):
                self.assertFalse(ll.run_cached('0', backend=backend)['cached'])

    def test_stage_retries_only_failures_and_preserves_order(self):
        seen = []

        def run(i):
            seen.append(i)
            if i == 2 or (i == 0 and seen.count(i) == 1):
                raise ll.ItemFailure('private text')
            return i

        with ll.track_stage('answers') as report:
            rows = ll.run_stage_jobs(run, [0, 1, 2, 3], 1, report, self.tmp, lambda i: dict(qid=i))
        self.assertEqual(rows, [0, 1, 3])
        self.assertEqual(seen, [0, 1, 2, 3, 0, 2])
        self.assertEqual(report['retry_jobs'], 2)
        self.assertEqual([x['qid'] for x in report['unresolved']], [2])
        self.assertNotIn('private text', (self.tmp / 'answers_failures.json').read_text())

    def test_stage_stops_on_global_errors(self):
        self.addCleanup(ll._STAGE_STOP.clear)
        auth = RuntimeError('authentication')
        auth.status_code = 401
        for exc in (auth, ll.QuotaExhausted(), FileNotFoundError()):
            with ll.track_stage('native') as report, self.assertRaises(type(exc)):
                ll.run_stage_jobs(Mock(side_effect=exc), [1], 1, report, self.tmp, str)
        with ll.track_stage('native') as report, self.assertRaisesRegex(RuntimeError, '10 consecutive'):
            ll.run_stage_jobs(Mock(side_effect=ll.ItemFailure()), range(12), 1, report,
                              self.tmp, lambda i: dict(qid=i))

    def test_short_rate_limit_retries(self):
        with patch.object(ll, '_call_agy', side_effect=[
                RuntimeError('429 quota exhausted per minute'), ('ok', None)]), \
                patch.object(ll._QUOTA_STOP, 'wait'), ll.track_stage('retry') as stats:
            self.assertEqual(ll.run_cached('test', backend='agy')['text'], 'ok')
        self.assertEqual(stats['attempts'], 2)
        self.assertEqual(stats['retries'], 1)

    def test_invalid_results_are_not_cached(self):
        with patch.object(ll, '_call_agy', side_effect=[
                ('{"memories":[{"turn":true}]}', None), ('uncertain', None), ('yes', None)]) as call:
            with self.assertRaises(ValueError):
                ll.run_cached('extract', backend='agy', schema=SINGLE_SESSION_SCHEMA)
            with self.assertRaises(ValueError):
                ll.run_cached('judge', backend='agy', validate=_parse_yes_no)
            self.assertEqual(ll.run_cached('judge', backend='agy', validate=_parse_yes_no)['text'], 'yes')
            self.assertEqual(call.call_count, 3)

    def test_qwen_concurrency_defaults(self):
        with patch.dict(os.environ, {'DBCA_QWEN': '1'}, clear=True):
            self.assertEqual(ll.concurrency_defaults('openai'), (32, 16, 32))
            self.assertEqual(ll.downstream_workers('openai', 'reader'), 16)
            self.assertEqual(ll.downstream_workers('openai', 'judge'), 32)
            self.assertEqual(ll.downstream_workers('acp', 'judge'), 8)
            self.assertEqual(ll.concurrency_defaults('acp'), (8, 2, 8))
            os.environ['DBCA_LLM_CONCURRENCY'] = '12'
            self.assertEqual(ll.concurrency_defaults('openai'), (32, 16, 12))
            os.environ['DBCA_QWEN'] = '0'
            self.assertEqual(ll.concurrency_defaults('openai'), (8, 2, 12))

    def test_api_pool_isolation_and_shutdown(self):
        sdk = Mock()
        sdk.OpenAI.side_effect = lambda **kwargs: Mock()
        with patch.dict('sys.modules', openai=sdk), patch.object(ll, '_CLIENTS', {}):
            with ThreadPoolExecutor(32) as pool:
                clients = list(pool.map(lambda _: ll.shared_client('host', 'a'), range(64)))
            self.assertEqual(sdk.OpenAI.call_count, 1)
            self.assertTrue(all(c is clients[0] for c in clients))
            second = ll.shared_client('host', 'b')
            third = ll.shared_client('other', 'a')
            self.assertEqual(sdk.OpenAI.call_count, 3)
            ll._close_clients()
            for client in (clients[0], second, third):
                client.close.assert_called_once()
            self.assertFalse(ll._CLIENTS)

    def test_request_timeout_is_per_call(self):
        client = Mock()
        response = client.chat.completions.create.return_value
        response.usage = None
        response.choices = [Mock(message=Mock(content='ok'))]
        with patch.object(ll, 'shared_client', return_value=client), \
                patch.object(ll, '_resolve_openai_url_and_key', return_value=('host', 'a')):
            for timeout in (180, 150):
                ll._call_openai('q', model='test', schema=None, timeout=timeout)
        calls = client.chat.completions.create.call_args_list
        self.assertEqual([c.kwargs['timeout'] for c in calls], [180, 150])

    def test_qwen_schema_and_resume(self):
        client = Mock()
        response = client.chat.completions.create.return_value
        response.usage = None
        response.choices = [Mock(message=Mock(content='{"memories":[]}'))]
        with patch.dict(os.environ, DBCA_QWEN='1'), patch.object(ll, 'shared_client', return_value=client), \
                patch.object(ll, '_resolve_openai_url_and_key', return_value=('host', 'a')):
            options = dict(backend='openai', model='qwen3.7-flash', schema=SINGLE_SESSION_SCHEMA,
                           cache_dir=self.tmp, prefix='s000')
            with patch.object(ll, '_strict_qwen_schema', return_value=False):
                old = ll.run_cached('test', **options)
            self.assertEqual(ll.run_cached('test', **options)['cache_source'], 'local_json_object')
            fresh = ll.run_cached('test', **dict(options, cache_dir=self.tmp / 'new'))
            self.assertNotEqual(old['cache_hash'], fresh['cache_hash'])
            self.assertEqual(client.chat.completions.create.call_count, 2)
            request = client.chat.completions.create.call_args.kwargs
            self.assertEqual(request['response_format'], {
                'type': 'json_schema', 'json_schema': {
                    'name': 'memory_extraction', 'strict': True, 'schema': SINGLE_SESSION_SCHEMA}})
            self.assertEqual(request['temperature'], 0)
            self.assertFalse(request['extra_body']['enable_thinking'])

    def test_endpoint_isolation(self):
        with patch.object(ll, '_call_openai', return_value=('ok', None)) as call:
            for url in ['https://a.invalid', 'https://b.invalid', 'https://a.invalid']:
                ll.run_cached('test', backend='openai', base_url=url, cache_dir=self.tmp)
            self.assertEqual(call.call_count, 2)

    def test_source_date_and_question_dependencies(self):
        self.enterContext(patch.object(inputs, 'ROOT', self.tmp))
        src = sqlite3.connect(self.tmp / 'sessions.sqlite3')
        gold = sqlite3.connect(self.tmp / 'evaluation.sqlite3')
        self.addCleanup(src.close)
        self.addCleanup(gold.close)
        src.executescript("""
            CREATE TABLE sessions(qid,ordinal,observed,hash);
            CREATE TABLE transcripts(hash,messages);
            INSERT INTO sessions VALUES ('a',1,'2023-01-01','same');
            INSERT INTO transcripts VALUES ('same','[1]');
        """)
        gold.executescript("""
            CREATE TABLE cases(qid,kind,asked,question,answer);
            INSERT INTO cases VALUES ('a','k','t','q','yes');
        """)
        def keys():
            return (inputs.histories(['a']), inputs.questions(['a']),
                    inputs.questions(['a'], references=True),
                    inputs.native_search_key(['a'], 10, .1, 500, 'low', ''))
        first = keys()
        gold.executescript("UPDATE cases SET answer='no';")
        second = keys()
        self.assertEqual([i for i in range(4) if first[i] != second[i]], [2])
        gold.executescript("UPDATE cases SET question='q2';")
        third = keys()
        self.assertEqual([i for i in range(4) if second[i] != third[i]], [1, 2, 3])
        for sql in ["UPDATE transcripts SET messages='[2]';", "UPDATE sessions SET observed='yesterday';"]:
            before = keys()
            src.executescript(sql)
            after = keys()
            self.assertEqual([i for i in range(4) if before[i] != after[i]], [0, 3])

    def test_native_store_skips_complete_and_detects_swallowed_errors(self):
        store = Mock()
        store.get_all.return_value = store.search.return_value = {'results': []}
        def ingest(*a, **kw):
            try:
                store.llm.generate_response([dict(content=a[0][0]['content'])])
            except Exception:
                pass
            return {'results': []}
        store.add.side_effect = ingest
        opts = dict(case_dir=self.tmp, backend='openai', url='example', mdl='model',
                    key='dummy', top_k=1, threshold=.1, limit=500, reasoning_effort='low')
        def run(text):
            sessions = [(i, '2023/02/01 10:00', [{'role':'user','content':text}]) for i in range(10)]
            return native._run_one_case('a', 'k', 't', 'q', sessions, **opts)
        def open_db(folder, **kw):
            (folder/'vectors').mkdir(exist_ok=True)
            store.llm.generate_response = Mock(return_value='{"memory":[]}')
            return store
        with patch.object(native, '_open_case_store', side_effect=open_db):
            run('A')
            self.assertEqual(len(list(self.tmp.glob('*/llm_cache/*.json'))), 1)
            opts['top_k'] = 2
            self.assertTrue(run('A')['reused_persisted_db'])
            self.assertEqual(store.add.call_count, 10)
            def wrapped(*a, **kw):
                try:
                    store.llm.generate_response([dict(content='malformed')])
                except Exception as exc:
                    raise RuntimeError('Mem0 wrapper') from exc
            with patch.object(store.add, 'side_effect', wrapped), patch.object(
                    native, 'run_cached', side_effect=ll.ItemFailure('invalid memory')):
                with self.assertRaises(ll.ItemFailure) as failure:
                    run('wrapped')
                self.assertEqual(failure.exception.session_ordinal, 0)
                self.assertEqual(len(list(self.tmp.rglob('ingest_done.json'))), 1)
            def broken(folder, **kw):
                s = open_db(folder)
                s.llm.generate_response.side_effect = RuntimeError('insufficient_quota')
                return s
            with patch.object(native, '_open_case_store', side_effect=broken):
                with self.assertRaises(ll.QuotaExhausted):
                    run('B')
            self.assertEqual(len(list(self.tmp.rglob('ingest_done.json'))), 1)
            self.assertEqual(store.add.call_count, 12)
