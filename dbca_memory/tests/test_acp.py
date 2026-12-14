"""Offline ACP tests. No AGY executable or provider credentials needed."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from dbca_memory.benchmark.acp_pool import Pool
from dbca_memory.benchmark import llm_runner as ll

SERVER = r"""
import json, os, sys, time
seq = 0
for line in sys.stdin.buffer:
    msg = json.loads(line)
    method, params = msg['method'], msg['params']
    result = {}
    if method == 'session/new':
        seq += 1
        result = dict(sessionId=str(seq))
    if method == 'session/prompt':
        text = params['prompt'][0]['text']
        if text == 'hang':
            time.sleep(10)
        if text == 'exit':
            break
        for sid, chunk in [('other', 'stale'), (str(seq), text), (str(seq), f'/{os.getpid()}/{seq}')]:
            update = dict(sessionUpdate='agent_message_chunk', content=dict(text=chunk))
            print(json.dumps(dict(method='session/update', params=dict(sessionId=sid, update=update))))
        result = dict(stopReason='end_turn')
    print(json.dumps(dict(id=msg['id'], result=result)), flush=True)
"""


class PoolTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pool = Pool()
        self.addCleanup(self.pool.close)

    def ask(self, prompt, timeout=5):
        return self.pool.ask([sys.executable, '-I', '-c', SERVER], self.root, 'test', prompt, timeout)

    def test_isolated_reuse(self):
        a, b = [self.ask(x).split('/') for x in ('甲', '乙')]
        self.assertEqual(a, ['甲', b[1], '1'])
        self.assertEqual(b, ['乙', a[1], '2'])

    def test_failure_replaces_worker(self):
        for prompt in ('⚠ FAILED_PRECONDITION', 'exit', 'hang'):
            self.ask('warm')
            with self.assertRaises((TimeoutError, RuntimeError)):
                self.ask(prompt, 0.3)
            self.assertTrue(self.ask('restart').endswith('/1'))

    def test_parallel(self):
        with ThreadPoolExecutor(2) as threads:
            results = list(threads.map(self.ask, map(str, range(16))))
        self.assertEqual([x.split('/')[0] for x in results], list(map(str, range(16))))
        self.assertLessEqual(len({x.split('/')[1] for x in results}), 2)

    def test_qwen_endpoint(self):
        folder = self.root / 'dbca_memory'
        folder.mkdir()
        (folder / 'qwenAPI.txt').write_text('dummy')
        with patch.object(ll, 'REPO_ROOT', self.root), patch.dict(os.environ, DBCA_QWEN='1'):
            url, key = ll._resolve_openai_url_and_key()
            self.assertEqual((url, key), ('https://maas.qianwenaiapi.com/compatible-mode/v1', 'dummy'))
            self.assertEqual(ll.default_model('openai'), 'qwen3.7-flash')
            self.assertEqual(ll.api_options(), {'extra_body': {'enable_thinking': False}})
            self.assertNotEqual(ll.api_cache_id(url), url)
            with patch.dict(os.environ, DBCA_QWEN='0'):
                self.assertEqual(ll.api_options(), {})
                self.assertEqual(ll.api_cache_id(url), url)
            with self.assertRaises(ValueError):
                ll._resolve_openai_url_and_key('https://example.com')
