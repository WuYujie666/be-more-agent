"""Offline tests for global content-addressed LLM cache, singleflight dedup,
concurrency limiting, retry/no-failure-caching, and L3 policy incremental rebuilds.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from dbca_memory.benchmark import llm_runner


class GlobalCacheAndConcurrencyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.gcache = self.root / 'global_cache'
        self._env = patch.dict(os.environ, {'DBCA_GLOBAL_CACHE_DIR': str(self.gcache)})
        self._env.start()
        self.addCleanup(self._env.stop)
        llm_runner.set_max_concurrency(8)

    def test_agy_reasoning_effort_included_in_cache_key(self):
        h_low = llm_runner.compute_cache_hash(
            backend='agy', model='gemini-4-hydrogen-low', reasoning_effort='low', prompt='hello'
        )
        h_med = llm_runner.compute_cache_hash(
            backend='agy', model='gemini-4-hydrogen-low', reasoning_effort='medium', prompt='hello'
        )
        self.assertNotEqual(h_low, h_med)

    def test_cross_experiment_cache_and_exact_local_receipt(self):
        calls = []

        def fake_agy(prompt, **kwargs):
            calls.append(prompt)
            return ('答案42', {'total_tokens': 100})

        exp_a = self.root / 'exp_a'
        exp_b = self.root / 'exp_b'
        with patch.object(llm_runner, '_call_agy', side_effect=fake_agy):
            r1 = llm_runner.run_cached('同一道题', cache_dir=exp_a, prefix='q1', backend='agy')
            r2 = llm_runner.run_cached('同一道题', cache_dir=exp_b, prefix='q1', backend='agy')

        self.assertFalse(r1['cached'])
        self.assertTrue(r2['cached'])
        self.assertEqual(r2['cache_source'], 'global')
        self.assertEqual(len(calls), 1)
        # Both experiment directories retain their own local result receipt
        self.assertEqual(len(list(exp_a.glob('q1-*.json'))), 1)
        self.assertEqual(len(list(exp_b.glob('q1-*.json'))), 1)

        for path in self.gcache.rglob('*/*.json'):
            path.unlink()
        with patch.object(llm_runner, '_call_agy', side_effect=AssertionError('Unexpected model call')):
            restored = llm_runner.run_cached('同一道题', cache_dir=exp_a, prefix='q1', backend='agy')
            self.assertEqual(restored['cache_source'], 'local')

    def test_singleflight_dedup_and_global_concurrency_limit(self):
        call_count = 0
        count_lock = threading.Lock()

        def slow_agy(prompt, **kwargs):
            nonlocal call_count
            with count_lock:
                call_count += 1
            time.sleep(0.08)
            return ('去重结果', None)

        with patch.object(llm_runner, '_call_agy', side_effect=slow_agy):
            with llm_runner.track_stage('dedup_test') as st:
                with ThreadPoolExecutor(max_workers=10) as pool:
                    outs = list(pool.map(
                        lambda i: llm_runner.run_cached(
                            '完全相同的并发请求', cache_dir=self.root / f'd_{i}', backend='agy'
                        ),
                        range(10),
                    ))
        self.assertEqual(call_count, 1)
        self.assertEqual(st['actual_llm_calls'], 1)
        self.assertEqual(st['inflight_dedup_hits'], 9)
        self.assertTrue(all(o['text'] == '去重结果' for o in outs))

        # Test global BoundedSemaphore cap on distinct requests
        llm_runner.set_max_concurrency(3)
        active = 0
        peak = 0
        peak_lock = threading.Lock()

        def tracked_agy(prompt, **kwargs):
            nonlocal active, peak
            with peak_lock:
                active += 1
                peak = max(peak, active)
            try:
                time.sleep(0.04)
                return (f'ok:{prompt}', None)
            finally:
                with peak_lock:
                    active -= 1

        with patch.object(llm_runner, '_call_agy', side_effect=tracked_agy):
            with ThreadPoolExecutor(max_workers=10) as pool:
                list(pool.map(
                    lambda i: llm_runner.run_cached(f'distinct-{i}', backend='agy'),
                    range(9),
                ))
        self.assertLessEqual(peak, 3)
        self.assertGreaterEqual(peak, 2)

    def test_transient_retry_and_failures_never_cached(self):
        attempts = 0

        def flaky_agy(prompt, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise RuntimeError('dial tcp: lookup host: no such host')
            return ('{"ok": true}', None)

        schema = {'type': 'object', 'required': ['ok'], 'properties': {'ok': {'type': 'boolean'}}}
        with patch.object(llm_runner, '_call_agy', side_effect=flaky_agy), \
             patch.object(llm_runner._QUOTA_STOP, 'wait', return_value=False):
            with llm_runner.track_stage('retry_ok') as st:
                rec = llm_runner.run_cached('重试测试', backend='agy', schema=schema, max_retries=3)
        self.assertEqual(rec['parsed'], {'ok': True})
        self.assertEqual(st['retries'], 2)
        self.assertEqual(st['failures'], 0)

        # Exhausted failure must NEVER write a cache file
        fail_dir = self.root / 'fail_exp'
        with patch.object(llm_runner, '_call_agy', side_effect=RuntimeError('503 service unavailable')), \
             patch.object(llm_runner._QUOTA_STOP, 'wait', return_value=False):
            with self.assertRaises(RuntimeError):
                llm_runner.run_cached('必败请求', cache_dir=fail_dir, prefix='bad', backend='agy', max_retries=1)
        self.assertEqual(list(fail_dir.glob('bad-*.json')), [])
        full_h = llm_runner.compute_cache_hash(
            backend='agy', model='gemini-4-hydrogen-low', reasoning_effort='low', prompt='必败请求'
        )
        self.assertFalse((self.gcache / full_h[:2] / f'{full_h}.json').exists())


if __name__ == '__main__':
    unittest.main()
