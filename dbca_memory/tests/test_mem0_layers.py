"""Offline tests for the current SQLite schema. No model or dataset required."""
import sqlite3
import unittest
from unittest.mock import Mock

from dbca_memory.core.mem0_layers import (
    ABLATION_MODES,
    ablation_contexts,
    connect,
    edit,
    link,
    query_current_facts,
    save_session,
)


class LayersTest(unittest.TestCase):
    def setUp(self):
        self.db = connect()
        self.addCleanup(self.db.close)
        self.store = Mock()
        with self.db:
            for i, city in enumerate(('北京', '北京', '上海'), 1):
                save_session(self.db, 'u', i, f'2026-01-0{i}',
                             [{'role': 'user', 'content': f'我住在{city}。'}])
                link(self.db, 'u', str(i), '用户', '居住地', [(i, 0)], [('居住地', city, True)])

    def test_current_fact_and_source(self):
        hits = [{'id': '1', 'memory': '之前住北京'}]
        pair, _ = ablation_contexts(self.db, 'u', hits)
        self.assertTrue(pair['l2_l3_l1'].startswith(pair['l2_only']))
        self.assertNotIn('上海', pair['l2_only'])
        self.assertIn('当前事实(已更新) 用户的居住地：上海', pair['l2_l3_l1'])
        self.assertIn('我住在北京。', pair['l2_l3_l1'])
        with self.assertRaises(ValueError):
            ablation_contexts(self.db, 'other', hits)

    def test_cross_user_evidence_rolls_back_version_change(self):
        from dbca_memory.core.facts import record
        with self.db:
            save_session(self.db, 'other', 1, '2026-01-04', [{'role': 'user', 'content': '杭州'}])
            link(self.db, 'other', 'foreign', '用户', '居住地', [(1, 0)], [])
        with self.assertRaises(sqlite3.IntegrityError), self.db:
            record(self.db, 'u', '用户', '居住地', '杭州', '2026-01-04', 'foreign', single=True)
        self.assertEqual(self.db.execute('SELECT value FROM current_facts').fetchall(), [('上海',)])

    def test_deleting_latest_does_not_reactivate_old_address(self):
        edit(self.store, self.db, 'u', '3')
        self.assertFalse(self.db.execute('SELECT * FROM current_facts').fetchall())
        self.assertEqual(self.db.execute('SELECT value, valid_to FROM facts').fetchall(),
                         [('北京', '2026-01-03')])

    def test_prune_last_evidence_only(self):
        def count():
            return self.db.execute("SELECT count(*) FROM facts WHERE value='北京'").fetchone()[0]
        self.assertEqual(count(), 1)
        edit(self.store, self.db, 'u', '1')
        self.assertEqual(count(), 1)
        edit(self.store, self.db, 'u', '2')
        self.assertEqual(count(), 0)
        self.assertEqual(self.db.execute('SELECT count(*) FROM messages').fetchone()[0], 3)
        self.assertFalse(self.db.execute('PRAGMA foreign_key_check').fetchall())

    def test_model_cardinality(self):
        from dbca_memory.core.facts import record
        def add(i, value, single):
            record(self.db,'u','用户','工作语言',value,f'2026-01-0{i}',str(i),single=single)
        with self.db:
            add(1,'法语',False)
            add(2,'德语',False)
        with self.assertRaises(ValueError), self.db:
            add(3,'英语',True)
        values = self.db.execute("SELECT value FROM current_facts WHERE predicate='工作语言'")
        self.assertEqual({r[0] for r in values},{'法语','德语'})

    def test_invalid_edit_rolls_back(self):
        with self.assertRaises(sqlite3.IntegrityError):
            edit(self.store, self.db, 'u', '3', ('错误', '用户', '居住地', [(99, 0)], []))
        self.store.update.assert_not_called()
        self.assertEqual(self.db.execute('SELECT value FROM current_facts').fetchall(), [('上海',)])

    def test_ablation_contexts_isolation_and_budget(self):
        # Add an extra unrelated session & hit to test l2_budget expansion and direct L3 lookup.
        with self.db:
            save_session(self.db, 'u', 4, '2026-01-04', [{'role': 'user', 'content': '今天天气真不错，我去公园散步了。'}])
            link(self.db, 'u', '4', '用户', '事件', [(4, 0)], [])
            save_session(self.db, 'u', 5, '2026-01-05', [{'role': 'user', 'content': '晚上吃了一碗牛肉面。'}])
            link(self.db, 'u', '5', '用户', '事件', [(5, 0)], [])

        hits = [{'id': '1', 'memory': '之前住北京'}]
        pool = [
            {'id': '1', 'memory': '之前住北京'},
            {'id': '4', 'memory': '今天去公园散步了，天气很好，逛了很久。'},
            {'id': '5', 'memory': '晚上吃了一碗非常香的兰州拉面和牛肉面。'},
        ]
        ctxs, stats = ablation_contexts(
            self.db, 'u', hits, question='我现在住在哪里？', top_k=1, extra_hits=pool
        )
        self.assertEqual(tuple(ctxs.keys()), ABLATION_MODES)
        # l2_only: no L3, no L1
        self.assertNotIn('上海', ctxs['l2_only'])
        self.assertNotIn('原文', ctxs['l2_only'])
        # l2_l3: has superseded L3 update to 上海, NO L1 raw text
        self.assertIn('当前事实(已更新) 用户的居住地：上海', ctxs['l2_l3'])
        self.assertIn('取代旧值：北京', ctxs['l2_l3'])
        self.assertNotIn('原文', ctxs['l2_l3'])
        self.assertEqual(stats['l3_superseded_count'], 1)
        # l2_l1: has L1 raw text, NO L3 current fact
        self.assertIn('我住在北京。', ctxs['l2_l1'])
        self.assertNotIn('上海', ctxs['l2_l1'])
        self.assertNotIn('当前事实', ctxs['l2_l1'])
        # l2_l3_l1: has both
        self.assertIn('上海', ctxs['l2_l3_l1'])
        self.assertIn('我住在北京。', ctxs['l2_l3_l1'])
        # l2_budget: expanded with extra L2 hits, no L1 or L3
        self.assertGreater(len(ctxs['l2_budget']), len(ctxs['l2_only']))
        self.assertIn('公园散步', ctxs['l2_budget'])
        self.assertNotIn('原文', ctxs['l2_budget'])
        self.assertNotIn('当前事实', ctxs['l2_budget'])

    def test_direct_l3_ties_prefer_newest_before_limit(self):
        with self.db:
            for i, hobby in [(4, '游泳'), (5, '跑步')]:
                save_session(self.db, 'u', i, f'2026-01-0{i}', [{'role': 'user', 'content': hobby}])
                link(self.db, 'u', str(i), '用户', '爱好', [(i, 0)], [('爱好', hobby, False)])
        result = query_current_facts(self.db, 'u', '爱好', limit=1)
        self.assertEqual([row[1:] for row in result], [('用户的爱好：跑步', '2026-01-05', 1)])

    def test_direct_l3_query_even_without_l2_link(self):
        with self.db:
            save_session(self.db, 'u', 4, '2026-01-04', [{'role': 'user', 'content': '今天天气很好。'}])
            link(self.db, 'u', '4', '用户', '事件', [(4, 0)], [])
        # Hit '4' has no fact_evidence, yet direct L3 query finds 居住地 -> 上海.
        hits = [{'id': '4', 'memory': '今天天气很好'}]
        ctxs, stats = ablation_contexts(self.db, 'u', hits, question='用户的居住地是哪里？', top_k=1)
        self.assertIn('当前事实(直接检索) 用户的居住地：上海', ctxs['l2_l3'])
        self.assertEqual(stats['l3_direct_count'], 1)
        found = query_current_facts(self.db, 'u', '用户的居住地是什么？')
        self.assertTrue(any('上海' in row[1] for row in found))

    def test_causal_l2_l3_normalization_and_turn_pairs(self):
        from dbca_memory.benchmark.layer_pilot import _normalize_session_items, build_single_session_prompt
        from dbca_memory.benchmark.raw_rag_eval import group_turn_pairs

        prompt = build_single_session_prompt(30, '2023/05/24 (Wed) 22:23', [
            {'role': 'user', 'content': '雷切尔搬进了市里的新公寓。'},
        ])
        self.assertIn('市里的新公寓', prompt)
        self.assertNotIn('郊区', prompt)

        l2, l3 = _normalize_session_items([
            {
                'turn': 0,
                'subject': '用户朋友雷切尔',
                'attribute': '居住地',
                'body': '雷切尔搬进了市里的新公寓。',
                'claims': [{'predicate': '居住地', 'value': '市里的新公寓', 'single': True}],
            },
            {
                'turn': 1,
                'subject': '助手',
                'attribute': '回复',
                'body': '助手列出了15个适合老年人的居家工作岗位清单。',
                'claims': [],
            },
        ])
        self.assertEqual(len(l2), 2)
        self.assertEqual(l2[0], '0|用户朋友雷切尔|居住地|雷切尔搬进了市里的新公寓。')
        self.assertEqual(len(l3), 1)
        self.assertEqual(l3[0]['claims'][0], {'predicate': '居住地', 'value': '市里的新公寓', 'single': True})

        pairs = group_turn_pairs([
            {'role': 'user', 'content': '帮我列适合老年人的居家工作'},
            {'role': 'assistant', 'content': '1. 客服\n7. 转录员'},
            {'role': 'user', 'content': '谢谢'},
        ])
        self.assertEqual(len(pairs), 2)
        self.assertEqual((pairs[0][0], pairs[0][1], pairs[0][2]), (0, 1, 'user+assistant'))
        self.assertIn('转录员', pairs[0][3])
        self.assertEqual((pairs[1][0], pairs[1][1], pairs[1][2]), (2, 2, 'user'))

    def test_native_mem0_prompt_date_patch(self):
        from dbca_memory.benchmark.native_mem0_eval import _THREAD_STATE, _make_prompt_patch

        captured = {}
        def fake_gen(*args, **kwargs):
            captured.update(kwargs)
            return 'ok'

        wrapped = _make_prompt_patch(fake_gen)
        _THREAD_STATE.session_date = '2023-05-24'
        try:
            wrapped(new_messages='hi')
        finally:
            _THREAD_STATE.session_date = None
        self.assertEqual(captured['current_date'], '2023-05-24')
        self.assertEqual(captured['timestamp'], '2023-05-24')
        self.assertTrue(captured['use_input_language'])
