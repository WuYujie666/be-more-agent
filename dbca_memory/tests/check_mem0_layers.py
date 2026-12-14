"""Isolated integration check. Generate the extraction prompt, then replay its JSON response."""
import json
import tempfile
from pathlib import Path
from dbca_memory.retrieval.shared_mem0 import offline
from dbca_memory.core.mem0_layers import connect, attach_session, save_session, edit, link, ablation_contexts

SAMPLE = [dict(role='user',content='我目前住在北京。')]


def run():
    from mem0.configs.prompts import ADDITIVE_EXTRACTION_PROMPT, generate_additive_extraction_prompt
    from mem0.memory.main import parse_messages
    with tempfile.TemporaryDirectory() as tmp, offline(Path(tmp)) as store:
        prompt = generate_additive_extraction_prompt(existing_memories=[],
            new_messages=parse_messages(SAMPLE),last_k_messages=[],custom_instructions=store.custom_instructions)
        response = json.dumps({'memory': [{'text': '用户目前住在北京。'}]}, ensure_ascii=False)
        def replay(messages, **kwargs):
            assert messages[0]['content']==ADDITIVE_EXTRACTION_PROMPT
            assert messages[1]['content']==prompt
            return response
        store.llm.generate_response.side_effect = replay
        db = connect()
        user = 'synthetic'
        def resolve(row,turns):
            assert '北京' in row['memory']
            return '用户','居住地',[0],[('居住地','北京',True)]
        row, = attach_session(store,db,user,0,'2026-01-01',SAMPLE,resolve)
        mid = row['id']
        with db:
            save_session(db,user,1,'2026-02-01',[dict(role='user',content='我搬到了上海。')])
            other, = store.add('用户搬到了上海。',user_id=user,infer=False)['results']
            link(db,user,other['id'],'用户','居住地',[(1,0)],[('居住地','上海',True)])
        result, _ = ablation_contexts(db,user,[row])
        assert '当前事实(已更新) 用户的居住地：上海' in result['l2_l3_l1'] and '上海' not in result['l2_only']
        edit(store,db,user,other['id'])
        assert not db.execute('SELECT * FROM current_facts').fetchall()
        assert not store.get(other['id'])
        with db:
            save_session(db,user,2,'2026-03-01',[dict(role='user',content='我喜欢雨声。'),dict(role='user',content='雨声很舒服。')])
        edit(store,db,user,mid,('用户喜欢雨声','用户','喜好',[(2,0),(2,1)],[('喜好','雨声',False)]))
        assert store.get(mid)['memory']=='用户喜欢雨声'
        with db:
            second, = store.add('用户偏爱雨声。',user_id=user,infer=False)['results']
            link(db,user,second['id'],'用户','喜好',[(2,1)],[('喜好','雨声',False)])
        assert db.execute('SELECT count(*) FROM current_facts').fetchone()[0]==1
        assert db.execute('SELECT count(*) FROM fact_evidence').fetchone()[0]==2
        assert ablation_contexts(db,user,[store.get(mid)])[0]['l2_l3_l1'].count('原文')==2
        edit(store,db,user,mid)
        assert db.execute('SELECT value FROM current_facts').fetchone()[0]=='雨声'
        edit(store,db,user,second['id'])
        assert not db.execute('SELECT * FROM facts').fetchall()
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
        print('Mem0 native add, versioning, correction, many-to-many provenance and deletion passed')


if __name__=='__main__':
    run()
