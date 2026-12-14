"""Shared Chinese lexical preprocessing for isolated benchmark processes only."""
from contextlib import contextmanager
from unittest.mock import patch
import jieba


def segment(text):
    return ' '.join(w.lower() for w in jieba.cut(text) if any(c.isalnum() for c in w))


@contextmanager
def mem0_zh():
    """Keep the patch active through both indexing and queries in Mem0 2.2.1."""
    from mem0.memory import main
    with patch.object(main, 'lemmatize_for_bm25', segment):
        yield


if __name__ == '__main__':
    import tempfile
    from dbca_memory.retrieval.shared_mem0 import offline

    with tempfile.TemporaryDirectory() as temp, offline(temp) as store:
        store.add('用户喜欢在周末乘坐过山车', user_id='test',infer=False)
        query='我在哪里坐过山车'
        hits=store.vector_store.keyword_search(query=segment(query),top_k=4,
                                               filters={'user_id':'test'})
        assert hits and hits[0].score>0, 'BM25 did not match'
        print('BM25:',segment(query),hits[0].score)
        print('Mem0:',store.search(query,filters={'user_id':'test'},explain=True)['results'])
