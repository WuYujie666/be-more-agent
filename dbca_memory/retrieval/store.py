"""PC-only Mem0 store for the Chinese benchmark."""
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from mem0 import Memory
from mem0.embeddings.base import EmbeddingBase
from mem0.embeddings.fastembed import FastEmbedEmbedding
from mem0.utils.factory import EmbedderFactory

from dbca_memory.paths import PACKAGE

ROOT = PACKAGE.parent


class BenchmarkEmbedding(FastEmbedEmbedding):
    def __init__(self, config=None):
        EmbeddingBase.__init__(self, config)
        self.dense_model = TextEmbedding(
            model_name=self.config.model, threads=2,
            cache_dir=str(ROOT / 'cache/memory-models'),
            providers=['CPUExecutionProvider'])
        self.config.embedding_dims = self.dense_model.embedding_size


def create_store(directory, *, url='http://127.0.0.1:1', model='offline', key='unused', max_tokens=1200):
    directory = Path(directory)
    EmbedderFactory.provider_to_class['fastembed'] = __name__ + '.BenchmarkEmbedding'
    store = Memory.from_config({
        'llm': {'provider': 'deepseek', 'config': {
            'model': model, 'api_key': key, 'deepseek_base_url': url,
            'max_tokens': max_tokens, 'temperature': 0.0}},
        'embedder': {'provider': 'fastembed', 'config': {
            'model': 'BAAI/bge-small-zh-v1.5', 'embedding_dims': 512}},
        'vector_store': {'provider': 'qdrant', 'config': {
            'collection_name': 'companion', 'path': str(directory / 'vectors'),
            'embedding_model_dims': 512}},
        'history_db_path': str(directory / 'history.db'),
    })
    try:
        store.llm.client = store.llm.client.with_options(timeout=180, max_retries=0)
        local = ROOT / 'cache/dbca-bm25'
        if local.is_dir():
            store.vector_store._bm25_encoder = SparseTextEmbedding(
                model_name='Qdrant/bm25', specific_model_path=str(local), local_files_only=True)
        if not store.vector_store._get_bm25_encoder():
            raise RuntimeError('Hybrid retrieval requires Qdrant/bm25')
        return store
    except Exception:
        store.vector_store.client.close()
        store.close()
        raise
