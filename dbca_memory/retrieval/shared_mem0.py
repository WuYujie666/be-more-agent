"""Local Mem0 context for baseline experiments and historical replays."""
from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch


@contextmanager
def offline(directory):
    os.environ['MEM0_TELEMETRY'] = 'false'
    from dbca_memory.retrieval.store import create_store
    from dbca_memory.retrieval.zh_keywords import mem0_zh
    with patch.dict(os.environ, MEM0_DIR=str(Path(directory) / 'meta')), mem0_zh():
        store = create_store(directory)
        try:
            with patch.object(store.llm, 'generate_response', side_effect=RuntimeError('Offline replay')):
                yield store
        finally:
            store.vector_store.client.close()
            store.close()
