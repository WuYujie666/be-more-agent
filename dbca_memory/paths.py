import os
from pathlib import Path
import re

PACKAGE = Path(__file__).resolve().parent
DATABASE = PACKAGE / 'database'
ROOT = PACKAGE.parent / 'runtime' / 'longmemeval'
RUN = os.environ.get('DBCA_RUN', 'medium7')
if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', RUN):
    raise ValueError(f'Invalid DBCA_RUN directory name: {RUN!r}')
OUT = ROOT / RUN
DEST = OUT / 'shared_mem0'
