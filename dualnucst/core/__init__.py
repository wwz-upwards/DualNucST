import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
_NATIVE = str(Path(__file__).resolve().parent / 'native')
for _p in (_HERE, _NATIVE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
