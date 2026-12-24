"""Prefer bundled prediction packages over environment copies."""
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent
_PACKAGE_ROOT = _ROOT / "models" / "backbones"
for _path in sorted(_PACKAGE_ROOT.iterdir() if _PACKAGE_ROOT.is_dir() else (), reverse=True):
    if _path.is_dir():
        _value = str(_path)
        if _value in sys.path:
            sys.path.remove(_value)
        sys.path.insert(0, _value)
