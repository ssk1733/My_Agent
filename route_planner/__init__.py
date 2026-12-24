from pathlib import Path as _Path
from runpy import run_path as _run_path


_bootstrap = _Path(__file__).resolve().parents[1] / "sitecustomize.py"
if _bootstrap.is_file():
    _run_path(str(_bootstrap))
