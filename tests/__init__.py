# Make `src/` importable when running `python -m unittest discover -s tests -t .`
# without installing the package. pytest uses pyproject's `pythonpath` instead.
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
