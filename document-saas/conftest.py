"""
Ensures the project root (where main.py, extraction.py, ocr_extract.py live)
is on sys.path when pytest collects tests from the tests/ subfolder.
Without this, `import main` inside tests/test_app.py fails with
ModuleNotFoundError, since pytest's rootdir insertion rules don't add the
parent of tests/ automatically in every pytest/Python version combination.
"""
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
