"""The test split must stay closed until the final evaluation (src/evaluate.py)."""
import re  # source scanning
import sys  # make src/ importable
from pathlib import Path  # paths

import pytest  # test framework

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import load_split  # noqa: E402


def test_loading_test_split_requires_explicit_flag():
    with pytest.raises(PermissionError):
        load_split("test")


def test_only_evaluate_py_may_open_test():
    # Static check: no other script may pass allow_test=True or mention the test ids file
    offenders = []
    for path in (ROOT / "src").glob("*.py"):
        if path.name in {"evaluate.py", "prepare_data.py"}:  # prepare_data creates the split files
            continue
        text = path.read_text(encoding="utf-8")
        if re.search(r"load_split\([^)]*allow_test\s*=\s*True", text) or "test_ids.csv" in text:
            offenders.append(path.name)
    assert not offenders, f"scripts that may open the test split: {offenders}"
