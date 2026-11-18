import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import error_analysis as ea  # noqa: E402


def test_top_confusions_counts_only_errors():
    t = ea.top_confusions(["a", "a", "b", "b", "b"], ["a", "b", "a", "a", "b"])
    assert t.iloc[0].to_dict()["errors"] == 2 and t.iloc[0]["true"] == "b" and abs(t.errors.sum() - 3) < 1e-9


def test_confusion_rows_sum_to_one():
    cm = ea.confusion(["a", "a", "b"], ["a", "b", "b"], ["a", "b", "c"])
    assert abs(cm.loc["a"].sum() - 1) < 1e-9 and cm.loc["c"].isna().all()


def test_per_class_f1_matches_hand_value():
    t = ea.per_class_table(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"], n_boot=20)
    a = t[t["class"] == "a"].iloc[0]
    assert abs(a.f1 - 2 / 3) < 1e-9 and a.recall == 0.5 and a.precision == 1.0
