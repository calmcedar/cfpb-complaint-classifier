"""Final-evaluation helpers on synthetic data; the real test split is never opened here."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate as ev  # noqa: E402
import llm_eval as L  # noqa: E402


def _synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(L.CLASSES, n)
    def noisy(p):
        return np.where(rng.random(n) < p, rng.choice(L.CLASSES, n), y)
    return pd.DataFrame({"complaint_id": np.arange(n), "label": y, "pred_linearsvc": noisy(0.1), "pred_distilbert": noisy(0.1)})


def test_paired_row_identical_models_is_within_noise():
    d = _synthetic()
    r = ev.paired_row(d.label, d.pred_linearsvc, d.pred_linearsvc, "A", "B", n_boot=100)
    assert r["macro-F1 A - B, pp"] == 0 and r["McNemar p"] == 1.0 and r["macro-F1 verdict"] == "within noise"


def test_paired_row_detects_a_much_better_model():
    d = _synthetic()
    bad = np.roll(d.label.to_numpy(), 1)  # mostly wrong
    r = ev.paired_row(d.label, d.label, bad, "perfect", "bad", n_boot=100)
    assert r["macro-F1 verdict"] == "A better" and r["McNemar p"] < 1e-6


def test_build_reports_writes_tables_and_uses_the_llm_subsample(tmp_path):
    d = _synthetic()
    sub = d.sample(200, random_state=1)
    llm = {"sonnet 5.5 zero-shot": pd.DataFrame({"complaint_id": sub.complaint_id, "pred": sub.pred_distilbert, "invalid": False})}
    res = ev.build_reports(d, llm, {"TF-IDF + LinearSVC": 0.8, "DistilBERT": 0.8, "sonnet 5.5 zero-shot": 0.8}, n_boot=50, out=tmp_path)
    m = res["metrics"]
    assert set(m.n) == {600, 200} and (tmp_path / "final_per_class.csv").exists() and (tmp_path / "final_comparisons.csv").exists()
    assert len(res["comparisons"]) == 3  # DistilBERT vs LinearSVC, LLM vs each trained model


def test_second_run_is_refused(tmp_path, monkeypatch):
    lock = tmp_path / "lock.json"
    lock.write_text("{}")
    monkeypatch.setattr(ev, "LOCK", lock)
    with pytest.raises(SystemExit):
        ev.stage1()
