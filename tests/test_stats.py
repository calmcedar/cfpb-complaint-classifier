"""Parity checks: custom fast metrics in src/stats.py must equal scikit-learn."""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stats  # noqa: E402


def _data(n=3000, k=5, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    s = rng.random((n, k)) + 0.8 * np.eye(k)[y]  # informative scores
    s = np.round(s, 2)  # create ties on purpose
    return y, s, k


def test_macro_f1_matches_sklearn():
    y, s, k = _data()
    p = s.argmax(1)
    assert abs(stats._macro_f1(y, p, k) - f1_score(y, p, average="macro")) < 1e-12


def test_macro_auc_matches_sklearn_ovr_with_ties():
    y, s, k = _data()
    per_class = [roc_auc_score(y == c, s[:, c]) for c in range(k)]
    assert abs(stats.macro_auc(y, s) - np.mean(per_class)) < 1e-12


def test_mcnemar_exact_known_values():
    import stats
    a = np.array([True] * 10 + [True] * 5)
    b = np.array([False] * 10 + [True] * 5)
    r = stats.mcnemar_exact(a, b)  # 10 texts only A right, none only B right: p = 2 * 0.5**10
    assert (r["a_only_correct"], r["b_only_correct"]) == (10, 0)
    assert abs(r["p_value"] - 2 * 0.5 ** 10) < 1e-12
    assert stats.mcnemar_exact(a, a)["p_value"] == 1.0  # identical models: no discordant pairs
    assert stats.mcnemar_exact(a, b)["p_value"] == stats.mcnemar_exact(b, a)["p_value"]
