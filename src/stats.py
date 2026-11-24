"""Bootstrap utilities for macro-F1 (reused in the final evaluation phase)."""
import numpy as np  # fast resampling
from scipy.stats import binomtest, rankdata  # exact test, ranks for AUC


def _encode(*arrays):
    """Map string labels of several arrays to shared integer codes."""
    classes = np.unique(np.concatenate([np.asarray(a) for a in arrays]))
    return [np.searchsorted(classes, np.asarray(a)) for a in arrays], len(classes)


def _macro_f1(y: np.ndarray, p: np.ndarray, k: int) -> float:
    # Confusion matrix via bincount; F1 per class, classes with no support/predictions get F1 = 0
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return float(f1.mean())


def bootstrap_macro_f1(y, pred, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05):
    """Point estimate and percentile bootstrap CI of macro-F1 (resampling test/val examples)."""
    (yc, pc), k = _encode(y, pred)
    rng = np.random.default_rng(seed)
    n = len(yc)
    stats = np.array([_macro_f1(yc[i], pc[i], k) for i in (rng.integers(0, n, n) for _ in range(n_boot))])
    return _macro_f1(yc, pc, k), *np.quantile(stats, [alpha / 2, 1 - alpha / 2])


def bootstrap_macro_f1_diff(y, pred_a, pred_b, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05):
    """Paired bootstrap of macro-F1(A) - macro-F1(B): both models are scored on the same resampled examples."""
    (yc, ac, bc), k = _encode(y, pred_a, pred_b)
    rng = np.random.default_rng(seed)
    n = len(yc)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        diffs.append(_macro_f1(yc[i], ac[i], k) - _macro_f1(yc[i], bc[i], k))
    point = _macro_f1(yc, ac, k) - _macro_f1(yc, bc, k)
    return point, *np.quantile(diffs, [alpha / 2, 1 - alpha / 2])


def bootstrap_mean_ci(values, n_boot: int = 10_000, seed: int = 42, alpha: float = 0.05):
    """Percentile bootstrap CI of the mean of a small set of values (e.g. per-seed differences)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
    return float(v.mean()), *np.quantile(means, [alpha / 2, 1 - alpha / 2])


def auc_ovr(y: np.ndarray, s: np.ndarray, k: int) -> np.ndarray:
    """One-vs-rest ROC-AUC per class from integer labels y and a score matrix s (n x k); rank-based (Mann-Whitney)."""
    out = np.full(k, np.nan)
    for c in range(k):
        pos = y == c
        n_pos, n_neg = int(pos.sum()), len(y) - int(pos.sum())
        if n_pos == 0 or n_neg == 0:
            continue
        r = rankdata(s[:, c])  # ties get average ranks
        out[c] = (r[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return out


def macro_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(np.nanmean(auc_ovr(y, s, s.shape[1])))


def bootstrap_macro_auc(y: np.ndarray, s: np.ndarray, n_boot: int = 500, seed: int = 42, alpha: float = 0.05):
    """Point estimate and percentile bootstrap CI of macro one-vs-rest ROC-AUC (resampling examples)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = np.array([macro_auc(y[i], s[i]) for i in (rng.integers(0, n, n) for _ in range(n_boot))])
    return macro_auc(y, s), *np.quantile(vals, [alpha / 2, 1 - alpha / 2])


def pairwise_bootstrap_macro_f1(y: np.ndarray, preds: dict, k: int, n_boot: int = 1000, seed: int = 42):
    """Macro-F1 of every model on the same bootstrap resamples (paired). Returns (names, point estimates, n_boot x m matrix).

    Differences between any two models are then read from the matrix: boot[:, a] - boot[:, b].
    """
    names = list(preds)
    rng = np.random.default_rng(seed)
    n = len(y)
    boot = np.empty((n_boot, len(names)))
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        boot[b] = [_macro_f1(y[i], preds[m][i], k) for m in names]
    point = np.array([_macro_f1(y, preds[m], k) for m in names])
    return names, point, boot


def mcnemar_exact(correct_a, correct_b) -> dict:
    """Exact McNemar test on paired correctness: under H0 the texts where exactly one model is right split 50/50 (two-sided binomial)."""
    a, b = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(min(a_only, b_only), n, 0.5).pvalue)
    return {"a_only_correct": a_only, "b_only_correct": b_only, "p_value": p}
