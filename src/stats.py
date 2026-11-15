"""Bootstrap utilities for macro-F1 (reused in the final evaluation phase)."""
import numpy as np  # fast resampling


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
