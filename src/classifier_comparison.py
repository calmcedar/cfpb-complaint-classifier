"""Stage 1 of the classifier comparison: feature set x classifier grid with default-ish settings.

Question: which feature/classifier combination is worth tuning? Train and val only (test is never loaded).
Per cell: macro-F1, macro-AUC (one-vs-rest), log-loss, macro-recall on train and val (train-val gap shows overfit),
95% bootstrap CIs on val, timings. Recall is informational (rare-class picture), not an optimisation target.
Results: reports/classifier_grid.csv, reports/classifier_grid_per_class.csv; val predictions/scores are cached for the
pairwise bootstrap in notebooks/03_classifier_grid.ipynb.

Run:  python src/classifier_comparison.py                (all cells; resumable)
      python src/classifier_comparison.py --cells bge_small_512/hist_gb
"""
import argparse  # CLI
import json  # per-cell result files
import time  # timings
import warnings  # convergence warnings are recorded, not printed

import mlflow  # experiment tracking
import numpy as np  # arrays
import pandas as pd  # result tables
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

import features
import stats
from common import PROC, REPORTS, SEED, setup_mlflow

CELL_DIR, PRED_DIR = PROC / "grid_cells", PROC / "grid_preds"
PROBE_N, BUDGET_S = 20_000, 900  # fit-time probe size; per-cell budget (a cell projected above it is trained on a subsample)
GB_SAMPLE = 30_000  # classic GradientBoosting is a reference run on a subsample (owner decision)

# Defaults except: class_weight='balanced' (owner decision) and LR max_iter=300 (sklearn's 100 does not converge)
CLASSIFIERS = {
    "lr": lambda: LogisticRegression(C=1.0, class_weight="balanced", max_iter=300, random_state=SEED),
    "linear_svm": lambda: LinearSVC(C=1.0, class_weight="balanced", random_state=SEED),
    "rf": lambda: RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=SEED),
    "hist_gb": lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
    "gb_classic": lambda: GradientBoostingClassifier(random_state=SEED),  # balanced via sample_weight in fit
}
THREADS = {"lr": "BLAS (multi)", "linear_svm": "1 (liblinear)", "rf": "24 (n_jobs=-1)", "hist_gb": "24 (OpenMP)",
           "gb_classic": "1"}
# Trees cannot use 300k sparse features; classic GB runs only on dense sets
CELLS = [(f, c) for f in features.FEATURE_SETS for c in ("lr", "linear_svm", "rf", "hist_gb")
         if not (f in features.SPARSE and c in ("rf", "hist_gb"))]
CELLS += [(f, "gb_classic") for f in features.FEATURE_SETS if f not in features.SPARSE]


def _scores(clf, X):
    """Probabilities when the model has them, otherwise decision-function scores (LinearSVC); column order = clf.classes_."""
    return clf.predict_proba(X) if hasattr(clf, "predict_proba") else clf.decision_function(X)


def _fit(clf_name, X, y):
    clf = CLASSIFIERS[clf_name]()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t0 = time.time()
        if clf_name == "gb_classic":
            clf.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        else:
            clf.fit(X, y)
        fit_s = time.time() - t0
    return clf, fit_s, any("onverge" in str(x.message) for x in w)


def _stratified(y, n, seed=SEED):
    return train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)[0]


def plan_n_train(clf_name, X, y):
    """Time a fit on PROBE_N rows and project linearly to the full train set; subsample if it would exceed BUDGET_S."""
    n = len(y)
    if clf_name == "gb_classic":
        return GB_SAMPLE, None
    idx = _stratified(y, PROBE_N)
    _, probe_s, _ = _fit(clf_name, X[idx], y[idx])
    projected = probe_s * n / PROBE_N
    if projected <= BUDGET_S:
        return n, projected
    return int(BUDGET_S / probe_s * PROBE_N // 1000 * 1000), projected


def _confusion_stats(y, p, k):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp, pred_n, sup = np.diag(cm).astype(float), cm.sum(0), cm.sum(1)
    prec = np.divide(tp, pred_n, out=np.zeros(k), where=pred_n > 0)
    rec = np.divide(tp, sup, out=np.zeros(k), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return prec, rec, f1, sup


def _metrics(y, s, k, has_proba):
    p = s.argmax(1)
    prec, rec, f1, sup = _confusion_stats(y, p, k)
    out = {"macro_f1": float(f1.mean()), "weighted_f1": float((f1 * sup).sum() / sup.sum()),
           "accuracy": float((p == y).mean()), "macro_recall": float(rec.mean()), "macro_auc": stats.macro_auc(y, s),
           "log_loss": float(log_loss(y, s, labels=np.arange(k))) if has_proba else np.nan}
    return out, (prec, rec, f1, sup)


def run_cell(feat, clf_name, cell_dir=None, pred_dir=None, experiment="cfpb-classifier-grid", extra=None):
    """Fit one cell and cache its result. Stage 2 reuses this with its own dirs/experiment and extra row fields."""
    cell_dir, pred_dir = cell_dir or CELL_DIR, pred_dir or PRED_DIR
    cell = f"{feat}/{clf_name}"
    out_json = cell_dir / f"{feat}__{clf_name}.json"
    if out_json.exists():
        print(f"skip {cell} (done)")
        return
    y_tr_all, y_va_all = features.labels()
    classes = np.unique(y_tr_all)
    k = len(classes)
    X_tr, X_va = features.get_features(feat)
    n_tr, projected = plan_n_train(clf_name, X_tr, y_tr_all)
    idx = np.arange(len(y_tr_all)) if n_tr >= len(y_tr_all) else _stratified(y_tr_all, n_tr)
    X_fit, y_fit = X_tr[idx], y_tr_all[idx]
    print(f"{cell}: n_train={len(idx)} (projected full fit {projected if projected is None else round(projected)}s)", flush=True)
    clf, fit_s, not_converged = _fit(clf_name, X_fit, y_fit)
    assert list(clf.classes_) == list(classes)
    y_fit_c, y_va_c = np.searchsorted(classes, y_fit), np.searchsorted(classes, y_va_all)
    t0 = time.time()
    s_va = _scores(clf, X_va)
    predict_s = time.time() - t0
    s_tr = _scores(clf, X_fit)
    has_proba = hasattr(clf, "predict_proba")
    m_tr, _ = _metrics(y_fit_c, s_tr, k, has_proba)
    m_va, (prec, rec, f1, sup) = _metrics(y_va_c, s_va, k, has_proba)
    p_va = s_va.argmax(1)
    f1_pt, f1_lo, f1_hi = stats.bootstrap_macro_f1(y_va_c, p_va)
    auc_pt, auc_lo, auc_hi = stats.bootstrap_macro_auc(y_va_c, s_va)
    auc_c = stats.auc_ovr(y_va_c, s_va, k)
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.save(pred_dir / f"{feat}__{clf_name}_val_pred.npy", p_va.astype("int16"))
    np.save(pred_dir / f"{feat}__{clf_name}_val_scores.npy", s_va.astype("float32"))
    row = {"cell": cell, "features": feat, "classifier": clf_name, "n_train": len(idx), "n_features": X_tr.shape[1],
           "threads": THREADS[clf_name], "fit_s": round(fit_s, 1), "predict_val_s": round(predict_s, 2),
           "projected_full_fit_s": None if projected is None else round(projected), "not_converged": not_converged,
           **{f"train_{a}": b for a, b in m_tr.items()}, **{f"val_{a}": b for a, b in m_va.items()},
           "val_macro_f1_lo": f1_lo, "val_macro_f1_hi": f1_hi, "val_macro_auc_lo": auc_lo, "val_macro_auc_hi": auc_hi,
           "gap_macro_f1": m_tr["macro_f1"] - m_va["macro_f1"], "gap_macro_auc": m_tr["macro_auc"] - m_va["macro_auc"],
           **(extra or {})}
    per_class = [{"cell": cell, "class": c, "val_precision": prec[i], "val_recall": rec[i], "val_f1": f1[i],
                  "val_auc": auc_c[i], "val_support": int(sup[i])} for i, c in enumerate(classes)]
    setup_mlflow(experiment)
    with mlflow.start_run(run_name=cell):
        mlflow.log_params({"features": feat, "classifier": clf_name, "n_train": len(idx), "seed": SEED,
                           **{f"p_{a}": str(b) for a, b in clf.get_params().items()}})
        mlflow.log_metrics({a: float(b) for a, b in row.items()
                            if isinstance(b, (int, float, np.floating)) and not pd.isna(b) and a.startswith(("train_", "val_", "fit_", "gap_"))})
    cell_dir.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"row": row, "per_class": per_class}, default=float))
    print(f"  val macro-F1 {m_va['macro_f1']:.4f} [{f1_lo:.4f}, {f1_hi:.4f}], AUC {m_va['macro_auc']:.4f}, "
          f"train F1 {m_tr['macro_f1']:.4f}, fit {fit_s:.0f}s", flush=True)


def run_reference_parallel(n_jobs: int = 4):
    """Classic GB is single-threaded: run its cells in parallel worker processes (one per dense feature set)."""
    from joblib import Parallel, delayed  # process-based parallelism
    todo = [c for c in CELLS if c[1] == "gb_classic"]
    Parallel(n_jobs=n_jobs)(delayed(run_cell)(f, c) for f, c in todo)


def collect(cell_dir=None, prefix="classifier_grid"):
    """Assemble per-cell result files into the report tables (idempotent)."""
    rows, per_class = [], []
    for f in sorted((cell_dir or CELL_DIR).glob("*.json")):
        d = json.loads(f.read_text())
        rows.append(d["row"])
        per_class += d["per_class"]
    pd.DataFrame(rows).to_csv(REPORTS / f"{prefix}.csv", index=False)
    pd.DataFrame(per_class).to_csv(REPORTS / f"{prefix}_per_class.csv", index=False)
    print(f"collected {len(rows)} cells")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="*", help="e.g. bge_small_512/hist_gb; default: all non-reference cells")
    ap.add_argument("--reference", action="store_true", help="run only the classic-GB reference cells")
    a = ap.parse_args()
    if a.cells:
        todo = [tuple(c.split("/")) for c in a.cells]
    else:
        todo = [c for c in CELLS if (c[1] == "gb_classic") == a.reference]
    for f, c in todo:
        run_cell(f, c)
    collect()
