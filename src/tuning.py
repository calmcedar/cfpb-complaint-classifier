"""Hyper-parameter tuning with Optuna for the three shortlisted combinations (train and val only; test is never loaded).

Studies (one per combination): TF-IDF + LinearSVC, TF-IDF + LogReg, bge-small@512 + LinearSVC.
Objective = validation macro-F1. Everything else (train-val gap, AUC, log-loss, recall, timings) is stored next to each
trial but is not optimised. Trial 0 of each study is the stage-1 default configuration, so the gain from tuning is
measured on the same data. Several worker processes share one study through a journal file.

TF-IDF parameters (max_features, min_df, max_df, ngram range, sublinear_tf) are tuned too. To keep that cheap, one
count matrix (1-2-grams, min_df=2) is built once; every configuration is a column selection of it followed by
TfidfTransformer. This reproduces TfidfVectorizer exactly (tests/test_tfidf_subset.py, check_default_parity()).

Convergence rule (agreed with the owner): a study is extended by `step` trials when its best trial was found in the
last 20 % of the trials, up to `cap` trials; every round is logged to reports/tuning_extension_log.csv.

Run:  python src/tuning.py            (all studies; resumable)
      python src/tuning.py --smoke    (tiny end-to-end check on subsamples, separate journal)
"""
import argparse  # CLI
import json  # per-class recall in trial attributes
import math  # trial arithmetic
import time  # timings
import warnings  # convergence warnings are recorded, not printed

import numpy as np  # arrays
import optuna  # hyper-parameter search
import pandas as pd  # result tables
import psutil  # memory use per trial
import scipy.sparse as sp  # sparse count matrices
from optuna.storages import JournalStorage  # multi-process study storage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

import classifier_comparison as cc  # metric helpers shared with stage 1
import features
from common import PROC, REPORTS, SEED, load_split

PRED_DIR = PROC / "tuning_preds"  # val predictions of every trial (gitignored)
COUNT_PATHS = [PROC / f"feat_counts_{s}.npz" for s in ("train", "val")]
ISUNI_PATH = PROC / "feat_counts_isuni.npy"
LOG_PATH = REPORTS / "tuning_extension_log.csv"
RUN_LOG = PROC / "tuning_run.log"  # one line per finished trial (worker stdout does not reach the notebook)
TFIDF_SPACE = {"max_features": [100_000, 200_000, 300_000, 500_000], "min_df": [2, 3, 5, 10],
               "max_df": [0.5, 0.8, 1.0], "ngram": ["1-1", "1-2"], "sublinear_tf": [True, False]}
TFIDF_DEFAULT = {"max_features": 300_000, "min_df": 5, "max_df": 1.0, "ngram": "1-2", "sublinear_tf": True}  # = stage 1


def _tfidf_params(t):
    return {k: t.suggest_categorical(k, v) for k, v in TFIDF_SPACE.items()}


# name -> (feature set, classifier, search space, stage-1 default, first batch size, extension step, cap, worker processes)
STUDIES = {
    "tfidf_svm": dict(feat="tfidf", clf="linear_svm", n0=80, step=40, cap=160, workers=2,
                      space=lambda t: {"C": t.suggest_float("C", 0.03, 1.0, log=True),
                                       "loss": t.suggest_categorical("loss", ["hinge", "squared_hinge"]), **_tfidf_params(t)},
                      default={"C": 1.0, "loss": "squared_hinge", **TFIDF_DEFAULT}),
    "tfidf_lr": dict(feat="tfidf", clf="lr", n0=80, step=40, cap=160, workers=2,
                     space=lambda t: {"C": t.suggest_float("C", 1.0, 32.0, log=True), **_tfidf_params(t)},
                     default={"C": 1.0, **TFIDF_DEFAULT}),
    "bge_svm": dict(feat="bge_small_512", clf="linear_svm", n0=30, step=15, cap=60, workers=2,
                    space=lambda t: {"C": t.suggest_float("C", 0.1, 4.0, log=True),
                                     "loss": t.suggest_categorical("loss", ["hinge", "squared_hinge"])},
                    default={"C": 1.0, "loss": "squared_hinge"}),
}


# ---------- TF-IDF as a column selection of one count matrix ----------
def counts_vectorizer():
    """Same tokenisation as the stage-1 TfidfVectorizer; min_df=2 keeps every term any tuned min_df could need."""
    return CountVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True, strip_accents="unicode", dtype=np.int32)


def build_counts():
    """Fit on train only; cache the count matrices and the unigram mask (gitignored)."""
    if all(p.exists() for p in COUNT_PATHS) and ISUNI_PATH.exists():
        return
    t0 = time.time()
    vec = counts_vectorizer()
    C_tr = vec.fit_transform(load_split("train")["narrative"]).tocsr()
    C_va = vec.transform(load_split("val")["narrative"]).tocsr()
    for p, X in zip(COUNT_PATHS, (C_tr, C_va)):
        sp.save_npz(p, X, compressed=False)
    np.save(ISUNI_PATH, np.array([" " not in t for t in vec.get_feature_names_out()]))
    print(f"counts built in {time.time() - t0:.0f}s, shape {C_tr.shape}, nnz {C_tr.nnz:,}", flush=True)


def select_columns(df, tf, isuni, n_doc, *, max_features, min_df, max_df, ngram):
    """Columns a TfidfVectorizer with these settings would keep (same rule and tie handling as scikit-learn)."""
    mask = np.ones(len(df), bool)
    if ngram == "1-1":
        mask &= isuni
    mask &= df <= max_df * n_doc
    mask &= df >= min_df
    if mask.sum() > max_features:
        idx = np.where(mask)[0]
        keep = (-tf[idx]).argsort()[:max_features]  # identical call to sklearn's _limit_features
        mask = np.zeros(len(df), bool)
        mask[idx[keep]] = True
    return np.where(mask)[0]


def tfidf_from_counts(C_tr, C_va, df, tf, isuni, params):
    cols = select_columns(df, tf, isuni, C_tr.shape[0], max_features=params["max_features"], min_df=params["min_df"],
                          max_df=params["max_df"], ngram=params["ngram"])
    tt = TfidfTransformer(sublinear_tf=params["sublinear_tf"])  # idf fit on train only
    X_tr = tt.fit_transform(C_tr[:, cols].astype(np.float32)).astype(np.float32).tocsr()
    X_va = tt.transform(C_va[:, cols].astype(np.float32)).astype(np.float32).tocsr()
    return X_tr, X_va


def check_default_parity():
    """Compare the stage-1 TF-IDF matrices with the ones rebuilt from counts (default settings)."""
    build_counts()
    d = _data("tfidf", smoke=False)
    X_tr, X_va = tfidf_from_counts(d["ctr"], d["cva"], d["df"], d["tf"], d["isuni"], TFIDF_DEFAULT)
    ref_tr, ref_va = features.get_features("tfidf")
    out = {"shape_equal": X_tr.shape == ref_tr.shape and X_va.shape == ref_va.shape}
    for name, a, b in (("train", X_tr, ref_tr), ("val", X_va, ref_va)):
        diff = abs(a - b)
        out[f"{name}_max_abs_diff"] = float(diff.max()) if diff.nnz else 0.0
    _CACHE.pop(("tfidf", False), None)  # free ~3 GB: the notebook kernel stays alive during the long run
    return out


# ---------- data (loaded once per process) ----------
_CACHE = {}


def _data(feat, smoke):
    key = (feat, smoke)
    if key in _CACHE:
        return _CACHE[key]
    y_tr, y_va = features.labels()
    classes = np.unique(y_tr)
    i_tr, i_va = np.arange(len(y_tr)), np.arange(len(y_va))
    if smoke:  # tiny stratified subsamples, only to test the plumbing
        i_tr, i_va = np.sort(cc._stratified(y_tr, 15_000)), np.sort(cc._stratified(y_va, 5_000))
    d = {"y_tr": np.searchsorted(classes, y_tr[i_tr]), "y_va": np.searchsorted(classes, y_va[i_va]), "classes": classes}
    if feat == "tfidf":
        d["ctr"] = sp.load_npz(COUNT_PATHS[0]).tocsr()[i_tr]
        d["cva"] = sp.load_npz(COUNT_PATHS[1]).tocsr()[i_va]
        V = d["ctr"].shape[1]
        d["df"] = np.bincount(d["ctr"].indices, minlength=V)  # documents containing the term
        d["tf"] = np.bincount(d["ctr"].indices, weights=d["ctr"].data, minlength=V)  # corpus count
        d["isuni"] = np.load(ISUNI_PATH)
    else:
        X_tr, X_va = features.get_features(feat)
        d["X_tr"], d["X_va"] = X_tr[i_tr], X_va[i_va]
    _CACHE[key] = d
    return d


# ---------- one trial ----------
def make_classifier(name, p):
    if name == "linear_svm":
        return LinearSVC(C=p["C"], loss=p["loss"], class_weight="balanced", random_state=SEED)
    return LogisticRegression(C=p["C"], class_weight="balanced", max_iter=300, random_state=SEED)


def evaluate_params(key, p, smoke):
    """Fit one configuration and score it: returns (val macro-F1, metric attributes, validation predictions)."""
    cfg = STUDIES[key]
    d = _data(cfg["feat"], smoke)
    t0 = time.time()
    if cfg["feat"] == "tfidf":
        X_tr, X_va = tfidf_from_counts(d["ctr"], d["cva"], d["df"], d["tf"], d["isuni"], p)
    else:
        X_tr, X_va = d["X_tr"], d["X_va"]
    feat_s = time.time() - t0
    clf = make_classifier(cfg["clf"], p)
    k = len(d["classes"])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t0 = time.time()
        clf.fit(X_tr, d["y_tr"])
        fit_s = time.time() - t0
    not_converged = any("onverge" in str(x.message) for x in w)
    has_proba = hasattr(clf, "predict_proba")
    s_va, s_tr = cc._scores(clf, X_va), cc._scores(clf, X_tr)
    m_tr, _ = cc._metrics(d["y_tr"], s_tr, k, has_proba)
    m_va, (_, rec, _, _) = cc._metrics(d["y_va"], s_va, k, has_proba)
    attrs = {**{f"val_{a}": b for a, b in m_va.items()}, **{f"train_{a}": b for a, b in m_tr.items()},
             "gap_macro_f1": m_tr["macro_f1"] - m_va["macro_f1"], "fit_s": fit_s, "feat_s": feat_s,
             "n_features": int(X_tr.shape[1]), "n_train": int(X_tr.shape[0]), "not_converged": not_converged,
             "recall_per_class": json.dumps([float(x) for x in rec]), "rss_gb": psutil.Process().memory_info().rss / 1e9}
    return m_va["macro_f1"], attrs, s_va.argmax(1).astype("int16")


def _pred_path(key, n, smoke):
    return PRED_DIR / f"{key}{'_smoke' if smoke else ''}__t{n}.npy"


def objective(trial, key, smoke, worker):
    p = STUDIES[key]["space"](trial)
    v, attrs, pred = evaluate_params(key, p, smoke)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(_pred_path(key, trial.number, smoke), pred)
    for a, b in {**attrs, "worker": worker}.items():
        trial.set_user_attr(a, b)
    return v


def repair_missing_preds(smoke=False):
    """Refit completed trials whose validation predictions file is missing (deterministic: same params -> same result)."""
    out = []
    for key in STUDIES:
        for t in get_study(key, smoke).trials:
            if t.state.name == "COMPLETE" and not _pred_path(key, t.number, smoke).exists():
                v, _, pred = evaluate_params(key, t.params, smoke)
                PRED_DIR.mkdir(parents=True, exist_ok=True)
                np.save(_pred_path(key, t.number, smoke), pred)
                out.append({"study": key, "trial": t.number, "recorded_f1": t.value, "refit_f1": v})
                print(f"repaired {key} trial {t.number}: recorded {t.value:.4f}, refit {v:.4f}", flush=True)
    return pd.DataFrame(out)


# ---------- studies and workers ----------
def _storage(smoke):
    path = PROC / ("optuna_smoke.journal" if smoke else "optuna_tuning.journal")
    return JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))


def get_study(key, smoke=False, seed=SEED):
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=15, constant_liar=True)
    return optuna.create_study(study_name=key, storage=_storage(smoke), direction="maximize", sampler=sampler, load_if_exists=True)


def _worker(key, target, smoke, wid, deadline):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = get_study(key, smoke, seed=SEED + 1000 * wid + sum(map(ord, key)) % 997)
    stop = optuna.study.MaxTrialsCallback(target, states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.FAIL))
    left = deadline - time.time()  # wall-clock budget: no new trial is started after the deadline
    n_done = len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.FAIL)))
    if left > 0 and n_done < target:  # re-running a finished study must not add trials (optimize() always starts one)
        study.optimize(lambda t: _logged(t, key, smoke, wid), callbacks=[stop], catch=(Exception,), timeout=left)


def _logged(trial, key, smoke, wid):
    v = objective(trial, key, smoke, wid)
    a = trial.user_attrs
    line = (f"{time.strftime('%H:%M:%S')} {key} trial {trial.number}: val F1 {v:.4f}, gap {a['gap_macro_f1']:.3f}, "
            f"fit {a['fit_s']:.0f}s, feat {a['feat_s']:.0f}s, rss {a['rss_gb']:.1f} GB, {trial.params}")
    print(line, flush=True)
    with open(RUN_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return v


def _extension_needed(study, target, cap):
    done = [t for t in study.trials if t.state.name in ("COMPLETE", "FAIL")]
    best = study.best_trial.number
    late = best >= math.ceil(0.8 * len(done))  # best found in the last 20 % of the trials
    return late and target < cap, len(done), best


def run_all(smoke=False, keys=None, budget_h=7.0):
    """Run every study to its target; extend studies whose best trial is still late (log in LOG_PATH).
    budget_h: wall-clock limit; trials already running when it expires still finish."""
    from joblib import Parallel, delayed  # worker processes
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    deadline = time.time() + budget_h * 3600
    keys = keys or list(STUDIES)
    if "tfidf" in {STUDIES[k]["feat"] for k in keys}:
        build_counts()
    for k in keys:  # trial 0 = stage-1 defaults
        s = get_study(k, smoke)
        if not s.trials:
            s.enqueue_trial(STUDIES[k]["default"])
    n0 = (lambda c: 6 if smoke else c)
    target = {k: n0(STUDIES[k]["n0"]) for k in keys}
    rows, rnd = [], 0
    while True:
        rnd += 1
        jobs = [(k, target[k], smoke, w) for k in keys for w in range(2 if smoke else STUDIES[k]["workers"])]
        for attempt in range(3):  # a crashed worker process (e.g. out of memory) must not end an overnight run
            try:
                Parallel(n_jobs=len(jobs))(delayed(_worker)(*j, deadline) for j in jobs)
                break
            except Exception as e:  # noqa: BLE001 - the journal keeps finished trials, the round is simply repeated
                print(f"round {rnd} attempt {attempt + 1} failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
        grow = {}
        for k in keys:
            s = get_study(k, smoke)
            need, n_done, best = _extension_needed(s, target[k], 12 if smoke else STUDIES[k]["cap"])
            rows.append({"study": k, "round": rnd, "target": target[k], "trials_done": n_done, "best_trial": best,
                         "best_value": s.best_value, "extended": need, "budget_exhausted": time.time() > deadline})
            if need:
                grow[k] = target[k] + (4 if smoke else STUDIES[k]["step"])
        if smoke:  # one round is enough to test the plumbing
            break
        if not grow or time.time() > deadline:
            break
        target.update(grow)
        keys = list(grow)
    log = pd.DataFrame(rows)
    if not smoke:
        old = pd.read_csv(LOG_PATH) if LOG_PATH.exists() else pd.DataFrame()
        pd.concat([old, log]).to_csv(LOG_PATH, index=False)
    return log


def trials_table(smoke=False):
    """All finished trials of all studies, one row each (params + stored metrics)."""
    rows = []
    for key in STUDIES:
        s = get_study(key, smoke)
        for t in s.trials:
            if t.state.name != "COMPLETE":
                continue
            rows.append({"study": key, "trial": t.number, "val_macro_f1": t.value, **{f"p_{a}": b for a, b in t.params.items()},
                         **{a: b for a, b in t.user_attrs.items() if a != "recall_per_class"},
                         "recall_per_class": t.user_attrs.get("recall_per_class")})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    print(run_all(smoke=a.smoke))
    df = trials_table(smoke=a.smoke)
    if not a.smoke:
        df.to_csv(REPORTS / "tuning_trials.csv", index=False)
    print(df.groupby("study").val_macro_f1.agg(["count", "max"]))
