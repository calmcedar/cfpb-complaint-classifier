"""Helpers for the error analysis of notebook 05 (validation split only; the test split is never opened here)."""
import duckdb  # dates and companies of the val complaints
import numpy as np  # arrays
import pandas as pd  # tables

from common import DB_PATH, SEED, load_split
import stats

TAXONOMY_SWITCH = pd.Timestamp("2017-04-23")  # old product labels end, new ones start (README, finding 1)


def val_frame() -> pd.DataFrame:
    """Val rows (id-file order) with label, narrative, date_received and company."""
    val = load_split("val")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.register("ids", val[["complaint_id"]])
    extra = con.execute("SELECT d.complaint_id, d.date_received, d.company FROM complaints_dedup d JOIN ids USING (complaint_id)").df()
    con.close()
    out = val.merge(extra, on="complaint_id", how="left")
    out["date_received"] = pd.to_datetime(out["date_received"])
    return out


def per_class_table(y, pred, classes, n_boot=500) -> pd.DataFrame:
    """Precision, recall, F1 and support per class; the F1 gets a 95 % bootstrap CI."""
    y, pred = np.asarray(y), np.asarray(pred)
    rng = np.random.default_rng(SEED)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    rows = []
    for c in classes:
        def f1(i):
            tp = ((y[i] == c) & (pred[i] == c)).sum()
            fp = ((y[i] != c) & (pred[i] == c)).sum()
            fn = ((y[i] == c) & (pred[i] != c)).sum()
            return 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        full = np.arange(len(y))
        boots = [f1(i) for i in idx]
        tp = ((y == c) & (pred == c)).sum()
        rows.append({"class": c, "support": int((y == c).sum()), "precision": tp / max((pred == c).sum(), 1),
                     "recall": tp / max((y == c).sum(), 1), "f1": f1(full),
                     "f1_ci_lo": np.quantile(boots, 0.025), "f1_ci_hi": np.quantile(boots, 0.975)})
    return pd.DataFrame(rows)


def confusion(y, pred, classes) -> pd.DataFrame:
    """Row-normalised confusion matrix: share of each true class predicted as each class."""
    cm = pd.crosstab(pd.Categorical(y, classes), pd.Categorical(pred, classes), dropna=False)
    return cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0)


def top_confusions(y, pred, k=10) -> pd.DataFrame:
    """Most frequent (true -> predicted) error pairs with counts and the share of all errors."""
    wrong = pd.DataFrame({"true": np.asarray(y), "predicted": np.asarray(pred)})
    wrong = wrong[wrong.true != wrong.predicted]
    t = wrong.value_counts().head(k).rename("errors").reset_index()
    t["share_of_errors"] = t.errors / len(wrong)
    return t


def slice_table(df, col, y="label", pred="pred", n_boot=300) -> pd.DataFrame:
    """Accuracy and macro-F1 (95 % bootstrap CI) per value of a slice column."""
    rows = []
    for key, g in df.groupby(col, observed=True):
        f1, lo, hi = stats.bootstrap_macro_f1(g[y].to_numpy(), g[pred].to_numpy(), n_boot=n_boot)
        rows.append({col: key, "n": len(g), "accuracy": float((g[y] == g[pred]).mean()), "macro_f1": f1, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def top_terms(pipe, classes, n=10) -> pd.DataFrame:
    """Highest-weight terms per class of a linear model on a TF-IDF pipeline (words, not complaint texts)."""
    names = pipe.named_steps["tfidf"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_
    cls = list(pipe.named_steps["clf"].classes_)
    return pd.DataFrame({c: names[np.argsort(-coef[cls.index(c)])[:n]] for c in classes})


def error_examples(df, true, predicted, n=3, width=350) -> pd.DataFrame:
    """A few misclassified complaints for one (true -> predicted) pair, truncated; the CFPB data is public and already masked."""
    g = df[(df.label == true) & (df.pred == predicted)]
    g = g.sample(min(n, len(g)), random_state=SEED)
    return pd.DataFrame({"true": true, "predicted": predicted, "date": g.date_received.dt.date,
                         "text": g.narrative.str.slice(0, width) + "…"})
