"""Does the random split flatter the model? Company-grouped and time-ordered hold-outs for TF-IDF + LinearSVC (notebook 10).

Uses train + val only (the test split is not opened). All hold-outs are about 10 % of that pool; the model is the tuned LinearSVC (D14/D16).
"""
import json  # tuned parameters

import duckdb  # company and date of every complaint
import numpy as np  # index arrays
import pandas as pd  # tables
from sklearn.feature_extraction.text import TfidfVectorizer  # company-only baseline
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import final_models
import stats
from common import DB_PATH, ROOT, SEED, load_split

FRAC = 0.1  # share of the pool held out


def pool() -> pd.DataFrame:
    """train + val rows with company and date_received (test is not included)."""
    ids = pd.concat([load_split("train"), load_split("val")], ignore_index=True)
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.register("ids", ids[["complaint_id"]])
    extra = con.execute("SELECT d.complaint_id, d.date_received, d.company FROM complaints_dedup d JOIN ids USING (complaint_id)").df()
    con.close()
    out = ids.merge(extra, on="complaint_id", how="left")
    out["date_received"] = pd.to_datetime(out["date_received"])
    return out


def split_random(df: pd.DataFrame, seed: int):
    """Stratified random hold-out, like the project split."""
    tr, ho = train_test_split(np.arange(len(df)), test_size=FRAC, stratify=df["label"], random_state=seed)
    return tr, ho


def split_group(df: pd.DataFrame, seed: int):
    """Hold-out made of whole companies: no company of the hold-out appears in the training part."""
    tr, ho = next(GroupShuffleSplit(n_splits=1, test_size=FRAC, random_state=seed).split(df, groups=df["company"]))
    return tr, ho


def split_time(df: pd.DataFrame, seed: int = 0):
    """The latest ~10 % of the complaints by date_received are the hold-out, the rest is training (seed unused, kept for a common signature)."""
    order = np.argsort(df["date_received"].to_numpy(), kind="stable")
    cut = int(len(df) * (1 - FRAC))
    return order[:cut], order[cut:]


def linearsvc_params() -> dict:
    return json.loads((ROOT / "models" / "best_params.json").read_text(encoding="utf-8"))["tfidf_linearsvc"]["params"]


def fit_eval(df: pd.DataFrame, tr, ho, text_col: str = "narrative", n_boot: int = 1000) -> dict:
    """Fit the tuned TF-IDF + LinearSVC on df[tr] and score df[ho]; macro-F1 with a bootstrap CI."""
    if text_col == "narrative":
        pipe = final_models.build_pipeline("tfidf_linearsvc", linearsvc_params())
    else:  # company name only: a weak, deliberately simple model that measures how predictive the company is on its own
        pipe = Pipeline([("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2)), ("clf", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED))])
    y_tr, y_ho = df["label"].to_numpy()[tr], df["label"].to_numpy()[ho]
    pipe.fit(df[text_col].fillna("").to_numpy()[tr], y_tr)
    pred = pipe.predict(df[text_col].fillna("").to_numpy()[ho])
    f, lo, hi = stats.bootstrap_macro_f1(y_ho, pred, n_boot=n_boot)
    return {"n_train": len(tr), "n_holdout": len(ho), "macro_f1": f, "ci_lo": lo, "ci_hi": hi,
            "weighted_f1": float(f1_score(y_ho, pred, average="weighted")), "accuracy": float((pred == y_ho).mean()),
            "holdout_from": str(df["date_received"].iloc[ho].min().date()), "holdout_to": str(df["date_received"].iloc[ho].max().date()),
            "companies_in_holdout": int(df["company"].iloc[ho].nunique()),
            "holdout_rows_of_companies_seen_in_train": float(df["company"].iloc[ho].isin(set(df["company"].iloc[tr])).mean())}
