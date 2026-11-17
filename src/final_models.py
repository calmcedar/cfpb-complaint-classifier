"""Train the three tuned combinations on the full train split and save them as one sklearn Pipeline each (text in, label out).

Parameters come from models/best_params.json (committed; exported from the Optuna study of notebook 04).
Only train is used for fitting; val is used for scoring only. The test split is not touched here.
Usage: python src/final_models.py [--export-params] [--only NAME ...]
"""
import argparse  # CLI
import json  # params and metric files
import platform  # python version in the metadata
import time  # timings

import joblib  # pickle with efficient arrays
import numpy as np  # arrays
import pandas as pd  # tuning table
import sklearn  # version in the metadata
from sentence_transformers import SentenceTransformer  # frozen text encoder
from sklearn.base import BaseEstimator, TransformerMixin  # pipeline step protocol
from sklearn.feature_extraction.text import TfidfVectorizer  # sparse features
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from common import REPORTS, ROOT, SEED, load_split

MODELS = ROOT / "models"
PARAMS_PATH = MODELS / "best_params.json"
# name -> (Optuna study, human-readable combination)
COMBOS = {
    "tfidf_linearsvc": ("tfidf_svm", "TF-IDF + LinearSVC"),
    "tfidf_logreg": ("tfidf_lr", "TF-IDF + LogReg"),
    "bge_small_linearsvc": ("bge_svm", "bge-small@512 + LinearSVC"),
}
ENCODER = {"model_id": "BAAI/bge-small-en-v1.5", "max_length": 512}


class SentenceEncoder(BaseEstimator, TransformerMixin):
    """Frozen sentence-transformer as a pipeline step; the weights are not pickled, only the model id (re-downloaded on load)."""

    def __init__(self, model_id=ENCODER["model_id"], max_length=ENCODER["max_length"], batch_size=64):
        self.model_id, self.max_length, self.batch_size = model_id, max_length, batch_size

    def fit(self, X, y=None):
        return self

    def _model(self):
        if getattr(self, "_m", None) is None:
            import torch  # device selection
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            m = SentenceTransformer(self.model_id, device=dev)
            m.max_seq_length = self.max_length
            if dev == "cuda":
                m.half()  # fp16 as in the cached embeddings used for tuning; CPU results differ slightly
            self._m = m
        return self._m

    def transform(self, X):
        return self._model().encode(list(X), batch_size=self.batch_size, normalize_embeddings=True,
                                    show_progress_bar=False).astype("float32")

    def __getstate__(self):
        s = self.__dict__.copy()
        s.pop("_m", None)
        return s


def export_best_params():
    """Write the best trial of every study (from reports/tuning_trials.csv, produced by notebook 04) to models/best_params.json."""
    t = pd.read_csv(REPORTS / "tuning_trials.csv")
    out = {}
    for name, (study, label) in COMBOS.items():
        g = t[t.study == study]
        r = g.loc[g.val_macro_f1.idxmax()]
        p = {c[2:]: r[c] for c in t.columns if c.startswith("p_") and pd.notna(r[c])}
        for k in ("max_features", "min_df"):
            if k in p:
                p[k] = int(p[k])
        p = {k: (v.item() if hasattr(v, "item") else v) for k, v in p.items()}
        out[name] = {"combination": label, "study": study, "trial": int(r["trial"]), "params": p,
                     "tuning_val_macro_f1": float(r.val_macro_f1), "tuning_gap": float(r.gap_macro_f1)}
    MODELS.mkdir(exist_ok=True)
    PARAMS_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _classifier(name, p):
    if name == "tfidf_logreg":
        return LogisticRegression(C=p["C"], class_weight="balanced", max_iter=300, random_state=SEED)
    return LinearSVC(C=p["C"], loss=p["loss"], class_weight="balanced", random_state=SEED)


def build_pipeline(name, p):
    """Unfitted pipeline for one combination; settings match the stage-1 / tuning code."""
    clf = _classifier(name, p)
    if name.startswith("tfidf"):
        ng = (1, 1) if p["ngram"] == "1-1" else (1, 2)
        vec = TfidfVectorizer(ngram_range=ng, min_df=p["min_df"], max_df=p["max_df"], max_features=p["max_features"],
                              sublinear_tf=p["sublinear_tf"], lowercase=True, strip_accents="unicode", dtype="float32")
        return Pipeline([("tfidf", vec), ("clf", clf)])
    return Pipeline([("encoder", SentenceEncoder()), ("clf", clf)])


def _scores(pipe, texts, y):
    pred = pipe.predict(texts)
    return {"macro_f1": float(f1_score(y, pred, average="macro")), "weighted_f1": float(f1_score(y, pred, average="weighted"))}


def train_and_save(name, spec, train=None, val=None):
    """Fit on train, score on train and val, save models/<name>.pkl and models/<name>.json."""
    train = load_split("train") if train is None else train
    val = load_split("val") if val is None else val
    pipe = build_pipeline(name, spec["params"])
    t0 = time.time()
    pipe.fit(train["narrative"], train["label"])
    fit_s = time.time() - t0
    val_m = _scores(pipe, val["narrative"], val["label"])
    # the train score of the embedding model would re-encode 290k texts; it is the same cost as the fit, so it is always computed
    train_m = _scores(pipe, train["narrative"], train["label"])
    MODELS.mkdir(exist_ok=True)
    joblib.dump(pipe, MODELS / f"{name}.pkl", compress=3)
    meta = {**spec, "fit_s": round(fit_s, 1), "val": val_m, "train": train_m, "gap_macro_f1": train_m["macro_f1"] - val_m["macro_f1"],
            "n_train": int(len(train)), "seed": SEED, "sklearn": sklearn.__version__, "python": platform.python_version(),
            "pkl_mb": round((MODELS / f"{name}.pkl").stat().st_size / 1e6, 1)}
    if name.startswith("bge"):
        meta["encoder"] = ENCODER
    (MODELS / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-params", action="store_true", help="re-export models/best_params.json from reports/tuning_trials.csv")
    ap.add_argument("--only", nargs="*", choices=list(COMBOS))
    a = ap.parse_args()
    if a.export_params or not PARAMS_PATH.exists():
        export_best_params()
    params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    train, val = load_split("train"), load_split("val")
    rows = []
    for name in a.only or COMBOS:
        m = train_and_save(name, params[name], train, val)
        rows.append({"model": name, "combination": m["combination"], "val_macro_f1": m["val"]["macro_f1"],
                     "tuning_val_macro_f1": m["tuning_val_macro_f1"], "gap_macro_f1": m["gap_macro_f1"],
                     "fit_s": m["fit_s"], "pkl_mb": m["pkl_mb"]})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(REPORTS / "saved_models.csv", index=False)


if __name__ == "__main__":
    main()
