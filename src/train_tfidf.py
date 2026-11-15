"""Baseline 1: TF-IDF + LogisticRegression (class_weight='balanced'). Tuned on val only."""
import time  # fit timing

import joblib  # model persistence
import mlflow  # experiment tracking
from sklearn.feature_extraction.text import TfidfVectorizer  # sparse text features
from sklearn.linear_model import LogisticRegression  # linear classifier

from common import REPORTS, ROOT, SEED, load_split, metrics, per_class_report, setup_mlflow

C_GRID = [0.5, 2.0, 8.0]  # regularization strengths compared on val


def main() -> None:
    train, val = load_split("train"), load_split("val")  # test is NOT loaded here
    setup_mlflow("cfpb-baselines")

    # Vectorizer is fit on train only
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=300_000, sublinear_tf=True,
                          lowercase=True, strip_accents="unicode", dtype="float32")
    t0 = time.time()
    X_tr, X_va = vec.fit_transform(train["narrative"]), vec.transform(val["narrative"])
    print(f"vectorized in {time.time() - t0:.0f}s, features={X_tr.shape[1]}")

    best = None
    for C in C_GRID:
        with mlflow.start_run(run_name=f"tfidf_lr_C{C}"):
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=300, random_state=SEED)
            t0 = time.time()
            clf.fit(X_tr, train["label"])
            fit_s = time.time() - t0
            t0 = time.time()
            pred = clf.predict(X_va)
            pred_s = time.time() - t0
            m = metrics(val["label"], pred)
            mlflow.log_params({"model": "tfidf+logreg", "C": C, "ngram": "1-2", "min_df": 5,
                               "max_features": 300_000, "class_weight": "balanced", "seed": SEED,
                               "train_rows": len(train)})
            mlflow.log_metrics({f"val_{k}": v for k, v in m.items()})
            mlflow.log_metrics({"fit_seconds": fit_s, "val_predict_ms_per_1k": 1000 * pred_s / len(val) * 1000})
            print(f"C={C}: " + ", ".join(f"{k}={v:.4f}" for k, v in m.items()) + f" (fit {fit_s:.0f}s)")
            if best is None or m["macro_f1"] > best[0]:
                best = (m["macro_f1"], C, clf, pred)

    # Save best model (chosen on val macro-F1) and its per-class report
    _, C, clf, pred = best
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vec, "model": clf}, ROOT / "models" / "tfidf_lr.joblib")
    rep = per_class_report(val["label"], pred)
    rep.to_csv(REPORTS / "val_per_class_tfidf_lr.csv")
    print(f"best C={C}\n{rep.round(3).to_string()}")


if __name__ == "__main__":
    main()
