"""Baseline 2: bge-small-en-v1.5 sentence embeddings + LogisticRegression (class_weight='balanced').

Embeddings are cached on disk. Only train and val are embedded here; test is embedded in the final evaluation phase.
"""
import time  # timing

import joblib  # model persistence
import mlflow  # experiment tracking
import numpy as np  # cached arrays
import torch  # device selection
from sentence_transformers import SentenceTransformer  # embedding model
from sklearn.linear_model import LogisticRegression  # classifier

from common import PROC, REPORTS, ROOT, SEED, load_split, metrics, per_class_report, setup_mlflow

MODEL, MAX_LEN = "BAAI/bge-small-en-v1.5", 512  # chosen in the pilot (src/compare_embeddings.py)
C_GRID = [1.0, 10.0, 100.0]  # compared on val only


def embed(split: str, texts: list[str], model: SentenceTransformer) -> np.ndarray:
    cache = PROC / f"emb_bge_small_{split}.npy"
    if cache.exists():
        return np.load(cache)
    t0 = time.time()
    # Sort by length inside encode() is automatic in sentence-transformers; batches of 64, fp16 on GPU
    arr = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype("float32")
    np.save(cache, arr)
    print(f"embedded {split}: {arr.shape} in {time.time() - t0:.0f}s")
    return arr


def main() -> None:
    train, val = load_split("train"), load_split("val")  # test NOT loaded
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL, device=device)
    model.max_seq_length = MAX_LEN
    if device == "cuda":
        model.half()
    X_tr = embed("train", train["narrative"].tolist(), model)
    X_va = embed("val", val["narrative"].tolist(), model)
    setup_mlflow("cfpb-baselines")

    best = None
    for C in C_GRID:
        with mlflow.start_run(run_name=f"bge_small_lr_C{C}"):
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000, random_state=SEED)
            t0 = time.time()
            clf.fit(X_tr, train["label"])
            fit_s = time.time() - t0
            pred = clf.predict(X_va)
            m = metrics(val["label"], pred)
            mlflow.log_params({"model": f"{MODEL}+logreg", "C": C, "max_seq_length": MAX_LEN,
                               "class_weight": "balanced", "seed": SEED, "train_rows": len(train)})
            mlflow.log_metrics({f"val_{k}": v for k, v in m.items()})
            mlflow.log_metric("fit_seconds", fit_s)
            print(f"C={C}: " + ", ".join(f"{k}={v:.4f}" for k, v in m.items()) + f" (fit {fit_s:.0f}s)")
            if best is None or m["macro_f1"] > best[0]:
                best = (m["macro_f1"], C, clf, pred)

    _, C, clf, pred = best
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(clf, ROOT / "models" / "bge_small_lr.joblib")
    rep = per_class_report(val["label"], pred)
    rep.to_csv(REPORTS / "val_per_class_bge_small_lr.csv")
    print(f"best C={C}\n{rep.round(3).to_string()}")


if __name__ == "__main__":
    main()
