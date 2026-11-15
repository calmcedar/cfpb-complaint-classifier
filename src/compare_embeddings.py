"""Small pilot: compare embedding models on a stratified mini-sample (train -> LR, evaluated on val only).

Purpose: make the choice of the embedding model data-driven before embedding the full dataset.
"""
import time  # encoding speed

import mlflow  # experiment tracking
import numpy as np  # arrays
import torch  # GPU/CPU selection
from sentence_transformers import SentenceTransformer  # embedding models
from sklearn.linear_model import LogisticRegression  # classifier on top of embeddings
from sklearn.model_selection import train_test_split  # stratified mini-sample

from common import SEED, load_split, metrics, setup_mlflow

N_TRAIN, N_VAL = 6000, 3000  # pilot sizes
# (hf model id, max_seq_length) -- MiniLM@512 isolates the effect of context length from the model itself
CONFIGS = [
    ("BAAI/bge-small-en-v1.5", 512),
    ("sentence-transformers/all-MiniLM-L6-v2", 256),
    ("sentence-transformers/all-MiniLM-L6-v2", 512),
]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Stratified mini-samples; test split is never loaded
    tr = load_split("train")
    va = load_split("val")
    tr, _ = train_test_split(tr, train_size=N_TRAIN, stratify=tr["label"], random_state=SEED)
    va, _ = train_test_split(va, train_size=N_VAL, stratify=va["label"], random_state=SEED)
    setup_mlflow("cfpb-embedding-pilot")

    for name, max_len in CONFIGS:
        model = SentenceTransformer(name, device=device)
        model.max_seq_length = max_len
        if device == "cuda":
            model.half()  # fp16 for speed on the RTX 3060
        tok = model.tokenizer
        # Share of val texts that exceed the context window (will be truncated)
        lens = [len(x) for x in tok(va["narrative"].tolist(), add_special_tokens=True)["input_ids"]]
        trunc = float(np.mean(np.array(lens) > max_len))

        t0 = time.time()
        enc = lambda texts: model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        X_tr, X_va = enc(tr["narrative"].tolist()), enc(va["narrative"].tolist())
        enc_s = time.time() - t0

        clf = LogisticRegression(C=10, class_weight="balanced", max_iter=1000, random_state=SEED)
        clf.fit(X_tr, tr["label"])
        m = metrics(va["label"], clf.predict(X_va))
        with mlflow.start_run(run_name=f"{name.split('/')[-1]}@{max_len}"):
            mlflow.log_params({"model": name, "max_seq_length": max_len, "n_train": N_TRAIN, "n_val": N_VAL,
                               "C": 10, "fp16": device == "cuda", "seed": SEED})
            mlflow.log_metrics({f"val_{k}": v for k, v in m.items()})
            mlflow.log_metrics({"truncated_share": trunc, "encode_seconds": enc_s,
                                "texts_per_second": (N_TRAIN + N_VAL) / enc_s})
        print(f"{name.split('/')[-1]}@{max_len}: macro_f1={m['macro_f1']:.4f} weighted_f1={m['weighted_f1']:.4f} "
              f"truncated={100 * trunc:.1f}% speed={(N_TRAIN + N_VAL) / enc_s:.0f} texts/s")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
