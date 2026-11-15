"""Pilot logic: compare embedding-model configurations on mini-samples, with uncertainty (several seeds).

Only train and val are used (test is never loaded). Encodings of fixed pools are cached on disk, so every
configuration is evaluated on exactly the same texts and every seed draws the same indices for all configurations (paired design).
"""
import json  # timing cache
import time  # encoding speed

import numpy as np  # arrays
import pandas as pd  # tables
import torch  # device selection
from sentence_transformers import SentenceTransformer  # embedding models
from sklearn.linear_model import LogisticRegression  # classifier on top of embeddings
from sklearn.metrics import f1_score  # evaluation
from sklearn.model_selection import train_test_split  # stratified sampling

from common import PROC, SEED, load_split

POOL_TRAIN, POOL_VAL = 30_000, 10_000  # fixed pools that are encoded once per configuration
N_TRAIN, N_VAL = 6_000, 3_000  # per-seed mini-sample sizes (drawn from the pools)
SEEDS = [SEED + i for i in range(10)]  # 10 sampling seeds: 42..51
# (tag, hf model id, max_seq_length). MiniLM@512 separates the effect of context length from the model itself.
CONFIGS = [
    ("bge-small@512", "BAAI/bge-small-en-v1.5", 512),
    ("MiniLM@512", "sentence-transformers/all-MiniLM-L6-v2", 512),
    ("MiniLM@256", "sentence-transformers/all-MiniLM-L6-v2", 256),
]


def get_pools() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fixed stratified pools drawn from train and val (seed 42)."""
    tr, va = load_split("train"), load_split("val")
    tr, _ = train_test_split(tr, train_size=POOL_TRAIN, stratify=tr["label"], random_state=SEED)
    va, _ = train_test_split(va, train_size=POOL_VAL, stratify=va["label"], random_state=SEED)
    return tr.reset_index(drop=True), va.reset_index(drop=True)


def encode_config(tag: str, model_id: str, max_len: int, tr: pd.DataFrame, va: pd.DataFrame):
    """Encode both pools with one configuration (cached); returns X_tr, X_va and a stats dict."""
    paths = {s: PROC / f"pilot_{tag.replace('@', '_')}_{s}.npy" for s in ("train", "val")}
    meta_path = PROC / f"pilot_{tag.replace('@', '_')}_meta.json"
    if all(p.exists() for p in paths.values()) and meta_path.exists():
        return np.load(paths["train"]), np.load(paths["val"]), json.loads(meta_path.read_text())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_id, device=device)
    model.max_seq_length = max_len
    if device == "cuda":
        model.half()  # fp16 for speed
    # Share of validation-pool texts longer than the context window
    lens = np.array([len(x) for x in model.tokenizer(va["narrative"].tolist())["input_ids"]])
    t0 = time.time()
    enc = lambda texts: model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    X_tr, X_va = enc(tr["narrative"].tolist()), enc(va["narrative"].tolist())
    seconds = time.time() - t0
    meta = {"truncated_share": float((lens > max_len).mean()), "texts_per_second": (len(tr) + len(va)) / seconds,
            "device": device}
    np.save(paths["train"], X_tr)
    np.save(paths["val"], X_va)
    meta_path.write_text(json.dumps(meta))
    return X_tr, X_va, meta


def run_seed(X_tr, y_tr, X_va, y_va, seed: int):
    """Draw a stratified mini-sample with `seed` (same indices for every configuration), fit LR, score on val sample."""
    i_tr, _ = train_test_split(np.arange(len(y_tr)), train_size=N_TRAIN, stratify=y_tr, random_state=seed)
    i_va, _ = train_test_split(np.arange(len(y_va)), train_size=N_VAL, stratify=y_va, random_state=seed)
    clf = LogisticRegression(C=10, class_weight="balanced", max_iter=1000, random_state=SEED)
    clf.fit(X_tr[i_tr], y_tr[i_tr])
    pred = clf.predict(X_va[i_va])
    return {"macro_f1": f1_score(y_va[i_va], pred, average="macro"),
            "weighted_f1": f1_score(y_va[i_va], pred, average="weighted")}, clf
