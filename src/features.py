"""Feature sets for the classifier comparison (train and val only; test is never featurized here).

All sets are built once and cached in data/processed (gitignored). Fitting steps (TF-IDF vocabulary, SVD) use train only.
"""
import time  # timing prints

import numpy as np  # dense arrays
import pandas as pd  # label files
import scipy.sparse as sp  # sparse TF-IDF
import torch  # device selection
from sentence_transformers import SentenceTransformer  # embedding models
from sklearn.decomposition import TruncatedSVD  # dense projection of TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer  # sparse text features

from common import PROC, SEED, load_split

SVD_DIM = 256
# name -> (kind, cache stem, hf model id, max_seq_length); bge cache is shared with src/train_embeddings.py
EMBEDDINGS = {
    "bge_small_512": ("emb_bge_small", "BAAI/bge-small-en-v1.5", 512),
    "minilm_512": ("emb_minilm_512", "sentence-transformers/all-MiniLM-L6-v2", 512),
    "minilm_256": ("emb_minilm_256", "sentence-transformers/all-MiniLM-L6-v2", 256),
}
FEATURE_SETS = ["tfidf", "tfidf_svd256", *EMBEDDINGS]
SPARSE = {"tfidf"}  # sets that stay sparse (tree models cannot use them)


def labels() -> tuple[np.ndarray, np.ndarray]:
    """Train and val labels in the same row order as load_split (the id files are the single source of order)."""
    return tuple(pd.read_csv(PROC / f"{s}_ids.csv")["label"].to_numpy() for s in ("train", "val"))


def _tfidf():
    paths = [PROC / f"feat_tfidf_{s}.npz" for s in ("train", "val")]
    if all(p.exists() for p in paths):
        return [sp.load_npz(p).tocsr() for p in paths]
    train, val = load_split("train"), load_split("val")
    t0 = time.time()
    # Same vectorizer as src/train_tfidf.py; vocabulary is fit on train only
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=300_000, sublinear_tf=True,
                          lowercase=True, strip_accents="unicode", dtype="float32")
    X_tr, X_va = vec.fit_transform(train["narrative"]), vec.transform(val["narrative"])
    for p, X in zip(paths, (X_tr, X_va)):
        sp.save_npz(p, X, compressed=False)
    print(f"tfidf built in {time.time() - t0:.0f}s, shape {X_tr.shape}")
    return X_tr.tocsr(), X_va.tocsr()


def _svd():
    paths = [PROC / f"feat_tfidf_svd{SVD_DIM}_{s}.npy" for s in ("train", "val")]
    if all(p.exists() for p in paths):
        return [np.load(p) for p in paths]
    X_tr, X_va = _tfidf()
    t0 = time.time()
    svd = TruncatedSVD(n_components=SVD_DIM, random_state=SEED)  # fit on train only
    Z_tr, Z_va = svd.fit_transform(X_tr).astype("float32"), svd.transform(X_va).astype("float32")
    for p, Z in zip(paths, (Z_tr, Z_va)):
        np.save(p, Z)
    print(f"svd built in {time.time() - t0:.0f}s, explained variance {svd.explained_variance_ratio_.sum():.3f}")
    return Z_tr, Z_va


def _embed(name: str):
    stem, model_id, max_len = EMBEDDINGS[name]
    paths = [PROC / f"{stem}_{s}.npy" for s in ("train", "val")]
    if all(p.exists() for p in paths):
        return [np.load(p) for p in paths]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_id, device=device)
    model.max_seq_length = max_len
    if device == "cuda":
        model.half()  # fp16, as in the baseline embeddings
    out = []
    for split, p in zip(("train", "val"), paths):
        t0 = time.time()
        texts = load_split(split)["narrative"].tolist()
        arr = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype("float32")
        np.save(p, arr)
        print(f"{name} {split}: {arr.shape} in {time.time() - t0:.0f}s")
        out.append(arr)
    return out


def get_features(name: str):
    """Return (X_train, X_val) for a feature set (building and caching it on first use)."""
    if name == "tfidf":
        return _tfidf()
    if name == "tfidf_svd256":
        return _svd()
    return _embed(name)


if __name__ == "__main__":
    for n in FEATURE_SETS:
        Xt, Xv = get_features(n)
        print(n, Xt.shape, Xv.shape)
