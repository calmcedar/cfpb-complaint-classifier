"""The tuning code rebuilds TF-IDF variants by selecting columns of one count matrix; it must equal TfidfVectorizer."""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tuning  # noqa: E402


def _corpus(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    words = np.array([f"w{i}" for i in range(400)])
    p = 1 / np.arange(1, 401)
    p /= p.sum()  # Zipf-like word frequencies, so min_df / max_df / max_features all matter
    return [" ".join(rng.choice(words, size=rng.integers(5, 40), p=p)) for _ in range(n)]


@pytest.mark.parametrize("cfg", [
    dict(max_features=300, min_df=5, max_df=1.0, ngram="1-2", sublinear_tf=True),
    dict(max_features=100, min_df=2, max_df=0.5, ngram="1-2", sublinear_tf=False),
    dict(max_features=200, min_df=10, max_df=0.8, ngram="1-1", sublinear_tf=True),
    dict(max_features=10_000, min_df=3, max_df=1.0, ngram="1-1", sublinear_tf=False),
])
def test_matches_tfidf_vectorizer(cfg):
    texts = _corpus()
    ng = (1, 1) if cfg["ngram"] == "1-1" else (1, 2)
    ref = TfidfVectorizer(ngram_range=ng, min_df=cfg["min_df"], max_df=cfg["max_df"], max_features=cfg["max_features"],
                          sublinear_tf=cfg["sublinear_tf"], dtype=np.float32)
    X_ref = ref.fit_transform(texts[:1200])
    V_ref = ref.transform(texts[1200:])
    cv = CountVectorizer(ngram_range=(1, 2), min_df=2, dtype=np.int32)
    C_tr, C_va = cv.fit_transform(texts[:1200]).tocsr(), cv.transform(texts[1200:]).tocsr()
    names = cv.get_feature_names_out()
    isuni = np.array([" " not in t for t in names])
    df = np.bincount(C_tr.indices, minlength=C_tr.shape[1])
    tf = np.bincount(C_tr.indices, weights=C_tr.data, minlength=C_tr.shape[1])
    X, V = tuning.tfidf_from_counts(C_tr, C_va, df, tf, isuni, cfg)
    cols = tuning.select_columns(df, tf, isuni, C_tr.shape[0], max_features=cfg["max_features"], min_df=cfg["min_df"],
                                 max_df=cfg["max_df"], ngram=cfg["ngram"])
    assert list(names[cols]) == list(ref.get_feature_names_out())  # same vocabulary, same order
    assert np.allclose(X.toarray(), X_ref.toarray(), atol=1e-5)
    assert np.allclose(V.toarray(), V_ref.toarray(), atol=1e-5)
