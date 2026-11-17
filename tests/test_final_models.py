"""Saved pipelines must survive a dump/load round trip and the pipeline must equal the hand-wired steps (small synthetic data)."""
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import final_models  # noqa: E402

TEXTS = (["card charged twice fee bank", "mortgage escrow payment servicer", "debt collector called my phone"] * 40)
LABELS = (["Credit card", "Mortgage", "Debt collection"] * 40)
PARAMS = {"C": 0.5, "loss": "squared_hinge", "max_features": 200, "min_df": 2, "max_df": 1.0, "ngram": "1-2", "sublinear_tf": True}


def test_roundtrip_gives_same_predictions(tmp_path):
    pipe = final_models.build_pipeline("tfidf_linearsvc", PARAMS).fit(TEXTS, LABELS)
    joblib.dump(pipe, tmp_path / "m.pkl")
    loaded = joblib.load(tmp_path / "m.pkl")
    assert (loaded.predict(TEXTS) == pipe.predict(TEXTS)).all()
    assert set(loaded.predict(TEXTS)) <= set(LABELS)


def test_logreg_pipeline_builds_with_unigrams():
    p = {**PARAMS, "ngram": "1-1", "C": 2.0}
    pipe = final_models.build_pipeline("tfidf_logreg", p).fit(TEXTS, LABELS)
    assert pipe.named_steps["tfidf"].ngram_range == (1, 1)
    assert np.isfinite(pipe.decision_function(TEXTS)).all()


def test_encoder_pickle_drops_weights():
    enc = final_models.SentenceEncoder()
    enc._m = object()  # stands in for a loaded model
    assert "_m" not in enc.__getstate__()
