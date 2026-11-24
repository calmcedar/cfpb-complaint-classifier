"""API contract tests with a tiny synthetic model, plus a smoke test with the real model when it is present locally."""
import json
import sys
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import api  # noqa: E402

TEXTS = ["card charged twice fee bank", "mortgage escrow payment servicer", "debt collector called my phone", "student loan servicer payment"] * 20
LABELS = ["Credit card", "Mortgage", "Debt collection", "Student loan"] * 20


@pytest.fixture()
def client(tmp_path):
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LinearSVC())]).fit(TEXTS, LABELS)
    path = tmp_path / "m.pkl"
    joblib.dump(pipe, path)
    (tmp_path / "m.json").write_text(json.dumps({"combination": "test model"}))
    with TestClient(api.create_app(path)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "model": "test model", "n_classes": 4}


def test_predict_returns_label_and_sorted_top3(client):
    r = client.post("/predict", json={"text": "my mortgage escrow payment is wrong"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "Mortgage" and body["top"][0]["label"] == body["label"] and body["model"] == "test model"
    margins = [t["margin"] for t in body["top"]]
    assert len(margins) == 3 and margins == sorted(margins, reverse=True)


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   \n"}, {}, {"text": 5}, {"text": "x" * (api.MAX_CHARS + 1)}])
def test_invalid_input_is_rejected(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_length_limit_is_inclusive(client):
    assert client.post("/predict", json={"text": "a" * api.MAX_CHARS}).status_code == 200


@pytest.mark.skipif(not api.MODEL_PATH.exists(), reason="the saved model is local only (models/*.pkl is gitignored)")
def test_real_model_answers_with_known_classes_for_the_sample_complaints():
    examples = json.loads((ROOT / "examples" / "sample_complaints.json").read_text(encoding="utf-8"))["examples"]
    with TestClient(api.create_app()) as c:
        classes = {t["label"] for t in c.post("/predict", json={"text": examples[0]["text"]}).json()["top"]}
        assert len(examples) == 18 and len(classes) == 3
        for e in examples:
            r = c.post("/predict", json={"text": e["text"]}).json()
            assert r["label"] in {x["intended_class"] for x in examples}
