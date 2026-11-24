"""CFPB complaint classifier service (phase 7, decision D22): TF-IDF + LinearSVC behind a small FastAPI app.

Run locally:  uvicorn --app-dir src api:app --port 8000
Endpoints:    POST /predict  {"text": "..."} -> predicted product and the top-3 classes with raw margins
              GET  /health   -> status and the loaded model
The margins are signed distances to the LinearSVC decision boundaries: they rank the classes, they are NOT probabilities.
The complaint text is never logged or stored (it may contain personal data).
"""
import json  # model metadata
import os  # MODEL_PATH from the environment
from contextlib import asynccontextmanager
from pathlib import Path

import joblib  # saved sklearn pipeline
import numpy as np  # top-k selection
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, field_validator

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).resolve().parents[1] / "models" / "tfidf_linearsvc.pkl"))
MAX_CHARS = 20_000  # protection against huge requests; a service limit, not a property of the data
TOP_K = 3


class PredictRequest(BaseModel):
    text: str = Field(description="Complaint narrative", max_length=MAX_CHARS)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be empty")
        return v


class ClassMargin(BaseModel):
    label: str
    margin: float = Field(description="LinearSVC decision value: higher = closer to this class; not a probability")


class PredictResponse(BaseModel):
    label: str
    top: list[ClassMargin]
    model: str


class Health(BaseModel):
    status: str
    model: str
    n_classes: int


def load_model(path: Path):
    """Pipeline and a short name taken from the metadata file next to it (if present)."""
    pipe = joblib.load(path)
    meta = path.with_suffix(".json")
    name = json.loads(meta.read_text(encoding="utf-8")).get("combination", path.stem) if meta.exists() else path.stem
    return pipe, name


def create_app(model_path: Path = MODEL_PATH) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.pipe, app.state.name = load_model(model_path)  # loaded once; a missing model stops the start
        yield

    app = FastAPI(title="CFPB complaint classifier", version="1.0", lifespan=lifespan)

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        return Health(status="ok", model=request.app.state.name, n_classes=len(request.app.state.pipe.classes_))

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        pipe = request.app.state.pipe
        scores = pipe.decision_function([body.text])[0]
        order = np.argsort(scores)[::-1][:TOP_K]
        top = [ClassMargin(label=str(pipe.classes_[i]), margin=round(float(scores[i]), 4)) for i in order]
        return PredictResponse(label=top[0].label, top=top, model=request.app.state.name)

    return app


app = create_app()
