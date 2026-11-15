"""Shared helpers: data loading by split IDs, metrics, MLflow setup."""
from pathlib import Path  # OS-independent paths

import duckdb  # source of texts
import mlflow  # experiment tracking
import pandas as pd  # tabular data
from sklearn.metrics import classification_report, f1_score  # evaluation

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "cfpb.duckdb"
PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"


def load_split(name: str, allow_test: bool = False) -> pd.DataFrame:
    """Return complaint_id, label, narrative for a saved split (train/val/test/train_subsample).

    The test split is guarded: only src/evaluate.py (final evaluation, run once) may pass allow_test=True.
    tests/test_test_guard.py enforces this.
    """
    if name == "test" and not allow_test:
        raise PermissionError("The test split is reserved for src/evaluate.py (final evaluation). Use val.")
    ids = pd.read_csv(PROC / f"{name}_ids.csv")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.register("wanted_ids", ids[["complaint_id"]])
    # Only the requested split's texts are read from the database
    texts = con.execute(
        "SELECT d.complaint_id, d.narrative FROM complaints_dedup d JOIN wanted_ids w USING (complaint_id)"
    ).df()
    con.close()
    # Merge keeps the order of the id file, so row order is reproducible
    return ids.merge(texts, on="complaint_id", how="left")


def metrics(y_true, y_pred) -> dict:
    """Primary metric is macro-F1; weighted-F1 reported alongside."""
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "accuracy": float((pd.Series(y_true).values == pd.Series(y_pred).values).mean()),
    }


def per_class_report(y_true, y_pred) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T


def setup_mlflow(experiment: str) -> None:
    """Local tracking: metadata in mlflow.db, artifacts in mlruns/ (both gitignored)."""
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(experiment)
