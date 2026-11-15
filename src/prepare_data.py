"""Phase 2: apply target mapping + dedup in SQL, make a fixed stratified train/val/test split."""
from pathlib import Path  # OS-independent paths

import duckdb  # runs the SQL preparation
import pandas as pd  # tabular output
from sklearn.model_selection import train_test_split  # stratified splitting

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "cfpb.duckdb"
OUT = ROOT / "data" / "processed"
SQL_PATH = ROOT / "sql" / "prepare_target.sql"
TRAIN_SUBSAMPLE = 60_000  # stratified train subset for transformer fine-tuning (agreed size may change)


def main() -> None:
    con = duckdb.connect(str(DB_PATH))
    con.execute(SQL_PATH.read_text(encoding="utf-8"))

    # Row accounting through each preparation step
    steps = con.execute("""
        SELECT 'complaints (with narrative)' AS step, count(*) AS n FROM complaints UNION ALL
        SELECT 'after dropping unmapped classes', count(*) FROM complaints_labeled UNION ALL
        SELECT 'texts with conflicting labels (distinct)', count(*) FROM conflicting_texts UNION ALL
        SELECT 'after dedup (final dataset)', count(*) FROM complaints_dedup
    """).df()
    print(steps.to_string(index=False))

    df = con.execute(
        "SELECT complaint_id, date_received, label, narrative FROM complaints_dedup ORDER BY complaint_id"
    ).df()
    con.close()

    # 80/10/10 random stratified split, one split reused by every model
    train, rest = train_test_split(df, test_size=0.20, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=SEED)
    # Stratified subsample of train for the transformer
    sub, _ = train_test_split(train, train_size=TRAIN_SUBSAMPLE, stratify=train["label"], random_state=SEED)

    # Save only IDs + labels (texts stay in DuckDB, which is gitignored)
    parts = {"train": train, "val": val, "test": test, "train_subsample": sub}
    for name, part in parts.items():
        part[["complaint_id", "label"]].sort_values("complaint_id").to_csv(OUT / f"{name}_ids.csv", index=False)

    # Class distribution per split
    dist = pd.DataFrame({n: p["label"].value_counts() for n, p in parts.items()}).fillna(0).astype(int)
    dist = dist.sort_values("train", ascending=False)
    dist.to_csv(ROOT / "reports" / "class_distribution_by_split.csv")
    print(dist.to_string())
    print({n: len(p) for n, p in parts.items()})

    # Leakage check: no id and no text shared between splits
    ids = [set(parts[n]["complaint_id"]) for n in ("train", "val", "test")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "id overlap between splits"
    texts = [set(parts[n]["narrative"].str.lower().str.replace(r"\s+", " ", regex=True)) for n in ("train", "val", "test")]
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2]), "text overlap between splits"
    print("leakage checks passed")


if __name__ == "__main__":
    main()
