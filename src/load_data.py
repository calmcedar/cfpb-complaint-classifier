"""Load the CFPB complaints CSV into DuckDB (raw_complaints -> complaints)."""
from pathlib import Path  # path handling independent of OS

import duckdb  # embedded analytical SQL engine, reads CSV directly

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "raw" / "rows.csv"
DB_PATH = ROOT / "data" / "processed" / "cfpb.duckdb"

# Everything is read as VARCHAR first so that no row is lost to type inference;
# explicit types are applied only in the `complaints` table.
RAW_SQL = f"""
CREATE OR REPLACE TABLE raw_complaints AS
SELECT * FROM read_csv('{CSV_PATH.as_posix()}',
    header = true, normalize_names = true, all_varchar = true,
    parallel = false);  -- narratives contain newlines inside quotes
"""

# Only rows with a non-blank narrative; explicit types; only the needed columns.
CLEAN_SQL = """
CREATE OR REPLACE TABLE complaints AS
SELECT
    CAST(complaint_id AS BIGINT)                  AS complaint_id,
    CAST(strptime(date_received, '%m/%d/%Y') AS DATE) AS date_received,
    product,
    subproduct                                    AS sub_product,  -- normalize_names drops the hyphen
    issue,
    company,
    submitted_via,
    trim(consumer_complaint_narrative)            AS narrative
FROM raw_complaints
WHERE consumer_complaint_narrative IS NOT NULL
  AND length(trim(consumer_complaint_narrative)) > 0;
"""


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.execute(RAW_SQL)
    con.execute(CLEAN_SQL)
    # Sanity check: row counts of both tables
    raw_n = con.execute("SELECT count(*) FROM raw_complaints").fetchone()[0]
    clean_n = con.execute("SELECT count(*) FROM complaints").fetchone()[0]
    print(f"raw_complaints: {raw_n:,} rows | complaints (with narrative): {clean_n:,} rows")
    con.close()


if __name__ == "__main__":
    main()
