"""Run every statement in a .sql file against the DuckDB and print the results."""
import sys  # CLI args
from pathlib import Path  # path handling

import duckdb  # SQL engine

import pandas as pd  # pretty-printing of result tables

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "cfpb.duckdb"


def main(sql_file: str) -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    pd.set_option("display.width", 200, "display.max_colwidth", 120, "display.max_rows", 200)
    text = Path(sql_file).read_text(encoding="utf-8")
    # Statements are separated by ';' (no ';' allowed inside strings/comments in our EDA file)
    for stmt in (s.strip() for s in text.split(";")):
        if not stmt or all(l.strip().startswith("--") or not l.strip() for l in stmt.splitlines()):
            continue
        print("\n" + "=" * 100)
        print(stmt)
        print("-" * 100)
        print(con.execute(stmt).df().to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
