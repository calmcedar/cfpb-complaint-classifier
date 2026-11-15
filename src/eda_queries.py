"""EDA queries used by notebooks/01_eda.ipynb (logic lives here; the notebook only calls and plots)."""
import duckdb  # SQL engine
import pandas as pd  # result tables

from common import DB_PATH


def connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(DB_PATH), read_only=True)


def dataset_sizes(con) -> pd.DataFrame:
    df = con.sql("""
        SELECT (SELECT count(*) FROM raw_complaints)   AS all_complaints,
               (SELECT count(*) FROM complaints)       AS with_narrative,
               (SELECT count(*) FROM complaints_dedup) AS final_after_mapping_and_dedup
    """).df()
    df["share_with_narrative_pct"] = (100 * df.with_narrative / df.all_complaints).round(1)
    return df


def monthly_by_era(con) -> pd.DataFrame:
    """Monthly complaint counts split by label era (before / from the 2017-04-23 taxonomy switch)."""
    df = con.sql("""
        SELECT date_trunc('month', date_received) AS month,
               CASE WHEN date_received < DATE '2017-04-23' THEN 'old' ELSE 'new' END AS era,
               count(*) AS n
        FROM complaints GROUP BY 1, 2 ORDER BY 1
    """).df()
    return df.pivot(index="month", columns="era", values="n").fillna(0)


def product_first_last(con) -> pd.DataFrame:
    return con.sql("""
        SELECT product, count(*) AS n, min(date_received) AS first_seen, max(date_received) AS last_seen
        FROM complaints GROUP BY product ORDER BY first_seen, n DESC
    """).df()


def final_class_balance(con) -> pd.DataFrame:
    df = con.sql("SELECT label, count(*) AS n FROM complaints_dedup GROUP BY label ORDER BY n").df()
    df["pct"] = 100 * df.n / df.n.sum()
    return df


def word_counts(con) -> pd.Series:
    return con.sql(r"""
        SELECT length(regexp_split_to_array(narrative, '\s+')) AS n_words FROM complaints_dedup
    """).df()["n_words"]


def duplicate_summary(con) -> pd.DataFrame:
    return con.sql(r"""
        WITH norm AS (SELECT product, lower(regexp_replace(narrative, '\s+', ' ', 'g')) AS t FROM complaints),
        g AS (SELECT t, count(*) n, count(DISTINCT product) np FROM norm GROUP BY t HAVING count(*) > 1)
        SELECT count(*) AS duplicated_texts, sum(n) AS rows_in_duplicates, max(n) AS max_copies,
               count(*) FILTER (WHERE np > 1) AS texts_with_different_raw_products
        FROM g
    """).df()
