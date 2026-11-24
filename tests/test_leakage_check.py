"""Splits of the leakage check on a synthetic frame (no database, no model fitting)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import leakage_check as lc  # noqa: E402


def _df(n=2000, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"label": r.choice(["a", "b", "c"], n), "company": r.choice([f"co{i}" for i in range(60)], n),
                         "date_received": pd.Timestamp("2016-01-01") + pd.to_timedelta(r.integers(0, 1000, n), unit="D"), "narrative": "x"})


def test_splits_are_disjoint_and_cover_everything():
    d = _df()
    for f in (lc.split_random, lc.split_group, lc.split_time):
        tr, ho = f(d, 1)
        assert len(set(tr) & set(ho)) == 0 and len(tr) + len(ho) == len(d)
        assert 0.05 < len(ho) / len(d) < 0.2


def test_group_split_shares_no_company_and_time_split_is_ordered():
    d = _df()
    tr, ho = lc.split_group(d, 1)
    assert not set(d.company.iloc[tr]) & set(d.company.iloc[ho])
    tr, ho = lc.split_time(d)
    assert d.date_received.iloc[tr].max() <= d.date_received.iloc[ho].min()
