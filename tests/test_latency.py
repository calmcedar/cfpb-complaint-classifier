import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import latency  # noqa: E402


def test_time_calls_drops_warmup_and_measures_every_text():
    calls = []
    ms = latency.time_calls(calls.append, ["a", "b", "c", "d"], warmup=2)
    assert len(ms) == 4 and len(calls) == 2 + 4 and (ms >= 0).all()


def test_summary_percentiles_are_ordered():
    s = latency.summary(list(range(1, 101)))
    assert s["p50_ms"] <= s["p95_ms"] <= s["p99_ms"] and s["n"] == 100
