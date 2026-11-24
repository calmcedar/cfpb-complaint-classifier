"""Per-request latency measurement for the service trade-off table (notebook 09). Validation texts only."""
import time  # perf_counter

import numpy as np  # percentiles


def time_calls(fn, texts, warmup: int = 10) -> np.ndarray:
    """Wall-clock milliseconds of fn(text) for every text, one call at a time (batch size 1); the first calls are warm-up and dropped."""
    for t in texts[:warmup]:
        fn(t)
    out = []
    for t in texts:
        s = time.perf_counter()
        fn(t)
        out.append((time.perf_counter() - s) * 1000)
    return np.asarray(out)


def summary(ms) -> dict:
    ms = np.asarray(ms)
    return {"n": len(ms), "mean_ms": ms.mean(), "p50_ms": np.percentile(ms, 50), "p95_ms": np.percentile(ms, 95), "p99_ms": np.percentile(ms, 99)}
