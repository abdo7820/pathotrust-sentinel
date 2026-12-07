"""Timing helpers: repeat a callable, summarise with mean/p50/p95."""
import time

import numpy as np


def time_call(fn, n=10, warmup=1):
    """Run fn() `warmup` times (discarded), then `n` timed runs.

    Returns list of seconds (float) per run.
    """
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def summarize(times, label=""):
    """Mean / p50 / p95 / min / max of a list of seconds."""
    a = np.asarray(times, dtype=np.float64)
    return dict(label=label, n=int(len(a)), mean=float(a.mean()),
                p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)),
                min=float(a.min()), max=float(a.max()))


def per_item(summary_dict, batch_size):
    """Per-sample latency (ms) derived from a batch timing summary."""
    return {k: (v * 1000.0 / batch_size if k in ("mean", "p50", "p95", "min", "max") else v)
            for k, v in summary_dict.items()}
