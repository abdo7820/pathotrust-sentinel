"""Decompose the batched decision path: which stage costs what at B=32/128/1024.

Compares Mahalanobis variants: v2 looped einsum, fast batched einsum,
and a BLAS formulation d_k = rowwise_sum((X-mu_k) @ P * (X-mu_k)).
Writes results/stage_decomp.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
sys.path.insert(0, str(V3.parent / "space-build"))
sys.path.insert(0, str(V3))

from inference_perf.timing import summarize, time_call  # noqa: E402


def maha_blas(mu, P, X):
    X = np.asarray(X, dtype=np.float64)
    out = np.empty((len(X), len(mu)))
    for k, m in enumerate(mu):
        D = X - m
        out[:, k] = np.einsum("ij,ij->i", D @ P, D)
    return out.min(1)


def main():
    from trust_engine_v3.data import load_splits
    from medtrust.ood import Mahalanobis
    splits = load_splits()
    X_train, y_train = splits["train"][0], splits["train"][1]
    X_val = splits["val"][0]
    t0 = time.perf_counter()
    maha = Mahalanobis().fit(X_train.astype(np.float64), y_train)
    print(f"maha fit {time.perf_counter()-t0:.1f}s", flush=True)
    from inference_perf.fast_signals import fast_mahalanobis
    from inference_perf.fast_knn import ExactMatmulKNN
    matmul = ExactMatmulKNN(k=10).fit(X_train)
    saved = np.load(V3 / "trust_engine_v3" / "results" / "logits.npz")
    L = np.asarray(saved["L_val"])
    out = {}
    for B in (32, 128, 1024):
        Xb = X_val[:B]
        Lb = L[:, :B, :]
        row = {}
        for name, fn in (
            ("maha_v2", lambda: maha.score(Xb.astype(np.float64))),
            ("maha_einsum_batched", lambda: fast_mahalanobis(maha.mu, maha.P, Xb)),
            ("maha_blas", lambda: maha_blas(maha.mu, maha.P, Xb)),
            ("knn_matmul", lambda: matmul.kth_distance(Xb)),
            ("fused_signals", lambda: __import__("inference_perf.fast_signals", fromlist=["x"]).fused_logits_signals(Lb, 1.3098)),
        ):
            s = summarize(time_call(fn, n=5, warmup=1), label=name)
            row[name] = dict(mean_ms=s["mean"] * 1000, p95_ms=s["p95"] * 1000)
            print(f"B={B} {name}: mean {s['mean']*1000:.1f} ms", flush=True)
        # correctness of BLAS maha vs v2
        ref = maha.score(Xb.astype(np.float64))
        got = maha_blas(maha.mu, maha.P, Xb)
        row["maha_blas_max_rel_dev"] = float(
            np.max(np.abs(ref - got) / np.maximum(1.0, np.abs(ref))))
        out[f"B{B}"] = row
    (HERE / "results" / "stage_decomp.json").write_text(json.dumps(out, indent=2))
    print("WROTE results/stage_decomp.json", flush=True)


if __name__ == "__main__":
    main()
