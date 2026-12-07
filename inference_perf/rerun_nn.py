"""Re-run of the NN-search comparison (section 6 of run_bench) after the
HNSW metric fix (METRIC_INNER_PRODUCT; the first run used the L2
default, which corrupted scores while recall@10 stayed ~0.999).

Replicates the exact query subsets of run_bench by replaying its RNG
consumption (idx1 100 draws, then q_idx 1000, then c_idx 1000).
Writes results/nn_rerun.json.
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

from inference_perf.fast_knn import (ExactMatmulKNN, FaissFlatKNN,  # noqa: E402
                                     FaissHnswKNN, recall_at_k)
from inference_perf.timing import summarize, time_call  # noqa: E402


def main():
    from trust_engine_v3.data import load_splits
    from trust_engine_v3.thresholds import decide
    from medtrust.ood import KNN

    splits = load_splits()
    X_train = splits["train"][0]
    X_val = splits["val"][0]
    X_crc = splits["crcval"][0]
    saved_sig = np.load(V3 / "trust_engine_v3" / "results" / "signals.npz")
    thr = json.loads((V3 / "trust_engine_v3" / "results" / "decide.json").read_text())["thresholds"]

    rng = np.random.default_rng(7)
    _ = rng.choice(len(X_val), size=100, replace=False)
    q_idx = rng.choice(len(X_val), size=1000, replace=False)
    c_idx = rng.choice(len(X_crc), size=1000, replace=False)
    Xq, Xqc = X_val[q_idx], X_crc[c_idx]

    knn_exact = KNN(k=10).fit(X_train)
    D_ref, I_ref = knn_exact.nn.kneighbors(Xq)
    D_refc, I_refc = knn_exact.nn.kneighbors(Xqc)

    out = {}
    for name, det in (("matmul", ExactMatmulKNN(k=10)),
                      ("faiss_flat", FaissFlatKNN(k=10)),
                      ("faiss_hnsw64", FaissHnswKNN(k=10, ef_search=64)),
                      ("faiss_hnsw16", FaissHnswKNN(k=10, ef_search=16)),
                      ("faiss_hnsw128", FaissHnswKNN(k=10, ef_search=128))):
        t0 = time.perf_counter()
        det.fit(X_train)
        fit_s = time.perf_counter() - t0
        times = time_call(lambda: det.kth_distance(Xq[:1]), n=50, warmup=3)
        s1 = summarize(times)
        times = time_call(lambda: det.kth_distance(Xq), n=5, warmup=1)
        sb = summarize(times)
        D, I = det.kneighbors(Xq)
        Dc, Ic = det.kneighbors(Xqc)
        score, score_c = D[:, -1], Dc[:, -1]
        sig = {k: saved_sig[f"val_{k}"][q_idx] for k in
               ("conf", "entropy", "margin", "mi", "energy", "maha")}
        sig["knn"] = D_ref[:, -1]
        cats_ref, _, _ = decide(sig, thr)
        sig["knn"] = score
        cats_new, _, _ = decide(sig, thr)
        sig_c = {k: saved_sig[f"crcval_{k}"][c_idx] for k in
                 ("conf", "entropy", "margin", "mi", "energy", "maha")}
        sig_c["knn"] = D_refc[:, -1]
        cats_refc, _, _ = decide(sig_c, thr)
        sig_c["knn"] = score_c
        cats_newc, _, _ = decide(sig_c, thr)
        out[name] = dict(
            fit_s=fit_s,
            single_ms_mean=s1["mean"] * 1000, single_ms_p95=s1["p95"] * 1000,
            batch1000_ms_mean=sb["mean"] * 1000,
            per_query_batch_ms=sb["mean"],
            recall_at_10=float(recall_at_k(I_ref, I, k=10)),
            max_score_dev=float(np.max(np.abs(score - D_ref[:, -1]))),
            decision_flips_val_1000=int((cats_ref != cats_new).sum()),
            recall_at_10_crcval=float(recall_at_k(I_refc, Ic, k=10)),
            max_score_dev_crcval=float(np.max(np.abs(score_c - D_refc[:, -1]))),
            decision_flips_crcval_1000=int((cats_refc != cats_newc).sum()))
        print(name, json.dumps(out[name]), flush=True)

    (HERE / "results" / "nn_rerun.json").write_text(json.dumps(out, indent=2))
    print("WROTE results/nn_rerun.json", flush=True)


if __name__ == "__main__":
    main()
