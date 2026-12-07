"""Re-run of the batched decision path with the BLAS Mahalanobis fix
(fast_batch_signals maha_mode="blas") + optimised single-sample path
(matmul/HNSW KNN + BLAS Maha), with equivalence vs the original engine.

Writes results/batch_rerun.json.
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

from inference_perf.fast_knn import ExactMatmulKNN, FaissHnswKNN  # noqa: E402
from inference_perf.fast_signals import fast_batch_signals  # noqa: E402
from inference_perf.timing import summarize, time_call  # noqa: E402


def main():
    from trust_engine_v3.data import load_splits
    from trust_engine_v3.heads import train_ensemble
    from trust_engine_v3.engine import TrustEngineV3
    from trust_engine_v3.signals import ensemble_logits_to_signals, ood_scores
    from trust_engine_v3.thresholds import decide
    from medtrust.calibration import TemperatureScaling
    from medtrust.ood import KNN, Mahalanobis

    splits = load_splits()
    X_train, y_train = splits["train"][0], splits["train"][1]
    X_val, y_val = splits["val"][0], splits["val"][1]
    saved_sig = np.load(V3 / "trust_engine_v3" / "results" / "signals.npz")
    thr = json.loads((V3 / "trust_engine_v3" / "results" / "decide.json").read_text())["thresholds"]
    cal_ens = TemperatureScaling()
    cal_ens.T = float(saved_sig["T_ens"][0])
    cal_s0 = TemperatureScaling()
    cal_s0.T = float(saved_sig["T_s0"][0])

    t0 = time.perf_counter()
    head = train_ensemble(X_train, y_train, seeds=(0,), verbose=False)[0]
    print(f"head fit {time.perf_counter()-t0:.0f}s", flush=True)
    knn_exact = KNN(k=10).fit(X_train)
    maha = Mahalanobis().fit(X_train.astype(np.float64), y_train)
    matmul = ExactMatmulKNN(k=10).fit(X_train)
    hnsw = FaissHnswKNN(k=10, ef_search=128).fit(X_train)

    def original_batch(Xb):
        L = np.stack([head.logits(Xb) for _ in range(5)])
        sig = ensemble_logits_to_signals(L, calibrator=cal_ens)
        sig.update(ood_scores({"knn": knn_exact, "maha": maha}, Xb))
        sig["pred"] = np.asarray(L, dtype=np.float64).mean(0).argmax(1)
        return decide(sig, thr)[0]

    def fast_blas_batch(Xb):
        L = np.stack([head.logits(Xb) for _ in range(5)])
        sig = fast_batch_signals(L, Xb, cal_ens.T,
                                 {"knn": matmul, "maha_fast": (maha.mu, maha.P)},
                                 maha_mode="blas")
        return decide(sig, thr)[0]

    def fast_hnsw_batch(Xb):
        L = np.stack([head.logits(Xb) for _ in range(5)])
        sig = fast_batch_signals(L, Xb, cal_ens.T,
                                 {"knn": hnsw, "maha_fast": (maha.mu, maha.P)},
                                 maha_mode="blas")
        return decide(sig, thr)[0]

    out = {"batch": {}, "single": {}, "equivalence": {}}
    for B in (32, 128, 512, 1024):
        Xb = X_val[:B]
        for name, fn in (("original", original_batch),
                         ("fast_blas", fast_blas_batch),
                         ("fast_hnsw128_blas", fast_hnsw_batch)):
            s = summarize(time_call(lambda: fn(Xb), n=5, warmup=1), label=f"{name}_B{B}")
            out["batch"][f"{name}_B{B}"] = dict(mean_s=s["mean"], p50_s=s["p50"],
                                               p95_s=s["p95"],
                                               per_sample_ms=s["mean"] * 1000 / B)
            print(f"B={B} {name}: {s['mean']*1000:.0f} ms "
                  f"({s['mean']*1000/B:.3f} ms/sample)", flush=True)
        o = out["batch"][f"original_B{B}"]["mean_s"]
        out["batch"][f"speedup_blas_B{B}"] = o / out["batch"][f"fast_blas_B{B}"]["mean_s"]
        out["batch"][f"speedup_hnsw_B{B}"] = o / out["batch"][f"fast_hnsw128_blas_B{B}"]["mean_s"]
        print(f"B={B} speedups: BLAS {out['batch'][f'speedup_blas_B{B}']:.2f}x, "
              f"HNSW {out['batch'][f'speedup_hnsw_B{B}']:.2f}x", flush=True)

    # Equivalence of fast_blas vs original on val 2000 (categories).
    Xe = X_val[:2000]
    cats_o = original_batch(Xe)
    cats_f = fast_blas_batch(Xe)
    cats_h = fast_hnsw_batch(Xe)
    out["equivalence"] = dict(
        n=2000,
        flips_blas=int((cats_o != cats_f).sum()),
        flips_hnsw128=int((cats_o != cats_h).sum()))
    print("EQUIV:", out["equivalence"], flush=True)

    # Optimised single-sample path: 1-member logits + fused signals +
    # HNSW128 KNN + BLAS Maha + decide, timed per call (n=100).
    engine1 = TrustEngineV3([head], cal_s0, {"knn": knn_exact, "maha": maha}, thr)
    rng = np.random.default_rng(7)
    idx = rng.choice(len(X_val), size=100, replace=False)
    X1 = X_val[idx]
    from inference_perf.fast_signals import (fast_mahalanobis_blas,
                                            fused_logits_signals)

    def fast_single(i):
        x = X1[i:i + 1]
        L = head.logits(x)[None, :, :]
        sig = fused_logits_signals(L, cal_s0.T)
        sig["knn"] = hnsw.kth_distance(x)
        sig["maha"] = fast_mahalanobis_blas(maha.mu, maha.P, x)
        sig["pred"] = L.mean(0).argmax(1)
        return decide(sig, thr)[0]

    times = time_call(lambda: [fast_single(i) for i in range(20)], n=5, warmup=1)
    s = summarize([t / 20 for t in times], label="fast_single_1member")
    out["single"]["fast_1member_ms"] = {k: v * 1000 for k, v in s.items()
                                        if isinstance(v, float)}
    times = time_call(lambda: [engine1.report(X1[i]) for i in range(20)], n=5, warmup=1)
    s = summarize([t / 20 for t in times], label="orig_single_1member")
    out["single"]["orig_1member_ms"] = {k: v * 1000 for k, v in s.items()
                                        if isinstance(v, float)}
    out["single"]["speedup"] = (out["single"]["orig_1member_ms"]["mean"] /
                                out["single"]["fast_1member_ms"]["mean"])
    print("SINGLE fast vs orig (ms):",
          out["single"]["fast_1member_ms"]["mean"],
          out["single"]["orig_1member_ms"]["mean"],
          "speedup", out["single"]["speedup"], flush=True)
    # Decision agreement fast-single vs engine on the same 100 samples.
    cats_fast = np.array([fast_single(i)[0] for i in range(100)])
    cats_orig = np.array([engine1.report(X1[i])["status"] for i in range(100)])
    out["single"]["decision_agreement_100"] = float((cats_fast == cats_orig).mean())
    print("single decision agreement:", out["single"]["decision_agreement_100"], flush=True)

    (HERE / "results" / "batch_rerun.json").write_text(json.dumps(out, indent=2))
    print("WROTE results/batch_rerun.json", flush=True)


if __name__ == "__main__":
    main()
