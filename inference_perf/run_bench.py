"""End-to-end benchmark runner for #9 (Inference Performance Optimization).

CPU-only, embedding -> report path. Uses staged embeddings + v2 modules
(read-only) + ONE REPRODUCTION MLP head (seed 0, documented recipe).
The 5-seed ensemble is NOT retrained here (that cost 1,555 s in #2);
ensemble signal maths is timed on the SAVED 5-seed logits
(trust_engine_v3/results/logits.npz), and per-member classifier cost
is measured on seed 0 and multiplied (identical architecture).

CRC-VAL is used only for frozen equivalence/decision-flip checks
(1,000-sample subsets), never for tuning or selection.

Writes results/benchmark.json and prints a human-readable summary.
Run:  ./venv/bin/python -m inference_perf.run_bench
"""
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
sys.path.insert(0, str(V3.parent / "space-build"))
sys.path.insert(0, str(V3))

from inference_perf.cache import DiskEmbeddingStore, EmbeddingCache  # noqa: E402
from inference_perf.fast_knn import (ExactMatmulKNN, FaissFlatKNN,  # noqa: E402
                                     FaissHnswKNN, recall_at_k)
from inference_perf.fast_signals import (fast_mahalanobis,  # noqa: E402
                                         fused_logits_signals)
from inference_perf.timing import summarize, time_call  # noqa: E402

RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

rng = np.random.default_rng(7)


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def env_info():
    import sklearn
    import scipy
    import torch
    try:
        import faiss
        faiss_v = faiss.__version__
    except Exception:
        faiss_v = None
    return dict(python=platform.python_version(), cpu=platform.processor(),
                nproc=len(__import__("os").sched_getaffinity(0)),
                torch_threads=torch.get_num_threads(),
                numpy=np.__version__, sklearn=sklearn.__version__,
                scipy=scipy.__version__, torch=str(torch.__version__),
                faiss=faiss_v, peak_rss_gb_start=peak_rss_gb())


def main():
    out = {"env": env_info(), "stages": {}, "cold_start": {}, "nn": {},
           "cache": {}, "batch": {}, "equivalence": {}, "pruned_rule": {}}
    print("ENV:", json.dumps(out["env"], indent=1), flush=True)

    # ---------- 1. Cold start: data load ----------
    from trust_engine_v3.data import load_splits
    t0 = time.perf_counter()
    splits = load_splits()
    t_load = time.perf_counter() - t0
    X_train, y_train, ids_train = splits["train"]
    X_val, y_val, ids_val = splits["val"]
    X_cal, y_cal, ids_cal = splits["calib"]
    X_crc, y_crc, ids_crc = splits["crcval"]
    print(f"load_splits: {t_load:.1f}s  train={X_train.shape} val={X_val.shape} "
          f"crcval={X_crc.shape}  RSS={peak_rss_gb():.2f} GB", flush=True)
    out["cold_start"]["load_splits_s"] = t_load

    # ---------- 2. Cold start: detectors ----------
    from medtrust.ood import KNN, Mahalanobis
    t0 = time.perf_counter()
    knn_exact = KNN(k=10).fit(X_train)
    t_knn_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    maha = Mahalanobis().fit(X_train.astype(np.float64), y_train)
    t_maha_fit = time.perf_counter() - t0
    print(f"KNN fit: {t_knn_fit:.2f}s | Mahalanobis fit: {t_maha_fit:.1f}s "
          f"RSS={peak_rss_gb():.2f} GB", flush=True)
    out["cold_start"]["knn_fit_s"] = t_knn_fit
    out["cold_start"]["mahalanobis_fit_s"] = t_maha_fit

    # ---------- 3. Cold start: single REPRODUCTION head (seed 0) ----------
    from trust_engine_v3.heads import train_ensemble
    t0 = time.perf_counter()
    members = train_ensemble(X_train, y_train, seeds=(0,), verbose=False)
    t_head1 = time.perf_counter() - t0
    print(f"MLP seed0 fit: {t_head1:.1f}s (5-seed ensemble cost in #2: 1555.4 s) "
          f"RSS={peak_rss_gb():.2f} GB", flush=True)
    out["cold_start"]["mlp_single_fit_s"] = t_head1
    out["cold_start"]["mlp_5seed_fit_s_recorded_in_#2"] = 1555.35477567

    # Temperature (single-head) from saved calib logits, seed 0.
    saved_logits = np.load(V3 / "trust_engine_v3" / "results" / "logits.npz")
    saved_sig = np.load(V3 / "trust_engine_v3" / "results" / "signals.npz")
    from medtrust.calibration import TemperatureScaling
    cal_s0 = TemperatureScaling()
    cal_s0.T = float(saved_sig["T_s0"][0])
    cal_ens = TemperatureScaling()
    cal_ens.T = float(saved_sig["T_ens"][0])
    t0 = time.perf_counter()
    _cal_fit = TemperatureScaling().fit(
        np.asarray(saved_logits["L_calib"], dtype=np.float64).mean(0),
        saved_logits["y_calib"])
    t_temp_fit = time.perf_counter() - t0
    print(f"Temperature fit (calib logits): {t_temp_fit:.2f}s  "
          f"T_ens={cal_ens.T:.4f} T_s0={cal_s0.T:.4f}", flush=True)
    out["cold_start"]["temperature_fit_s"] = t_temp_fit
    out["cold_start"]["total_single_head_s"] = t_load + t_knn_fit + t_maha_fit + t_head1 + t_temp_fit
    out["cold_start"]["total_5seed_ensemble_s_est"] = (
        t_load + t_knn_fit + t_maha_fit + 1555.35477567 + t_temp_fit)

    # ---------- 4. Per-stage latencies, single sample (n=100 val) ----------
    head = members[0]
    idx1 = rng.choice(len(X_val), size=100, replace=False)
    X1 = X_val[idx1]
    L_val_saved = np.asarray(saved_logits["L_val"])  # (5, 10002, 9)

    def stage(name, fn, n=100):
        # fn(i) runs the stage for sample i; timed per call.
        times = time_call(lambda: [fn(i) for i in range(20)], n=5, warmup=1)
        # time_call above times 20-sample loops; divide by 20 for per-sample.
        s = summarize([t / 20 for t in times], label=name)
        out["stages"][name] = {**s, "unit": "s per sample"}
        print(f"  single {name}: mean {s['mean']*1000:.2f} ms  "
              f"p50 {s['p50']*1000:.2f}  p95 {s['p95']*1000:.2f}", flush=True)
        return s

    stage("mlp_logits_1member", lambda i: head.logits(X1[i:i + 1]))
    stage("mlp_logits_5member_proxy", lambda i: [head.logits(X1[i:i + 1]) for _ in range(5)])
    stage("fused_signals_5seed_saved_logits",
          lambda i: fused_logits_signals(L_val_saved[:, idx1[i]:idx1[i] + 1, :], cal_ens.T))
    from trust_engine_v3 import signals as S
    stage("original_signals_5seed_saved_logits",
          lambda i: S.ensemble_logits_to_signals(
              L_val_saved[:, idx1[i]:idx1[i] + 1, :], calibrator=cal_ens))
    stage("knn_sklearn_single", lambda i: knn_exact.score(X1[i:i + 1]))
    matmul = ExactMatmulKNN(k=10).fit(X_train)
    stage("knn_matmul_single", lambda i: matmul.kth_distance(X1[i:i + 1]))
    faiss_flat = FaissFlatKNN(k=10).fit(X_train)
    stage("knn_faiss_flat_single", lambda i: faiss_flat.kth_distance(X1[i:i + 1]))
    hnsw = FaissHnswKNN(k=10, ef_search=64).fit(X_train)
    stage("knn_faiss_hnsw_single", lambda i: hnsw.kth_distance(X1[i:i + 1]))
    stage("maha_v2_single", lambda i: maha.score(X1[i:i + 1].astype(np.float64)))
    stage("maha_fast_single",
          lambda i: fast_mahalanobis(maha.mu, maha.P, X1[i:i + 1]))

    # Full single-sample report via the real engine (1 member, T_s0).
    from trust_engine_v3.engine import TrustEngineV3
    from trust_engine_v3 import thresholds as T
    thr = json.loads((V3 / "trust_engine_v3" / "results" / "decide.json").read_text())["thresholds"]
    engine1 = TrustEngineV3([head], cal_s0, {"knn": knn_exact, "maha": maha}, thr)
    times = time_call(lambda: [engine1.report(X1[i]) for i in range(20)], n=5, warmup=1)
    s = summarize([t / 20 for t in times], label="engine_report_1member")
    out["stages"]["engine_report_1member"] = {**s, "unit": "s per sample"}
    print(f"  single engine_report_1member: mean {s['mean']*1000:.1f} ms  "
          f"p50 {s['p50']*1000:.1f}  p95 {s['p95']*1000:.1f}", flush=True)
    # 5-member full report, proxy: 5x the 1-member logits cost is inside
    # batch_decide; single-sample 5-member report timed with the same head
    # called 5 times is not the real engine, so report the honest bound:
    # report_1member + 4 extra member-logits calls.
    extra = out["stages"]["mlp_logits_1member"]["mean"] * 4
    out["stages"]["engine_report_5member_est_s"] = s["mean"] + extra
    print(f"  single engine_report_5member (est: 1-member + 4x logits): "
          f"{(s['mean'] + extra)*1000:.1f} ms", flush=True)

    # ---------- 5. Batched full decision path ----------
    from trust_engine_v3.signals import ensemble_logits_to_signals, ood_scores
    from trust_engine_v3.thresholds import decide

    def original_batch(Xb):
        L = np.stack([head.logits(Xb) for _ in range(5)])  # proxy: same head x5
        sig = ensemble_logits_to_signals(L, calibrator=cal_ens)
        sig.update(ood_scores({"knn": knn_exact, "maha": maha}, Xb))
        sig["pred"] = np.asarray(L, dtype=np.float64).mean(0).argmax(1)
        return decide(sig, thr)[0]

    def fast_batch(Xb):
        L = np.stack([head.logits(Xb) for _ in range(5)])  # same proxy
        from inference_perf.fast_signals import fast_batch_signals
        sig = fast_batch_signals(L, Xb, cal_ens.T,
                                 {"knn": matmul,
                                  "maha_fast": (maha.mu, maha.P)})
        return decide(sig, thr)[0]

    for B in (32, 128, 512, 1024):
        Xb = X_val[:B]
        for name, fn in (("original", original_batch), ("fast", fast_batch)):
            times = time_call(lambda: fn(Xb), n=5, warmup=1)
            sm = summarize(times, label=f"{name}_B{B}")
            per = sm["mean"] * 1000 / B
            out["batch"][f"{name}_B{B}"] = {**sm, "per_sample_ms": per,
                                            "throughput_per_s": B / sm["mean"]}
            print(f"  batch B={B} {name}: {sm['mean']*1000:.1f} ms total, "
                  f"{per:.3f} ms/sample ({B/sm['mean']:.0f}/s)", flush=True)
        o = out["batch"][f"original_B{B}"]["mean"]
        f = out["batch"][f"fast_B{B}"]["mean"]
        out["batch"][f"speedup_B{B}"] = o / f
        print(f"  batch B={B} fast speedup: {o/f:.2f}x", flush=True)

    # Largest comfortable batch (fast path, chunked KNN): RSS check.
    for B in (2048, 4096, 8192):
        Xb = np.tile(X_val[:1024], (B // 1024 + 1, 1))[:B]
        rss0 = peak_rss_gb()
        t0 = time.perf_counter()
        fast_batch(Xb)
        dt = time.perf_counter() - t0
        rss1 = peak_rss_gb()
        out["batch"][f"fast_B{B}_s"] = dt
        out["batch"][f"fast_B{B}_peak_rss_gb"] = rss1
        print(f"  fast B={B}: {dt:.1f}s ({dt/B*1000:.3f} ms/sample) "
              f"peak RSS {rss1:.2f} GB (was {rss0:.2f})", flush=True)

    # ---------- 6. NN-search comparison (val 1000 queries) ----------
    q_idx = rng.choice(len(X_val), size=1000, replace=False)
    Xq = X_val[q_idx]
    c_idx = rng.choice(len(X_crc), size=1000, replace=False)
    Xqc = X_crc[c_idx]
    saved_knn_val = saved_sig["val_knn"][q_idx]
    saved_knn_crc = saved_sig["crcval_knn"][c_idx]

    candidates = {}
    t0 = time.perf_counter(); candidates["matmul"] = ExactMatmulKNN(k=10).fit(X_train)
    out["nn"]["matmul_fit_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); candidates["faiss_flat"] = FaissFlatKNN(k=10).fit(X_train)
    out["nn"]["faiss_flat_fit_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); candidates["faiss_hnsw64"] = FaissHnswKNN(k=10, ef_search=64).fit(X_train)
    out["nn"]["faiss_hnsw64_fit_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); candidates["faiss_hnsw16"] = FaissHnswKNN(k=10, ef_search=16).fit(X_train)
    out["nn"]["faiss_hnsw16_fit_s"] = time.perf_counter() - t0
    print("NN fits (s):", {k: round(v, 2) for k, v in out["nn"].items() if k.endswith("fit_s")}, flush=True)

    # Exact reference indices/scores on the 1000 queries (batched sklearn).
    D_ref, I_ref = knn_exact.nn.kneighbors(Xq)
    ref_score = D_ref[:, -1]
    print(f"exact sklearn ref: max|ref - saved signals knn| = "
          f"{np.max(np.abs(ref_score - saved_knn_val)):.2e}", flush=True)
    out["nn"]["ref_vs_saved_max_dev"] = float(np.max(np.abs(ref_score - saved_knn_val)))

    for name, det in candidates.items():
        # single-query latency (n=50)
        times = time_call(lambda: det.kth_distance(Xq[:1]), n=50, warmup=3)
        s1 = summarize(times, label=f"{name}_single")
        # batch latency (1000 queries)
        times = time_call(lambda: det.kth_distance(Xq), n=5, warmup=1)
        sb = summarize(times, label=f"{name}_batch1000")
        D, I = det.kneighbors(Xq)
        score = D[:, -1]
        rec = recall_at_k(I_ref, I, k=10)
        maxdev = float(np.max(np.abs(score - ref_score)))
        # decision flips: full V3 decide with knn replaced (val 1000)
        sig_full = {k: saved_sig[f"val_{k}"][q_idx] for k in
                    ("conf", "entropy", "margin", "mi", "energy", "maha")}
        sig_full["knn"] = ref_score
        cats_ref, _, _ = decide(sig_full, thr)
        sig_full["knn"] = score
        cats_new, _, _ = decide(sig_full, thr)
        flips_val = int((cats_ref != cats_new).sum())
        # same on CRC-VAL 1000 (frozen check)
        Dc, Ic = det.kneighbors(Xqc)
        score_c = Dc[:, -1]
        sig_c = {k: saved_sig[f"crcval_{k}"][c_idx] for k in
                 ("conf", "entropy", "margin", "mi", "energy", "maha")}
        D_refc, I_refc = knn_exact.nn.kneighbors(Xqc)
        sig_c["knn"] = D_refc[:, -1]
        cats_refc, _, _ = decide(sig_c, thr)
        sig_c["knn"] = score_c
        cats_newc, _, _ = decide(sig_c, thr)
        flips_crc = int((cats_refc != cats_newc).sum())
        rec_c = recall_at_k(I_refc, Ic, k=10)
        maxdev_c = float(np.max(np.abs(score_c - D_refc[:, -1])))
        out["nn"][name] = dict(single_ms={k: v * 1000 for k, v in s1.items()
                                          if isinstance(v, float)},
                               batch1000_ms={k: v * 1000 for k, v in sb.items()
                                             if isinstance(v, float)},
                               per_query_batch_ms=sb["mean"] * 1000 / 1000,
                               recall_at_10=float(rec),
                               max_score_dev=float(maxdev),
                               decision_flips_val_1000=flips_val,
                               decision_flips_crcval_1000=flips_crc,
                               recall_at_10_crcval=float(rec_c),
                               max_score_dev_crcval=float(maxdev_c))
        print(f"  NN {name}: single {s1['mean']*1000:.2f} ms | batch1000 "
              f"{sb['mean']*1000:.0f} ms ({sb['mean']:.3f} ms/q) | "
              f"recall@10 {rec:.4f} | max dev {maxdev:.2e} | "
              f"flips val {flips_val}/1000 crc {flips_crc}/1000", flush=True)

    # ---------- 7. Equivalence: fast vs original full path (val 2000) ----------
    n_eq = 2000
    Xe = X_val[:n_eq]
    Le = L_val_saved[:, :n_eq, :]
    sig_o = ensemble_logits_to_signals(Le, calibrator=cal_ens)
    sig_o.update(ood_scores({"knn": knn_exact, "maha": maha}, Xe))
    sig_o["pred"] = np.asarray(Le, dtype=np.float64).mean(0).argmax(1)
    from inference_perf.fast_signals import fast_batch_signals
    sig_f = fast_batch_signals(Le, Xe, cal_ens.T,
                               {"knn": matmul, "maha_fast": (maha.mu, maha.P)})
    eq = {}
    for k in ("conf", "entropy", "margin", "mi", "energy", "knn", "maha"):
        eq[f"max_abs_dev_{k}"] = float(np.max(np.abs(sig_o[k] - sig_f[k])))
    eq["pred_agreement"] = float((sig_o["pred"] == sig_f["pred"]).mean())
    cats_o, _, _ = decide(sig_o, thr)
    cats_f, _, _ = decide(sig_f, thr)
    eq["category_agreement"] = float((cats_o == cats_f).mean())
    eq["category_flips"] = int((cats_o != cats_f).sum())
    eq["n"] = n_eq
    out["equivalence"] = eq
    print("EQUIVALENCE (val 2000):", json.dumps(eq, indent=1), flush=True)

    # ---------- 8. Cache benchmark ----------
    cache_dir = RESULTS / "cache_store.npz"
    store = DiskEmbeddingStore(cache_dir).build(ids_val[:2000], X_val[:2000])
    mem = EmbeddingCache(capacity=10000)
    for i, iid in enumerate(ids_val[:2000]):
        mem.put(iid, X_val[i])
    # hit: memory dict
    times = time_call(lambda: [mem.get(ids_val[i]) for i in range(50)], n=10, warmup=2)
    s = summarize([t / 50 for t in times], label="cache_mem_hit")
    out["cache"]["mem_hit_ms_per"] = {k: v * 1000 for k, v in s.items() if isinstance(v, float)}
    # miss: fresh disk store object per call (includes np.load of the file)
    def disk_miss():
        st = DiskEmbeddingStore(cache_dir)
        return st.get(ids_val[42])
    times = time_call(disk_miss, n=10, warmup=1)
    s = summarize(times, label="cache_disk_miss_cold")
    out["cache"]["disk_miss_cold_ms"] = {k: v * 1000 for k, v in s.items() if isinstance(v, float)}
    # miss, store already loaded (warm index)
    times = time_call(lambda: store.get(ids_val[42]), n=50, warmup=3)
    s = summarize(times, label="cache_disk_miss_warm")
    out["cache"]["disk_miss_warm_ms"] = {k: v * 1000 for k, v in s.items() if isinstance(v, float)}
    # batch hit
    times = time_call(lambda: mem.get_many(ids_val[:128]), n=10, warmup=2)
    s = summarize(times, label="cache_mem_hit_batch128")
    out["cache"]["mem_hit_batch128_ms"] = {k: v * 1000 for k, v in s.items() if isinstance(v, float)}
    out["cache"]["mem_cost_2000_entries_bytes"] = mem.memory_bytes()
    out["cache"]["mem_cost_per_entry_bytes"] = mem.memory_bytes() / 2000
    out["cache"]["mem_cost_100k_est_MB"] = mem.memory_bytes() / 2000 * 100000 / 1e6
    out["cache"]["disk_store_MB"] = cache_dir.stat().st_size / 1e6
    print("CACHE:", json.dumps(out["cache"], indent=1), flush=True)

    # ---------- 9. Pruned-rule variant (INFORMATIONAL, behaviour change) ----------
    # Drop the dead signals #7 identified (conf contributes nothing,
    # energy redundant, maha near-dead-weight): keep entropy/margin/mi/knn.
    # Thresholds are NOT refit: this measures flips at the frozen operating
    # point, i.e. what a naive "just drop them" change would do.
    for split, prefix in (("val", "val"), ("crcval", "crcval")):
        sig_all = {k: saved_sig[f"{prefix}_{k}"] for k in
                   ("conf", "entropy", "margin", "mi", "energy", "knn", "maha")}
        cats_full, _, _ = decide(sig_all, thr)
        cats_pr, _, _ = decide(sig_all, thr,
                               unc_signals=("entropy", "margin", "mi"),
                               ood_signals=("knn",))
        out["pruned_rule"][split] = dict(
            n=len(cats_full),
            review_rate_full=float((cats_full != "Reliable Prediction").mean()),
            review_rate_pruned=float((cats_pr != "Reliable Prediction").mean()),
            category_flips=int((cats_full != cats_pr).sum()),
            flips_to_reliable=int(((cats_full != "Reliable Prediction") &
                                   (cats_pr == "Reliable Prediction")).sum()),
            flips_from_reliable=int(((cats_full == "Reliable Prediction") &
                                     (cats_pr != "Reliable Prediction")).sum()))
        print(f"PRUNED {split}:", json.dumps(out["pruned_rule"][split]), flush=True)

    out["env"]["peak_rss_gb_end"] = peak_rss_gb()
    (RESULTS / "benchmark.json").write_text(json.dumps(out, indent=2, default=str))
    print("WROTE", RESULTS / "benchmark.json", flush=True)


if __name__ == "__main__":
    main()
