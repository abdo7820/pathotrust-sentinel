"""Runner for improvement #5 -- Distribution Shift Detection.

Loads the staged phikon2 embeddings + the saved #2 signals, computes:
  A. embedding drift, train -> val (in-dist control) vs train -> CRC-VAL
     (shifted): per-dim shift, Frechet, MMD, per-class drift, KNN-density
     and score-distribution shift (KS / Wasserstein) for the saved signals;
  B. detection sensitivity / false-alarm rates (val vs CRC-VAL) per signal;
  C. LOCO semantic OOD (MUC, STR held out of train);
  D. SYNTHETIC EMBEDDING-LEVEL PROXY corruptions of val embeddings
     (labelled proxy -- NOT image corruption);
  E. batch drift monitoring fitted on calib, evaluated on val batches
     (false-alarm) and CRC-VAL batches (detection);
  F. image-corruption experiment status (BLOCKED -- no raw images).

CRC-VAL is used ONLY as the shifted evaluation distribution; no
threshold is fitted on it. Every val-based number carries the #1
val-optimism caveat (same-slide tiles likely mixed across splits).

Run:  venv/bin/python -m shift_detection.run_shift_detection
Output: shift_detection/results/shift_detection.json (+ printed summary)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "space-build"))

from shift_detection import drift as D  # noqa: E402
from shift_detection.detection import combined_rank_score, detection_metrics  # noqa: E402
from shift_detection.image_corruption import run_image_corruption_experiment  # noqa: E402
from shift_detection.loco import loco_scores  # noqa: E402
from shift_detection.monitoring import DriftMonitor, partition_batches  # noqa: E402
from shift_detection.synthetic_corruption import corrupt_embeddings  # noqa: E402
from trust_engine_v3.data import CLASSES, load_splits  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"
SIGNALS = Path(__file__).resolve().parent.parent / "trust_engine_v3" / "results" / "signals.npz"
SEED = 0


def _t(t0, label):
    print(f"[{time.time() - t0:7.1f}s] {label}", flush=True)


def main():
    t0 = time.time()
    out = {"seed": SEED, "val_optimism_caveat": (
        "Val metrics are optimistic: #1 found no material leakage but "
        "slide-level disjointness cannot be proven (100K tiles from 86 "
        "slides, image-level split). Only CRC-VAL is a clean estimate."),
        "crcval_role": "shifted evaluation distribution ONLY; no threshold fitted on it."}
    _t(t0, "loading splits + signals")
    splits = load_splits()
    X_train, y_train, _ = splits["train"]
    X_val, y_val, _ = splits["val"]
    X_cal, y_cal, _ = splits["calib"]
    X_crc, y_crc, _ = splits["crcval"]
    sig = np.load(SIGNALS)
    rng = np.random.default_rng(SEED)
    train_std = X_train.std(0)

    # ------------------------------------------------------------------
    # A. Embedding drift: train -> val (control) vs train -> CRC-VAL
    # ------------------------------------------------------------------
    _t(t0, "A1 per-dim shift")
    out["per_dim_shift"] = {
        "val": {k: v for k, v in D.per_dim_shift(X_train, X_val).items()
                if k != "shift"},
        "crcval": {k: v for k, v in D.per_dim_shift(X_train, X_crc).items()
                   if k != "shift"},
    }
    _t(t0, "A2 Frechet")
    half = rng.choice(len(X_train), size=20000, replace=False)
    X_h1, X_h2 = X_train[half[:10000]], X_train[half[10000:]]
    out["frechet"] = {
        "train_vs_val": D.frechet_distance(X_train, X_val),
        "train_vs_crcval": D.frechet_distance(X_train, X_crc),
        "train_half_vs_train_half_control": D.frechet_distance(X_h1, X_h2),
        "train_vs_calib": D.frechet_distance(X_train, X_cal),
    }
    _t(t0, "A3 MMD")
    out["mmd"] = {
        "train_vs_val": D.mmd_rbf(X_train, X_val, n_sub=2000, seed=SEED),
        "train_vs_crcval": D.mmd_rbf(X_train, X_crc, n_sub=2000, seed=SEED),
        "train_half_vs_train_half_control": D.mmd_rbf(X_h1, X_h2, n_sub=2000, seed=SEED),
        "train_vs_crcval_n5000_check": D.mmd_rbf(X_train, X_crc, n_sub=5000, seed=SEED),
    }
    _t(t0, "A4 per-class drift")
    out["per_class_drift"] = {
        "val": {CLASSES[k]: v for k, v in
                D.per_class_drift(X_train, y_train, X_val, y_val).items()},
        "crcval": {CLASSES[k]: v for k, v in
                   D.per_class_drift(X_train, y_train, X_crc, y_crc).items()},
    }
    _t(t0, "A5 KNN-density (10k train ref)")
    knn_val = D.knn_density(X_train, X_val, k=10, ref_subsample=10000, seed=SEED)
    knn_cal = D.knn_density(X_train, X_cal, k=10, ref_subsample=10000, seed=SEED)
    knn_crc = D.knn_density(X_train, X_crc, k=10, ref_subsample=10000, seed=SEED)
    out["knn_density"] = {
        s: dict(mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)))
        for s, a in (("val", knn_val), ("calib", knn_cal), ("crcval", knn_crc))}
    _t(t0, "A6 score-distribution shift (saved #2 signals)")
    out["score_distribution_shift"] = {}
    for name in ("knn", "maha", "energy", "entropy", "mi"):
        out["score_distribution_shift"][name] = {
            "val_vs_crcval": D.score_distribution_shift(
                sig[f"val_{name}"], sig[f"crcval_{name}"]),
            "val_vs_calib_control": D.score_distribution_shift(
                sig[f"val_{name}"], sig[f"calib_{name}"]),
        }

    # ------------------------------------------------------------------
    # B. Detection sensitivity / false-alarm (val vs CRC-VAL)
    # ------------------------------------------------------------------
    _t(t0, "B detection table")
    out["detection"] = {}
    for name, inverted in (("knn", False), ("maha", False), ("energy", False),
                           ("entropy", False), ("mi", False),
                           ("conf", True), ("margin", True)):
        out["detection"][name] = detection_metrics(
            sig[f"val_{name}"], sig[f"crcval_{name}"],
            higher_is_shifted=not inverted)
    out["detection"]["knn_density_new"] = detection_metrics(knn_val, knn_crc)
    # Combined rank score of the three OOD signals, ranks fitted on calib.
    ref = {n: sig[f"calib_{n}"] for n in ("knn", "maha", "energy")}
    comb_val = combined_rank_score({n: sig[f"val_{n}"] for n in ref}, ref)
    comb_crc = combined_rank_score({n: sig[f"crcval_{n}"] for n in ref}, ref)
    out["detection"]["combined_rank_knn_maha_energy"] = detection_metrics(
        comb_val, comb_crc)

    # ------------------------------------------------------------------
    # C. LOCO semantic OOD (MUC, STR held out of train)
    # ------------------------------------------------------------------
    _t(t0, "C LOCO")
    out["loco"] = {}
    for cls_name in ("MUC", "STR"):
        k = CLASSES.index(cls_name)
        X_held = X_train[y_train == k]
        out["loco"][cls_name] = loco_scores(
            X_train, y_train, held_class=k, X_held=X_held, X_indist=X_val,
            k=10, knn_ref_subsample=10000, seed=SEED)
        _t(t0, f"C LOCO {cls_name} done")

    # ------------------------------------------------------------------
    # D. SYNTHETIC EMBEDDING-LEVEL PROXY corruptions (val, n=2000)
    # ------------------------------------------------------------------
    _t(t0, "D synthetic proxy corruptions")
    # NOTE: the val subsample MUST be a random draw, not X_val[:2000]:
    # shard order is class-grouped, so the first 2000 val rows are
    # ADI+BACK only and any train-vs-subsample metric would be
    # contaminated by class skew.
    X_val_sub = X_val[rng.choice(len(X_val), size=2000, replace=False)]
    X_train_sub = X_train[rng.choice(len(X_train), size=2000, replace=False)]
    # Global-Mahalanobis reference for scoring corrupted embeddings.
    from sklearn.covariance import LedoitWolf
    mu_tr = X_train.astype(np.float64).mean(0)
    prec_tr = LedoitWolf().fit(X_train.astype(np.float64) - mu_tr).precision_

    def _global_maha(X):
        Xc = np.asarray(X, dtype=np.float64) - mu_tr
        return np.einsum("ij,jk,ik->i", Xc, prec_tr, Xc)

    base_knn = D.knn_density(X_train, X_val_sub, k=10, ref_subsample=10000, seed=SEED)
    base_maha = _global_maha(X_val_sub)
    configs = [("gaussian_noise", 0.10), ("gaussian_noise", 0.25),
               ("gaussian_noise", 0.50), ("norm_scale", 0.5),
               ("norm_scale", 2.0), ("mean_shift", 0.5),
               ("mean_shift", 1.0), ("dim_dropout", 0.10),
               ("dim_dropout", 0.25)]
    out["synthetic_proxy"] = {
        "label": ("SYNTHETIC EMBEDDING-LEVEL PROXY ONLY -- not image "
                  "corruption; see image_corruption.py (BLOCKED)."),
        "val_subsample": "random 2000 of val, seed 0 (NOT the first 2000 rows: shard order is class-grouped)",
        "configs": [],
        "clean_control": dict(
            frechet_vs_train=D.frechet_distance(X_train_sub, X_val_sub),
            mmd_vs_train=D.mmd_rbf(X_train, X_val_sub, n_sub=2000,
                                   seed=SEED)["mmd"],
            mean_knn_density=float(base_knn.mean()),
            mean_maha=float(base_maha.mean()),
        )}
    for kind, strength in configs:
        Xc = corrupt_embeddings(X_val_sub, kind, strength, seed=SEED,
                                ref_std=train_std)
        kc = D.knn_density(X_train, Xc, k=10, ref_subsample=10000, seed=SEED)
        mc = _global_maha(Xc)
        out["synthetic_proxy"]["configs"].append(dict(
            kind=kind, strength=strength,
            frechet_vs_train=D.frechet_distance(X_train_sub, Xc),
            mmd_vs_train=D.mmd_rbf(X_train, Xc, n_sub=2000, seed=SEED)["mmd"],
            mean_knn_density=float(kc.mean()),
            mean_maha=float(mc.mean()),
            auroc_knn_density=detection_metrics(base_knn, kc)["auroc"],
            auroc_maha=detection_metrics(base_maha, mc)["auroc"],
        ))
        _t(t0, f"D {kind} {strength} done")

    # ------------------------------------------------------------------
    # E. Batch monitoring: fit on calib, eval on val / CRC-VAL batches
    # ------------------------------------------------------------------
    _t(t0, "E monitoring fit")
    mon = DriftMonitor(batch_size=256, k=10, knn_ref_subsample=10000,
                       seed=SEED).fit(X_train, X_cal, n_null_batches=200)
    out["monitoring"] = {
        "batch_size": 256,
        "sample_thr_95_calib": mon.sample_thr_,
        "batch_thr_99_null": mon.batch_thr_,
        "alert_rule": ("alert if >=2 batch metrics exceed their 99th-pct "
                       "calib-batch null, OR frac_flagged >= 0.20 "
                       "(2x the ~9.75% no-shift union expectation)"),
    }
    val_batches = partition_batches(X_val, batch_size=256, seed=1)
    crc_batches = partition_batches(X_crc, batch_size=256, seed=2)
    rate_val, rows_val = mon.batch_alert_rate(val_batches)
    rate_crc, rows_crc = mon.batch_alert_rate(crc_batches)
    out["monitoring"]["val_batch_alert_rate"] = rate_val
    out["monitoring"]["n_val_batches"] = len(val_batches)
    out["monitoring"]["crcval_batch_alert_rate"] = rate_crc
    out["monitoring"]["n_crcval_batches"] = len(crc_batches)
    # Per-sample flagged rates (95th-pct calib thresholds).
    s_val = mon.sample_scores(X_val)
    s_crc = mon.sample_scores(X_crc)
    out["monitoring"]["per_sample_flagged"] = {
        "val": float((((s_val["knn_density"] >= mon.sample_thr_["knn_density"])
                       | (s_val["maha"] >= mon.sample_thr_["maha"])).mean())),
        "crcval": float((((s_crc["knn_density"] >= mon.sample_thr_["knn_density"])
                          | (s_crc["maha"] >= mon.sample_thr_["maha"])).mean())),
    }
    # Synthetic corrupted batches (proxy): gaussian noise 0.5 + norm 2.0.
    for kind, strength in (("gaussian_noise", 0.5), ("norm_scale", 2.0)):
        Xc_full = corrupt_embeddings(X_val, kind, strength, seed=SEED,
                                     ref_std=train_std)
        batches = partition_batches(Xc_full, batch_size=256, seed=3)
        rate, _ = mon.batch_alert_rate(batches)
        out["monitoring"][f"synthetic_proxy_batch_alert_rate_{kind}_{strength}"] = rate
        _t(t0, f"E synthetic batches {kind} {strength} done")

    # ------------------------------------------------------------------
    # F. Image-corruption experiment status
    # ------------------------------------------------------------------
    out["image_corruption"] = run_image_corruption_experiment()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "shift_detection.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    _t(t0, "DONE -- wrote shift_detection/results/shift_detection.json")
    print(json.dumps({k: out[k] for k in
                      ("frechet", "mmd", "knn_density", "detection",
                       "monitoring")}, indent=2, default=str))


if __name__ == "__main__":
    main()
