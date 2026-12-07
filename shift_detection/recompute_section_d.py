"""Recompute section D (synthetic proxy) of shift_detection.json.

The first run used X_val[:2000], which is ADI+BACK only (shard order is
class-grouped), contaminating every train-vs-subsample metric in that
section. This script recomputes section D with a seeded RANDOM 2000-row
val subsample plus a clean control row, and overwrites only the
'synthetic_proxy' key of shift_detection/results/shift_detection.json.
Nothing else in the JSON is touched.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.covariance import LedoitWolf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shift_detection import drift as D  # noqa: E402
from shift_detection.detection import detection_metrics  # noqa: E402
from shift_detection.synthetic_corruption import corrupt_embeddings  # noqa: E402
from trust_engine_v3.data import load_splits  # noqa: E402

SEED = 0
t0 = time.time()


def _t(label):
    print(f"[{time.time() - t0:6.1f}s] {label}", flush=True)


def main():
    splits = load_splits()
    X_train, _, _ = splits["train"]
    X_val, _, _ = splits["val"]
    train_std = X_train.std(0)
    rng = np.random.default_rng(SEED)
    X_val_sub = X_val[rng.choice(len(X_val), size=2000, replace=False)]
    X_train_sub = X_train[rng.choice(len(X_train), size=2000, replace=False)]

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
    section = {
        "label": ("SYNTHETIC EMBEDDING-LEVEL PROXY ONLY -- not image "
                  "corruption; see image_corruption.py (BLOCKED)."),
        "val_subsample": "random 2000 of val, seed 0 (NOT the first 2000 rows: shard order is class-grouped)",
        "note": ("First run used X_val[:2000] = ADI+BACK only; this section "
                 "was recomputed with a random subsample + clean control."),
        "clean_control": dict(
            frechet_vs_train=D.frechet_distance(X_train_sub, X_val_sub),
            mmd_vs_train=D.mmd_rbf(X_train, X_val_sub, n_sub=2000,
                                   seed=SEED)["mmd"],
            mean_knn_density=float(base_knn.mean()),
            mean_maha=float(base_maha.mean()),
        ),
        "configs": [],
    }
    _t("clean control done")
    for kind, strength in configs:
        Xc = corrupt_embeddings(X_val_sub, kind, strength, seed=SEED,
                                ref_std=train_std)
        kc = D.knn_density(X_train, Xc, k=10, ref_subsample=10000, seed=SEED)
        mc = _global_maha(Xc)
        section["configs"].append(dict(
            kind=kind, strength=strength,
            frechet_vs_train=D.frechet_distance(X_train_sub, Xc),
            mmd_vs_train=D.mmd_rbf(X_train, Xc, n_sub=2000, seed=SEED)["mmd"],
            mean_knn_density=float(kc.mean()),
            mean_maha=float(mc.mean()),
            auroc_knn_density=detection_metrics(base_knn, kc)["auroc"],
            auroc_maha=detection_metrics(base_maha, mc)["auroc"],
        ))
        _t(f"{kind} {strength} done")

    path = Path(__file__).resolve().parent / "results" / "shift_detection.json"
    out = json.load(open(path))
    out["synthetic_proxy"] = section
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print("rewrote synthetic_proxy in", path)


if __name__ == "__main__":
    main()
