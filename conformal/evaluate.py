"""Evaluation of conformal prediction sets, and the #2 V3 decision rule
(replicated here so conformal coverage can be conditioned on the V3
Reliable/flagged split without importing the trust-engine package).
"""
import numpy as np

from .scores import CLASSES

# Frozen V3 thresholds from trust_engine_v3/results/decide.json (fit on
# CALIB, q=99). Replicated, not re-fit: the V3 operating point is frozen.
V3_THRESHOLDS = {
    "conf": 0.5180873038952022,
    "entropy": 0.012450769992909628,
    "margin": 0.9972088392373036,
    "mi": 0.0010072009172290564,
    "knn": 0.2878849506378174,
    "maha": 2475.4564532098666,
    "energy": 3.0446387470809326e-05,
}
V3_CATEGORIES = ("Reliable Prediction", "Uncertain Prediction",
                 "OOD Detection", "Human Review Required")


def v3_categories(signals, thr=V3_THRESHOLDS):
    """Replicate the #2 V3 4-category rule from the 7 stored signals.

    signals: dict of (n,) arrays with keys conf/entropy/margin/mi/knn/
    maha/energy (ensemble signals from trust_engine_v3 signals.npz).
    Trigger directions: conf and margin trigger when BELOW threshold,
    all others when ABOVE. Returns (n,) array of category strings.
    """
    n_unc = ((signals["conf"] < thr["conf"]).astype(int)
             + (signals["entropy"] > thr["entropy"]).astype(int)
             + (signals["margin"] < thr["margin"]).astype(int)
             + (signals["mi"] > thr["mi"]).astype(int))
    n_ood = ((signals["knn"] > thr["knn"]).astype(int)
             + (signals["maha"] > thr["maha"]).astype(int)
             + (signals["energy"] > thr["energy"]).astype(int))
    cats = np.full(len(n_unc), V3_CATEGORIES[0], dtype=object)
    cats[(n_ood == 0) & (n_unc == 1)] = V3_CATEGORIES[1]
    cats[(n_ood >= 1) & (n_unc < 2)] = V3_CATEGORIES[2]
    cats[n_unc >= 2] = V3_CATEGORIES[3]
    return cats


def evaluate_sets(sets, y):
    """Core conformal metrics for boolean (n, n_classes) set membership.

    coverage: fraction of samples whose true label is in the set.
    mean_size / size distribution / singleton / empty fractions.
    class-conditional coverage: per true class, with counts.
    """
    sets = np.asarray(sets, dtype=bool)
    y = np.asarray(y)
    n = len(y)
    sizes = sets.sum(axis=1)
    covered = sets[np.arange(n), y]
    per_class = []
    for c in range(sets.shape[1]):
        mask = y == c
        per_class.append({
            "class": CLASSES[c],
            "n": int(mask.sum()),
            "coverage": float(covered[mask].mean()) if mask.any() else float("nan"),
            "mean_size": float(sizes[mask].mean()) if mask.any() else float("nan"),
        })
    size_counts = {int(s): int((sizes == s).sum()) for s in np.unique(sizes)}
    return {
        "n": int(n),
        "coverage": float(covered.mean()),
        "mean_size": float(sizes.mean()),
        "median_size": float(np.median(sizes)),
        "singleton_frac": float((sizes == 1).mean()),
        "empty_frac": float((sizes == 0).mean()),
        "size_counts": size_counts,
        "max_size": int(sizes.max()),
        "per_class": per_class,
    }


def conditional_coverage(sets, y, groups):
    """Coverage / mean size within each named group (boolean masks or a
    label array). groups: dict name -> boolean mask or array of labels.
    Returns {name: {n, coverage, mean_size}}."""
    sets = np.asarray(sets, dtype=bool)
    y = np.asarray(y)
    sizes = sets.sum(axis=1)
    covered = sets[np.arange(len(y)), y]
    out = {}
    for name, mask in groups.items():
        mask = np.asarray(mask)
        if mask.dtype != bool:
            mask = mask == name
        out[str(name)] = {
            "n": int(mask.sum()),
            "coverage": float(covered[mask].mean()) if mask.any() else float("nan"),
            "mean_size": float(sizes[mask].mean()) if mask.any() else float("nan"),
        }
    return out
