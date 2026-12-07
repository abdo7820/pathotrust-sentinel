"""OOD detection comparison (#7, item 3).

Two setups, both reporting-only (no threshold is fitted on CRC-VAL,
no method is selected on it):
  A. CRC-VAL-as-shifted: val = in-dist (n=10,002), CRC-VAL = shifted
     (n=7,180). Scores are the STORED #2 signals: KNN, Mahalanobis,
     energy (higher = more OOD, as in #2's rule) and MSP = 1 - conf
     (calibrated max-prob, logit-averaging rule). Point AUROC/FPR95 are
     recomputed here and cross-checked against #5's detection table.
  B. LOCO (leave-one-class-out, #5's design): fit KNN(k=10, cosine) and
     class-conditional Mahalanobis (Ledoit-Wolf, v2 implementation) on
     train-minus-held-class, score the held class's TRAIN tiles as OOD
     against VAL as in-dist, for held classes MUC and STR. Raw scores
     are returned (not just metrics) so bootstrap CIs and the paired
     DeLong test can be computed on them.
     Energy/MSP have NO LOCO column: they are logit-based and no train
     logits are stored (the reproduction heads exist only as .pkl files,
     which this program never plain-pickle-loads). Retraining heads on
     train-minus-class would change the head being evaluated, so LOCO
     energy/MSP is out of scope — recorded as a limitation, not fudged.

Bootstrap protocol (same as the audit): nonparametric percentile,
tile-level, exploratory. For setup A the in-dist and shifted sets are
resampled SEPARATELY (independent groups) with the SAME index draws
shared across the four detectors, so per-replicate differences are
paired. B=1000 for the OOD bootstraps (rankdata/sorting cost; the
audit used B=2000 where the statistic was cheaper). Seeds fixed and
recorded in the runner output.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "space-build"))

from .metrics import auroc_from_scores, detection_metrics  # noqa: E402


def shifted_scores(signals):
    """Detector score dicts for setup A from stored signals.

    Returns {name: (s_val, s_crcval)} with higher = more shifted.
    """
    return {
        "knn": (signals["val"]["knn"], signals["crcval"]["knn"]),
        "maha": (signals["val"]["maha"], signals["crcval"]["maha"]),
        "energy": (signals["val"]["energy"], signals["crcval"]["energy"]),
        "msp": (1.0 - signals["val"]["conf"], 1.0 - signals["crcval"]["conf"]),
    }


def point_metrics_shifted(signals):
    """Point AUROC/FPR95 per detector on the CRC-VAL-as-shifted setup."""
    out = {}
    for name, (s_in, s_out) in shifted_scores(signals).items():
        out[name] = detection_metrics(s_in, s_out)
    return out


def _auroc_fast(s_in, s_out):
    return auroc_from_scores(s_in, s_out)


def bootstrap_shifted(signals, n_reps=1000, seed=10):
    """Paired bootstrap CIs for AUROC and FPR95 (setup A).

    Resamples val (n=10,002) and crcval (n=7,180) separately; the same
    draws feed all four detectors. Returns {name: {auroc: [...],
    fpr95: [...]}} raw replicate arrays (the runner summarises them).
    """
    rng = np.random.default_rng(seed)
    scores = shifted_scores(signals)
    n_in = len(scores["knn"][0])
    n_out = len(scores["knn"][1])
    reps = {name: {"auroc": [], "fpr95": []} for name in scores}
    for _ in range(n_reps):
        idx_in = rng.integers(0, n_in, n_in)
        idx_out = rng.integers(0, n_out, n_out)
        for name, (s_in, s_out) in scores.items():
            si, so = s_in[idx_in], s_out[idx_out]
            reps[name]["auroc"].append(_auroc_fast(si, so))
            reps[name]["fpr95"].append(
                float((si >= np.percentile(so, 5)).mean()))
    return reps


def loco_raw_scores(X_train, y_train, held_class, X_held, X_indist,
                    k=10, knn_ref_subsample=10000, seed=0):
    """LOCO scores (setup B), mirroring #5's loco_scores but returning
    the raw score arrays so CIs / DeLong can be computed on them.

    Fit: KNN(k=10, cosine) on a 10k subsample of train-minus-held (seed
    0, same as #5); Mahalanobis (Ledoit-Wolf, v2 implementation) on the
    full train-minus-held set. Returns dict with keys knn/maha, each
    (s_indist, s_held), plus n_fit/n_held/n_indist.
    """
    from medtrust import ood as _ood  # noqa: E402  (v2 implementation, read-only)

    keep = y_train != held_class
    X_fit, y_fit = X_train[keep], y_train[keep]
    rng = np.random.default_rng(seed)
    if len(X_fit) > knn_ref_subsample:
        X_knn = X_fit[rng.choice(len(X_fit), size=knn_ref_subsample,
                                 replace=False)]
    else:
        X_knn = X_fit
    knn = _ood.KNN(k=k).fit(X_knn)
    maha = _ood.Mahalanobis().fit(X_fit.astype(np.float64), y_fit)

    def _score(X):
        s_knn = knn.score(np.asarray(X, dtype=np.float32))
        s_maha = np.concatenate(
            [maha.score(X[i:i + 2000].astype(np.float64))
             for i in range(0, len(X), 2000)])
        return s_knn, s_maha

    h_knn, h_maha = _score(X_held)
    i_knn, i_maha = _score(X_indist)
    return {
        "knn": (i_knn, h_knn),
        "maha": (i_maha, h_maha),
        "n_fit": int(keep.sum()),
        "n_held": int(len(X_held)),
        "n_indist": int(len(X_indist)),
    }


def bootstrap_loco(scores, n_reps=1000, seed=20):
    """Paired bootstrap CIs for LOCO AUROC/FPR95 from raw score tuples.

    ``scores``: {name: (s_indist, s_held)}. Same draws across detectors.
    """
    rng = np.random.default_rng(seed)
    n_in = len(next(iter(scores.values()))[0])
    n_out = len(next(iter(scores.values()))[1])
    reps = {name: {"auroc": [], "fpr95": []} for name in scores}
    for _ in range(n_reps):
        idx_in = rng.integers(0, n_in, n_in)
        idx_out = rng.integers(0, n_out, n_out)
        for name, (s_in, s_out) in scores.items():
            si, so = s_in[idx_in], s_out[idx_out]
            reps[name]["auroc"].append(_auroc_fast(si, so))
            reps[name]["fpr95"].append(
                float((si >= np.percentile(so, 5)).mean()))
    return reps
