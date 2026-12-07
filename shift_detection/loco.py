"""Leave-one-class-out (LOCO) semantic-OOD evaluation on embeddings.

Reuses the v2 LOCO design (MUC and STR held out): fit KNN(k=10, cosine)
and class-conditional Mahalanobis (Ledoit-Wolf, v2 implementation) on
train-minus-one-class, then score the held-out class's TRAIN samples
against VAL in-distribution samples. A high AUROC means the detectors
can tell "a class never seen in training" apart from in-dist data --
semantic OOD, as opposed to the corruption probes in
synthetic_corruption.py (SYNTHETIC EMBEDDING-LEVEL PROXY only).

The KNN reference is subsampled (default 10k, fixed seed) for speed;
Mahalanobis is fitted on the full train-minus-class set (BLAS covariance
is cheap; only the per-class scoring einsum is O(N*K*D^2)).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "space-build"))
from medtrust import ood as _ood  # noqa: E402

from .detection import detection_metrics  # noqa: E402


def loco_scores(X_train, y_train, held_class, X_held, X_indist,
                k=10, knn_ref_subsample=10000, seed=0):
    """Fit detectors on train-minus-held-class; score held vs in-dist.

    Returns dict detector -> detection_metrics dict (AUROC etc. with the
    held-out class as the positive / shifted class).
    """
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
        # Mahalanobis scoring is O(N*K*D^2); chunk to bound memory.
        s_maha = np.concatenate(
            [maha.score(X[i:i + 2000].astype(np.float64))
             for i in range(0, len(X), 2000)])
        return s_knn, s_maha

    h_knn, h_maha = _score(X_held)
    i_knn, i_maha = _score(X_indist)
    return {
        "knn": detection_metrics(i_knn, h_knn),
        "maha": detection_metrics(i_maha, h_maha),
        "n_fit": int(keep.sum()),
        "n_held": int(len(X_held)),
        "n_indist": int(len(X_indist)),
    }
