"""Trust signals for V3, computed from ensemble logits + embeddings.

Signals (all per-sample, higher = riskier unless noted):
  conf      calibrated max probability            (higher = safer)
  entropy   entropy of ensemble-mean probs       (higher = riskier)
  margin    top1 - top2 of ensemble-mean probs   (higher = safer)
  mi        mutual information across 5 seeds    (higher = riskier)
  knn       KNN(k=10) cosine distance to train   (higher = more OOD)
  maha      Mahalanobis distance (Ledoit-Wolf)   (higher = more OOD)
  energy    -T*logsumexp(calibrated logits / T)  (higher = more OOD)

Reuses the verified v2 implementations in workspace/space-build/medtrust
(ood.KNN, ood.Mahalanobis, ood.energy_score, uncertainty.entropy/margin/
ensemble_scores, calibration.TemperatureScaling) without modifying them.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "space-build"))
from medtrust import ood as _ood          # noqa: E402
from medtrust import uncertainty as _unc  # noqa: E402
from medtrust.calibration import TemperatureScaling  # noqa: E402

UNCERTAINTY_SIGNALS = ("entropy", "margin", "mi")
OOD_SIGNALS = ("knn", "maha", "energy")


def ensemble_logits_to_signals(member_logits, calibrator=None):
    """member_logits: (M, N, K) raw logits. Returns dict of (N,) arrays
    for conf / entropy / margin / mi / energy.
    conf / entropy / margin are read off the CALIBRATED ensemble-mean
    probs (v2 convention); energy is read off the calibrated ensemble-
    mean RAW logits (energy on log-probs would be identically ~0, since
    logsumexp of log-probs is 0); MI is calibration-independent
    disagreement across members."""
    ens = _unc.ensemble_scores(member_logits)
    Lmean = np.asarray(member_logits, dtype=np.float64).mean(0)
    if calibrator is not None:
        Lmean = calibrator.transform(Lmean)
    Pm = softmax(Lmean, 1)
    return dict(conf=Pm.max(1), entropy=_unc.entropy(Pm), margin=_unc.margin(Pm),
                mi=ens["mutual_info"],
                energy=_ood.energy_score(Lmean))


def fit_ood_detectors(X_train, y_train, k=10):
    """Fit KNN(k) + Mahalanobis on the TRAIN embeddings only."""
    knn = _ood.KNN(k=k).fit(X_train)
    maha = _ood.Mahalanobis().fit(X_train.astype(np.float64), y_train)
    return dict(knn=knn, maha=maha)


def ood_scores(detectors, X, chunk=2000):
    """KNN + Mahalanobis scores for X, chunked to bound memory."""
    knn = np.concatenate(
        [detectors["knn"].score(X[i:i + chunk]) for i in range(0, len(X), chunk)])
    maha = np.concatenate(
        [detectors["maha"].score(X[i:i + chunk].astype(np.float64))
         for i in range(0, len(X), chunk)])
    return dict(knn=knn, maha=maha)


def fit_temperature(member_logits_calib, y_calib):
    """Temperature on ensemble-mean RAW logits, fitted on CALIB only."""
    Lmean = np.asarray(member_logits_calib, dtype=np.float64).mean(0)
    cal = TemperatureScaling().fit(Lmean, y_calib)
    return cal
