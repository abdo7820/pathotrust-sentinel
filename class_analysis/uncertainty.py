"""Per-class uncertainty analysis (#8.4) and per-class calibration (#8.5).

Uncertainty: per-class distributions of entropy / MI / KNN on correct vs
incorrect samples, plus per-signal error-detection AUROC *within* each
true class (correct vs error of that class) -- which classes' errors are
detectable by uncertainty vs only by OOD.

Calibration: calibrated probabilities from logit-averaged mean logits
divided by the ensemble temperature T_ens (1.3098, fitted on calib in
#2). Per-class ECE on samples predicted as that class (confidence =
p(pred), accuracy = pred == true) and a signed gap (mean confidence -
accuracy); plus true-class calibration (mean p(true class) vs recall).
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from .load import CLASSES


def _median_iqr(x):
    x = np.asarray(x, dtype=np.float64)
    return {"median": float(np.median(x)),
            "q1": float(np.percentile(x, 25)),
            "q3": float(np.percentile(x, 75))}


def per_class_signal_stats(y, pred, signals, classes=CLASSES,
                           signal_names=("entropy", "mi", "knn", "conf",
                                         "margin")):
    """Per true class: correct-vs-error median/IQR per signal and the
    within-class error-detection AUROC of each signal (higher signal =
    more error-like, except conf/margin where lower = more error-like).
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    correct = y == pred
    out = {}
    for i, c in enumerate(classes):
        m = y == i
        n_err = int((m & ~correct).sum())
        n_cor = int((m & correct).sum())
        entry = {"n": int(m.sum()), "n_errors": n_err, "n_correct": n_cor,
                 "signals": {}, "auroc": {}}
        for s in signal_names:
            entry["signals"][s] = {
                "correct": _median_iqr(signals[s][m & correct]),
                "error": (_median_iqr(signals[s][m & ~correct])
                          if n_err else None),
            }
            if n_err >= 5 and n_cor >= 5:
                # AUROC for "error" as positive class.
                score = signals[s][m].astype(np.float64)
                if s in ("conf", "margin"):
                    score = -score
                try:
                    entry["auroc"][s] = float(
                        roc_auc_score((~correct[m]).astype(int), score))
                except ValueError:
                    entry["auroc"][s] = None
            else:
                entry["auroc"][s] = None
        out[c] = entry
    return out


def ece(probs, y, pred, n_bins=10):
    """Standard ECE: bin by confidence p(pred), |acc - conf| weighted."""
    conf = probs[np.arange(len(y)), pred]
    acc = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b else \
            (conf >= edges[b]) & (conf <= edges[b + 1])
        if m.sum():
            total += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(total)


def per_class_calibration(probs, y, pred, classes=CLASSES, n_bins=10):
    """Per predicted class: n, accuracy, mean confidence, signed gap
    (mean conf - acc; >0 = overconfident), and ECE within that class.
    Plus per true class: mean p(true class) and recall (true-class
    calibration: a class whose mean p(true) << recall is under-confident
    about its own members, and vice versa).
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    out = {"by_predicted": {}, "by_true": {}}
    for i, c in enumerate(classes):
        m = pred == i
        if m.sum() == 0:
            out["by_predicted"][c] = {"n": 0}
            continue
        conf = probs[np.arange(len(y)), pred][m]
        acc = (pred[m] == y[m]).astype(float)
        out["by_predicted"][c] = {
            "n": int(m.sum()),
            "accuracy": float(acc.mean()),
            "mean_conf": float(conf.mean()),
            "signed_gap": float(conf.mean() - acc.mean()),
            "ece": ece(probs[m], y[m], pred[m], n_bins=n_bins),
        }
    for i, c in enumerate(classes):
        m = y == i
        p_true = probs[m, i]
        out["by_true"][c] = {
            "n": int(m.sum()),
            "recall": float((pred[m] == i).mean()),
            "mean_p_true": float(p_true.mean()),
            "signed_gap_true": float(p_true.mean() - (pred[m] == i).mean()),
        }
    return out


def reliability_bins(probs, y, pred, n_bins=10):
    """Global reliability table: per confidence bin (n, mean conf, acc)."""
    conf = probs[np.arange(len(y)), pred]
    acc = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for b in range(n_bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b else \
            (conf >= edges[b]) & (conf <= edges[b + 1])
        rows.append({"bin": [float(edges[b]), float(edges[b + 1])],
                     "n": int(m.sum()),
                     "mean_conf": float(conf[m].mean()) if m.sum() else None,
                     "accuracy": float(acc[m].mean()) if m.sum() else None})
    return rows
