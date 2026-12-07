"""Confusion-pair analysis (#8.1).

Full confusion matrices on val and CRC-VAL (ensemble prob-averaging
predictions, stored ``pred``), ranked confused pairs (true -> predicted),
and the signal profile of confused samples vs correctly classified
samples of the same true class.
"""
import numpy as np

from .load import CLASSES, SIGNALS

# Signals whose high values mean "suspicious" (trigger above threshold),
# vs conf/margin which trigger below. Used only to summarise profiles.
_PROFILE_SIGNALS = ("conf", "entropy", "margin", "mi", "knn")


def confusion_matrix(y, pred, n_classes=9):
    """(n_classes, n_classes) int matrix, rows = true, cols = predicted."""
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


def ranked_pairs(cm, classes=CLASSES):
    """Confused pairs sorted by count desc.

    Returns list of dicts {true, pred, count, frac_of_true,
    frac_of_all_errors}. Diagonal (correct) excluded.
    """
    total_err = int(cm.sum() - np.trace(cm))
    out = []
    for t in range(cm.shape[0]):
        for p in range(cm.shape[1]):
            if t == p or cm[t, p] == 0:
                continue
            out.append({
                "true": classes[t], "pred": classes[p],
                "count": int(cm[t, p]),
                "frac_of_true": float(cm[t, p] / cm[t].sum()),
                "frac_of_all_errors": (float(cm[t, p] / total_err)
                                       if total_err else 0.0),
            })
    out.sort(key=lambda d: (-d["count"], d["true"], d["pred"]))
    return out


def per_class_stats(cm, classes=CLASSES):
    """Recall / precision / F1 / n / errors per class."""
    out = {}
    for i, c in enumerate(classes):
        tp = int(cm[i, i])
        n = int(cm[i].sum())
        pred_n = int(cm[:, i].sum())
        fn = n - tp
        fp = pred_n - tp
        recall = tp / n if n else 0.0
        precision = tp / pred_n if pred_n else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        out[c] = {"n": n, "errors": fn, "recall": recall,
                  "precision": precision, "f1": f1, "fp": fp}
    return out


def _median_iqr(x):
    x = np.asarray(x, dtype=np.float64)
    return {"median": float(np.median(x)),
            "q1": float(np.percentile(x, 25)),
            "q3": float(np.percentile(x, 75))}


def pair_signal_profile(y, pred, signals, true_cls, pred_cls,
                        signals_to_profile=_PROFILE_SIGNALS):
    """Signal profile of confused (true->pred) vs correct samples of the
    same true class.

    signals: dict name -> (N,) array. Returns dict with n_confused,
    n_correct and per-signal {confused: {median,q1,q3},
    correct: {median,q1,q3}}.
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    confused = (y == true_cls) & (pred == pred_cls)
    correct = (y == true_cls) & (pred == true_cls)
    prof = {"n_confused": int(confused.sum()),
            "n_correct": int(correct.sum()), "signals": {}}
    for s in signals_to_profile:
        prof["signals"][s] = {
            "confused": _median_iqr(signals[s][confused]),
            "correct": _median_iqr(signals[s][correct]),
        }
    return prof


def error_flag_fractions(y, pred, signals, thr, true_cls=None):
    """Among errors (optionally restricted to one true class): fraction
    flagged by each single signal and by the full V3 union rule.

    V3 rule (trust_engine_v3/thresholds.py decide): conf/margin trigger
    BELOW threshold, all others ABOVE. A sample is reviewed unless it is
    Reliable (no triggers at all).
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    err = y != pred
    if true_cls is not None:
        err &= y == true_cls
    if err.sum() == 0:
        return {"n_errors": 0}
    out = {"n_errors": int(err.sum())}
    any_flag = np.zeros(int(err.sum()), dtype=bool)
    for s in SIGNALS:
        if s in ("conf", "margin"):
            flag = signals[s][err] < thr[s]
        else:
            flag = signals[s][err] > thr[s]
        out[f"flag_{s}"] = float(flag.mean())
        any_flag |= flag
    out["flag_any_v3"] = float(any_flag.mean())
    out["flag_none_v3"] = float((~any_flag).mean())
    return out
