"""Statistical Evaluation (#7) — core metrics.

All functions are pure numpy/scipy on already-loaded arrays. Nothing here
loads files, fits models, or touches CRC-VAL for selection: CRC-VAL is
evaluation/reporting only, exactly as in #1–#6 and the audit.

Ensemble-rule note (audit Task A finding, METHOD.md): two legitimate
rules coexist in the stored artifacts.
  * prob-averaging: stored ``pred`` = argmax of the mean of the five
    members' softmax probabilities. Used for headline accuracy, macro F1,
    per-class metrics, V3 decisions and errors caught.
  * logit-averaging: softmax of the temperature-divided mean logits.
    Used for conf/entropy/margin/NLL/Brier/ECE/conformal and here for
    reliability diagrams and the calibration comparison.
They disagree on 0 calib / 1 val / 19 crcval samples. Every function
below takes explicit ``pred`` and/or ``probs`` arguments so the caller
states which rule is in play; nothing silently substitutes one for the
other.
"""
import numpy as np
from scipy.stats import beta as _beta
from scipy.stats import rankdata

CLASSES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
N_CLASSES = 9


# ----------------------------------------------------------------------
# Basic classification metrics (prob-averaging rule: caller passes pred)
# ----------------------------------------------------------------------
def confusion_matrix(y_true, y_pred, n_classes=N_CLASSES):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def per_class_prf(y_true, y_pred, n_classes=N_CLASSES):
    """Per-class precision/recall/F1 from the confusion matrix.

    Zero-division gives 0.0 (same convention as the audit's metrics.py).
    Returns list of dicts in CLASSES order.
    """
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0.0)
    rec = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), 0.0)
    f1 = np.where(prec + rec > 0,
                  2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return [dict(cls=CLASSES[c], n=int(cm[c].sum()), precision=float(prec[c]),
                 recall=float(rec[c]), f1=float(f1[c]),
                 errors=int(cm[c].sum() - tp[c])) for c in range(n_classes)]


def accuracy(y_true, y_pred):
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def macro_f1(y_true, y_pred):
    return float(np.mean([d["f1"] for d in per_class_prf(y_true, y_pred)]))


# ----------------------------------------------------------------------
# Calibration metrics (logit-averaging rule: caller passes probs)
# ----------------------------------------------------------------------
def nll(probs, y_true):
    p_true = np.asarray(probs)[np.arange(len(y_true)), np.asarray(y_true)]
    return float(-np.log(np.clip(p_true, 1e-15, 1.0)).mean())


def brier_score(probs, y_true, n_classes=N_CLASSES):
    P = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true)
    onehot = np.zeros_like(P)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((P - onehot) ** 2).sum(axis=1).mean())


def reliability_bins(probs, y_true, pred, n_bins=15):
    """Per-bin reliability-diagram data (15 equal-width bins on [0, 1]).

    Confidence = max probability; bin accuracy uses ``pred`` (the caller
    states which ensemble rule ``pred`` came from — for the diagrams in
    this step it is the logit-averaging argmax, consistent with the
    probabilities, so the bins and the audit's ECE agree exactly).
    Returns list of dicts with bin edges, n, mean confidence, accuracy.
    Empty bins are included with n=0.
    """
    P = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true)
    pred = np.asarray(pred)
    conf = P.max(axis=1)
    correct = pred == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        n_b = int(m.sum())
        out.append(dict(
            bin=b, lo=float(edges[b]), hi=float(edges[b + 1]), n=n_b,
            mean_conf=float(conf[m].mean()) if n_b else float("nan"),
            accuracy=float(correct[m].mean()) if n_b else float("nan"),
            errors=int((~correct[m]).sum()) if n_b else 0,
        ))
    return out


def ece_from_bins(bins, n_total):
    """ECE = sum_b (n_b / N) * |acc_b - conf_b| (empty bins contribute 0)."""
    total = 0.0
    for b in bins:
        if b["n"] > 0:
            total += (b["n"] / n_total) * abs(b["accuracy"] - b["mean_conf"])
    return float(total)


def ece(probs, y_true, pred, n_bins=15):
    bins = reliability_bins(probs, y_true, pred, n_bins=n_bins)
    return ece_from_bins(bins, len(y_true)), bins


# ----------------------------------------------------------------------
# Bootstrap / exact intervals (same protocol as the audit: nonparametric
# percentile bootstrap, tile-level unit, exploratory — no patient/slide
# IDs exist, so no interval here is a patient-level interval).
# ----------------------------------------------------------------------
def percentile_ci(values, level=0.95):
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return dict(mean=float("nan"), se=float("nan"), lo=float("nan"),
                    hi=float("nan"), level=level, n_reps=0)
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(v, [a, 1.0 - a])
    return dict(mean=float(v.mean()),
                se=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                lo=float(lo), hi=float(hi), level=level, n_reps=int(len(v)))


def clopper_pearson(k, n, level=0.95):
    """Exact binomial interval for k successes in n trials."""
    if n <= 0:
        return dict(lo=float("nan"), hi=float("nan"), level=level)
    a = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else float(_beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(_beta.ppf(1.0 - a, k + 1, n - k))
    return dict(lo=lo, hi=hi, level=level)


def paired_difference_ci(values_a, values_b, level=0.95):
    """Percentile CI of the paired per-replicate difference A - B."""
    d = np.asarray(values_a, dtype=np.float64) - np.asarray(values_b, dtype=np.float64)
    d = d[np.isfinite(d)]
    ci = percentile_ci(d, level=level)
    return dict(mean_diff=ci["mean"], se=ci["se"], lo=ci["lo"], hi=ci["hi"],
                level=level, n_reps=ci["n_reps"],
                includes_zero=bool(ci["lo"] <= 0.0 <= ci["hi"]))


# ----------------------------------------------------------------------
# Risk-coverage / AURC (exact form, same as #4 and the audit)
# ----------------------------------------------------------------------
def aurc(safety, correct):
    """AURC = (1/N) * sum_{k=1..N} e_k/k, e_k = errors among k safest.

    ``safety`` higher = safer. Ties keep input order (stable sort), the
    same convention as #4 / the audit on the full sample.
    """
    safety = np.asarray(safety, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    order = np.argsort(-safety, kind="stable")
    co = correct[order]
    e = np.cumsum(~co)
    risk = e / np.arange(1, len(co) + 1)
    return float(risk.mean())


def oracle_aurc(n_errors, n):
    if n_errors == 0:
        return 0.0
    k = np.arange(1, n + 1)
    e = np.clip(k - (n - n_errors), 0, None)
    return float((e / k).mean())


# ----------------------------------------------------------------------
# OOD detection: AUROC / FPR95 (Mann-Whitney form; ties = 0.5)
# ----------------------------------------------------------------------
def auroc_from_scores(s_in, s_out):
    """AUROC with the shifted/out set as positive; higher score = more OOD.

    Computed as the Mann-Whitney U statistic with midranks (identical
    to sklearn's roc_auc_score, verified in tests).
    """
    s_in = np.asarray(s_in, dtype=np.float64)
    s_out = np.asarray(s_out, dtype=np.float64)
    s = np.r_[s_in, s_out]
    r = rankdata(s)
    n_in, n_out = len(s_in), len(s_out)
    # sum of ranks of the positive (out) group, minus its minimum
    u = r[n_in:].sum() - n_out * (n_out + 1) / 2.0
    return float(u / (n_in * n_out))


def fpr_at_tpr95(s_in, s_out):
    """FPR (in-dist flagged) at the smallest threshold with TPR >= 0.95."""
    s_in = np.asarray(s_in, dtype=np.float64)
    s_out = np.asarray(s_out, dtype=np.float64)
    thr = np.percentile(s_out, 5)  # 95% of shifted flagged
    return float((s_in >= thr).mean())


def detection_metrics(s_in, s_out):
    return dict(auroc=auroc_from_scores(s_in, s_out),
                fpr95=fpr_at_tpr95(s_in, s_out),
                n_in=int(len(s_in)), n_out=int(len(s_out)))


# ----------------------------------------------------------------------
# DeLong test for a paired AUROC difference (DeLong, DeLong & Clarke-
# Pearson 1988; Sun & Xu 2014 formulation).
#
# Two detectors scored on the SAME in-dist (m) and shifted (n) samples.
# Structural components via searchsorted (no O(m*n) matrix):
#   V10_i = (#{Y < X_i} + 0.5 #{Y == X_i}) / n   (in-dist sample i)
#   V01_j = (#{X < Y_j} + 0.5 #{X == Y_j}) / m   (shifted sample j)
# S = S10/m + S01/n with S10, S01 the sample covariances of the V10/V01
# 2-vectors; Var(diff) = l' S l, l = (1, -1); z = diff / sqrt(Var).
# Returns dict(auroc_a, auroc_b, diff, se, z, p_two_sided).
# ----------------------------------------------------------------------
def _structural_components(s_in, s_out):
    s_in = np.asarray(s_in, dtype=np.float64)
    s_out = np.asarray(s_out, dtype=np.float64)
    ys = np.sort(s_out)
    xs = np.sort(s_in)
    # V10_i = P(Y > X_i) + 0.5 P(Y == X_i): shifted scores above in-dist i.
    le = np.searchsorted(ys, s_in, side="right")   # #{Y <= X_i}
    lt = np.searchsorted(ys, s_in, side="left")    # #{Y < X_i}
    v10 = (len(s_out) - le + 0.5 * (le - lt)) / len(s_out)
    # V01_j = P(X < Y_j) + 0.5 P(X == Y_j).
    lt2 = np.searchsorted(xs, s_out, side="left")
    eq2 = np.searchsorted(xs, s_out, side="right") - lt2
    v01 = (lt2 + 0.5 * eq2) / len(s_in)
    return v10, v01


def delong_paired_auroc(s_in_a, s_out_a, s_in_b, s_out_b):
    """Paired DeLong test: AUROC(A) - AUROC(B) on the same samples."""
    from scipy.stats import norm as _norm

    v10_a, v01_a = _structural_components(s_in_a, s_out_a)
    v10_b, v01_b = _structural_components(s_in_b, s_out_b)
    auroc_a = float(v10_a.mean())
    auroc_b = float(v10_b.mean())
    diff = auroc_a - auroc_b
    m, n = len(s_in_a), len(s_out_a)
    V10 = np.column_stack([v10_a, v10_b])
    V01 = np.column_stack([v01_a, v01_b])
    S10 = np.cov(V10, rowvar=False)
    S01 = np.cov(V01, rowvar=False)
    S = S10 / m + S01 / n
    var = float(np.array([1.0, -1.0]) @ S @ np.array([1.0, -1.0]))
    se = float(np.sqrt(max(var, 0.0)))
    if se == 0.0:
        z = 0.0 if diff == 0.0 else float("inf") * np.sign(diff)
        p = 1.0 if diff == 0.0 else 0.0
    else:
        z = diff / se
        p = float(2.0 * (1.0 - _norm.cdf(abs(z))))
    return dict(auroc_a=auroc_a, auroc_b=auroc_b, diff=diff, se=se,
                z=float(z), p_two_sided=p, n_in=m, n_out=n,
                method="DeLong paired AUROC (DeLong et al. 1988; Sun & Xu 2014)")
