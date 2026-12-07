"""Core metric functions for the Statistical Validation & Robustness Audit.

All definitions are stated here and used consistently everywhere in this
package. They are independent re-implementations (written fresh for this
audit); agreement with the numbers reported by improvements #2/#3/#4 is
therefore evidence, not a tautology.

Definitions
-----------
* Probabilities: ensemble-mean logits, temperature-divided, softmax.
  Primary variant: T = T_ens (1.3098, fitted on calib in #2). Raw variant:
  T = 1.0. Both are reported where relevant.
* Accuracy: fraction of argmax predictions equal to the true label.
* Macro F1: unweighted mean of per-class F1 (9 classes).
* NLL: mean -log p(true class) on the given probabilities.
* Brier: mean sum of squared errors between the one-hot label and the
  probability vector.
* ECE: standard 15 equal-width bins on [0, 1] of the max probability
  (confidence). ECE = sum_b (n_b / N) * |acc_b - conf_b|.
* Selective risk at coverage c: r(k) = e_k / k with k = round(c * N),
  e_k = errors among the k safest (accepted) samples. Safety: higher =
  safer. Ties keep input order (stable sort), same as #4.
* AURC (Geifman & El-Yaniv, exact form, same as #4):
  AURC = (1/N) * sum_{k=1..N} r(k) = (1/N) * sum_k e_k / k, evaluated at
  every k (no binning). Oracle AURC: optimal ranking (all correct first,
  all E errors last). Excess AURC = AURC - oracle AURC.
* Coverage at fixed risk t: LARGEST coverage k/N with r(k) <= t.
* Conformal set metrics: coverage = fraction of samples whose true label
  is in the set; mean_size = mean set cardinality; singleton/empty
  fractions; per-class coverage and mean size.
* Uncertainty direction: for ranking, a *risk* score (higher = riskier)
  is negated to a safety value. Signals: conf and margin are safeties
  (higher = safer); entropy, MI, KNN, Mahalanobis, energy are risks.
"""
import numpy as np
from scipy.special import softmax

CLASSES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
N_CLASSES = 9


def ensemble_probs(member_logits, temperature=1.0):
    """Mean the member logits, apply temperature, softmax.

    member_logits: (n_members, n, n_classes). Returns (n, n_classes).
    """
    mean_logits = np.asarray(member_logits, dtype=np.float64).mean(axis=0)
    return softmax(mean_logits / float(temperature), axis=1)


def accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean())


def confusion_matrix(y_true, y_pred, n_classes=N_CLASSES):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    return np.bincount(y_true * n_classes + y_pred,
                       minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def per_class_prf(y_true, y_pred, n_classes=N_CLASSES):
    """Per-class precision / recall / F1 from the confusion matrix.

    Returns list of dicts in CLASSES order. Zero-division gives 0.0
    (documented; no class has zero samples in this data).
    """
    cm = confusion_matrix(y_true, y_pred, n_classes)
    out = []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        out.append({"class": CLASSES[c], "n": int(cm[c, :].sum()),
                    "precision": float(prec), "recall": float(rec),
                    "f1": float(f1), "errors": int(fn)})
    return out


def macro_f1(y_true, y_pred, n_classes=N_CLASSES):
    prf = per_class_prf(y_true, y_pred, n_classes)
    return float(np.mean([d["f1"] for d in prf]))


def nll(probs, y_true):
    """Mean negative log-likelihood of the true class."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-15, 1.0)
    return float(-np.log(p).mean())


def brier_score(probs, y_true, n_classes=N_CLASSES):
    """Mean sum of squared errors between one-hot label and probs."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def ece(probs, y_true, n_bins=15):
    """Expected calibration error, 15 equal-width bins on confidence.

    Confidence = max probability; accuracy = argmax correct in bin.
    Returns dict(ece, per-bin detail). Empty bins contribute 0.
    """
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    total = 0.0
    bins = []
    for b in range(n_bins):
        m = idx == b
        n_b = int(m.sum())
        if n_b == 0:
            bins.append({"bin": b, "n": 0, "acc": None, "conf": None})
            continue
        acc_b = float(correct[m].mean())
        conf_b = float(conf[m].mean())
        total += (n_b / len(y_true)) * abs(acc_b - conf_b)
        bins.append({"bin": b, "n": n_b, "acc": acc_b, "conf": conf_b})
    return {"ece": float(total), "n_bins": n_bins, "bins": bins}


def sort_by_safety(safety, correct):
    """Order samples safest-first. Ties keep input order (stable sort)."""
    safety = np.asarray(safety, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    if safety.shape != correct.shape:
        raise ValueError("safety and correct must have the same shape")
    if len(safety) == 0:
        raise ValueError("empty input")
    order = np.argsort(-safety, kind="stable")
    return correct[order], order


def risk_coverage_curve(safety, correct):
    """Full risk-coverage curve. Returns dict of arrays (length N)."""
    ordered, _ = sort_by_safety(safety, correct)
    n = len(ordered)
    errors = np.cumsum(~ordered)
    k = np.arange(1, n + 1)
    return dict(coverage=k / n, risk=errors / k, errors=errors, accepted=k)


def aurc(safety, correct):
    """AURC = (1/N) * sum_k e_k / k (exact, every k)."""
    curve = risk_coverage_curve(safety, correct)
    return float(curve["risk"].mean())


def oracle_aurc(n_errors, n):
    """AURC of the optimal ranking (all correct first, errors last)."""
    if n_errors <= 0:
        return 0.0
    if n_errors >= n:
        return 1.0
    k = np.arange(n - n_errors + 1, n + 1)
    e = k - (n - n_errors)
    return float((e / k).sum() / n)


def excess_aurc(safety, correct):
    n = len(correct)
    return aurc(safety, correct) - oracle_aurc(int((~np.asarray(correct)).sum()), n)


def coverage_at_risk(safety, correct, target_risk):
    """Largest coverage with selective risk <= target_risk."""
    curve = risk_coverage_curve(safety, correct)
    ok = np.where(curve["risk"] <= target_risk)[0]
    if len(ok) == 0:
        return dict(coverage=0.0, accepted=0, errors=0, risk=float("nan"))
    k = int(ok.max())
    return dict(coverage=float(curve["coverage"][k]),
                accepted=int(curve["accepted"][k]),
                errors=int(curve["errors"][k]),
                risk=float(curve["risk"][k]))


def risk_at_coverage(safety, correct, coverage):
    """Selective risk at a fixed coverage (k = round(coverage * N))."""
    if not 0.0 < coverage <= 1.0:
        raise ValueError("coverage must be in (0, 1]")
    curve = risk_coverage_curve(safety, correct)
    n = len(correct)
    k = int(round(coverage * n))
    k = max(1, min(n, k))
    idx = k - 1
    return dict(coverage=float(curve["coverage"][idx]),
                accepted=int(curve["accepted"][idx]),
                errors=int(curve["errors"][idx]),
                risk=float(curve["risk"][idx]),
                selective_accuracy=float(1.0 - curve["risk"][idx]))


def evaluate_sets(sets, y):
    """Conformal set metrics (independent re-implementation).

    sets: boolean (n, n_classes) membership. Returns coverage,
    mean/median size, singleton/empty fractions, size counts, per-class
    coverage and mean size.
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
