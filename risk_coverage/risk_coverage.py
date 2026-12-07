"""Risk-coverage (selective prediction) evaluation for PathoTrust v3.

Improvement #4 of the v3 master prompt. Works purely from the saved
REPRODUCTION logits / signals of #2 -- no retraining, no .pkl loads.

Definitions (stated once, used consistently everywhere in this module):

  * A ranking score assigns every sample a *safety* value: higher = safer,
    accepted first. For risk-oriented signals (entropy, MI, KNN) safety is
    the negated signal; for confidence safety is the confidence itself.
  * Selective risk at coverage k/N: r(k) = e_k / k, where e_k is the number
    of errors among the k safest (accepted) samples. Selective accuracy is
    1 - r(k).
  * AURC (area under the risk-coverage curve), Geifman & El-Yaniv style:
        AURC = (1/N) * sum_{k=1..N} r(k) = (1/N) * sum_{k=1..N} e_k / k.
    The curve is evaluated at every k (no binning), so the number is exact
    for the given ranking, not a trapezoidal approximation of a binned curve.
  * Oracle AURC: the same formula with the optimal ranking, i.e. all
    correct samples first, all E errors last:
        e_k = 0            for k <= N - E
        e_k = k - (N - E)  for k >  N - E.
  * Excess AURC = AURC - oracle AURC. It is 0 for a perfect ranking and
    isolates ranking quality from the base error rate (a head with fewer
    errors has a lower oracle AURC, so raw AURC alone is not comparable
    across heads with different error counts).
  * Coverage at fixed risk t: the LARGEST coverage k/N such that r(k) <= t.
    (Risk is not monotone in k, so this is a max, not a first crossing.)
  * Risk at fixed coverage c: r(k) with k = round(c * N).

  * V3 combined trust score (primary definition): for each of the 7 V3
    signals, convert the raw value to a risk percentile rank against the
    CALIB distribution of that signal (0 = safest in calib, 1 = riskiest;
    conf and margin are inverted since higher is safer). The V3 trust
    score is the mean of the 7 ranks -- a rank-average / Borda-style
    combination. It is a fixed function once CALIB is fixed (no refitting
    per split), uses all 7 signals without thresholds, and is scale-free.
    For the seed-0 single head, MI is identically 0 (no ensemble to
    disagree), so the seed-0 score averages the other 6 signals only.

Val-optimism caveat (#1): val metrics are optimistic (same-slide tiles
almost certainly mixed across train/val/calib; only CRC-VAL is a clean
generalisation estimate). Every val-based number in this step carries it.
"""
import numpy as np

SIGNALS = ("conf", "entropy", "margin", "mi", "knn", "maha", "energy")
# Signals where HIGHER raw value = SAFER (inverted when ranking by risk).
SAFER_HIGH = ("conf", "margin")


def sort_by_safety(safety, correct):
    """Order samples safest-first. Returns (ordered_correct, order).

    Ties in safety keep input order (stable sort) so the result is
    deterministic.
    """
    safety = np.asarray(safety, dtype=np.float64)
    correct = np.asarray(correct, dtype=bool)
    if safety.shape != correct.shape:
        raise ValueError("safety and correct must have the same shape")
    if len(safety) == 0:
        raise ValueError("empty input")
    order = np.argsort(-safety, kind="stable")
    return correct[order], order


def risk_coverage_curve(safety, correct):
    """Full risk-coverage curve. Returns dict with arrays (length N):
    coverage (k/N), risk (e_k/k), errors (e_k), accepted (k)."""
    ordered, _ = sort_by_safety(safety, correct)
    n = len(ordered)
    errors = np.cumsum(~ordered)
    k = np.arange(1, n + 1)
    risk = errors / k
    return dict(coverage=k / n, risk=risk, errors=errors, accepted=k)


def aurc(safety, correct):
    """AURC = (1/N) * sum_k e_k / k over the ranking induced by safety."""
    curve = risk_coverage_curve(safety, correct)
    return float(curve["risk"].mean())


def oracle_aurc(n_errors, n):
    """AURC of the optimal ranking (all correct first, errors last)."""
    if n_errors <= 0:
        return 0.0
    if n_errors >= n:
        # Every sample is an error: e_k = k, risk = 1 everywhere.
        return 1.0
    k = np.arange(n - n_errors + 1, n + 1)
    e = k - (n - n_errors)
    return float((e / k).sum() / n)


def excess_aurc(safety, correct):
    """AURC minus the oracle AURC for the same error count."""
    n = len(correct)
    return aurc(safety, correct) - oracle_aurc(int((~np.asarray(correct)).sum()), n)


def coverage_at_risk(safety, correct, target_risk):
    """Largest coverage with selective risk <= target_risk.

    Returns dict(coverage, accepted, errors, risk). If even k=1 exceeds
    the target, coverage is 0.0 with accepted=0.
    """
    curve = risk_coverage_curve(safety, correct)
    ok = np.where(curve["risk"] <= target_risk)[0]
    if len(ok) == 0:
        return dict(coverage=0.0, accepted=0, errors=0, risk=float("nan"))
    k = int(ok.max())  # largest k with risk <= target
    return dict(coverage=float(curve["coverage"][k]),
                accepted=int(curve["accepted"][k]),
                errors=int(curve["errors"][k]),
                risk=float(curve["risk"][k]))


def risk_at_coverage(safety, correct, coverage):
    """Selective risk at a fixed coverage. Returns dict(coverage, accepted,
    errors, risk, selective_accuracy)."""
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


def percentile_ranks(values, reference):
    """Risk percentile rank of each value against a reference distribution.

    Returns an array in [0, 1]: 0 = safest (below the whole reference),
    1 = riskiest (above the whole reference). Ties use the average rank:
    rank = (#ref < v + 0.5 * #ref == v) / len(ref). This is monotone in v.
    """
    values = np.asarray(values, dtype=np.float64)
    ref = np.sort(np.asarray(reference, dtype=np.float64))
    if len(ref) == 0:
        raise ValueError("empty reference")
    lo = np.searchsorted(ref, values, side="left")
    hi = np.searchsorted(ref, values, side="right")
    return (lo + 0.5 * (hi - lo)) / len(ref)


def v3_trust_score(signals, ref_signals, exclude=()):
    """Rank-average V3 trust score (higher = riskier).

    signals / ref_signals: dicts of (N,) arrays keyed by signal name.
    Each signal is converted to a risk percentile rank against its CALIB
    reference; conf/margin are inverted (higher raw = safer). Returns the
    mean rank across the included signals. `exclude` lists signals to
    skip (e.g. "mi" for a single head, where it is identically 0).
    """
    included = [s for s in SIGNALS if s not in exclude]
    if not included:
        raise ValueError("no signals included")
    ranks = []
    for s in included:
        r = percentile_ranks(signals[s], ref_signals[s])
        if s in SAFER_HIGH:
            r = 1.0 - r
        ranks.append(r)
    return np.mean(ranks, axis=0), included


def score_safety(signals, ref_signals, name, exclude=()):
    """Safety value (higher = safer) for one of the five ranking scores.

    name in {"conf", "entropy", "mi", "knn", "v3_trust"}.
    For "v3_trust" the safety is the negated rank-average trust score.
    """
    if name == "v3_trust":
        trust, _ = v3_trust_score(signals, ref_signals, exclude=exclude)
        return -trust
    if name == "conf":
        return np.asarray(signals["conf"], dtype=np.float64)
    if name in ("entropy", "mi", "knn"):
        return -np.asarray(signals[name], dtype=np.float64)
    raise ValueError(f"unknown score name: {name!r}")


def evaluate_scores(scores, correct):
    """Full metric set for a dict of {score_name: safety array}.

    Returns {name: dict(aurc, excess_aurc, oracle_aurc,
    coverage_at_risk{0.0, 0.001, 0.01}, risk_at_coverage{0.90, 0.95, 0.99},
    n, errors)}.
    """
    correct = np.asarray(correct, dtype=bool)
    n = len(correct)
    n_err = int((~correct).sum())
    oracle = oracle_aurc(n_err, n)
    out = {}
    for name, safety in scores.items():
        a = aurc(safety, correct)
        out[name] = dict(
            aurc=a,
            oracle_aurc=oracle,
            excess_aurc=a - oracle,
            n=n,
            errors=n_err,
            coverage_at_risk={
                "0.0%": coverage_at_risk(safety, correct, 0.0),
                "0.1%": coverage_at_risk(safety, correct, 0.001),
                "1%": coverage_at_risk(safety, correct, 0.01),
            },
            risk_at_coverage={
                "90%": risk_at_coverage(safety, correct, 0.90),
                "95%": risk_at_coverage(safety, correct, 0.95),
                "99%": risk_at_coverage(safety, correct, 0.99),
            },
        )
    return out


def threshold_transfer(safety_val, correct_val, safety_test, correct_test,
                       target_risk=0.001):
    """Apply the val-chosen threshold to a test split.

    The threshold is the safety value at the largest val coverage whose
    risk <= target_risk (the val coverage@risk operating point). Samples
    with safety >= threshold are accepted on the test split. Returns
    dict(val_threshold, val_coverage, val_accepted, val_errors,
    test_coverage, test_accepted, test_errors, test_risk).
    """
    op = coverage_at_risk(safety_val, correct_val, target_risk)
    if op["accepted"] == 0:
        raise ValueError("no val operating point at this risk target")
    ordered_safety = np.sort(np.asarray(safety_val, dtype=np.float64))[::-1]
    thr = float(ordered_safety[op["accepted"] - 1])
    accept = np.asarray(safety_test, dtype=np.float64) >= thr
    n_test = len(correct_test)
    n_acc = int(accept.sum())
    n_err = int((~np.asarray(correct_test, dtype=bool) & accept).sum())
    return dict(val_threshold=thr,
                val_coverage=op["coverage"],
                val_accepted=op["accepted"],
                val_errors=op["errors"],
                test_coverage=n_acc / n_test,
                test_accepted=n_acc,
                test_errors=n_err,
                test_risk=(n_err / n_acc) if n_acc else float("nan"))


def per_class_curve(safety, correct, y, class_idx):
    """Risk-coverage curve restricted to samples whose TRUE label is
    class_idx. Returns the curve dict plus n / errors of the subset."""
    mask = np.asarray(y) == class_idx
    curve = risk_coverage_curve(np.asarray(safety)[mask],
                                np.asarray(correct)[mask])
    curve["n"] = int(mask.sum())
    curve["errors_total"] = int((~np.asarray(correct)[mask]).sum())
    return curve
