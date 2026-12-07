"""Threshold fitting and the 4-category decision rule for Trust Engine V3.

Risk constraint (v2 constraint, kept unchanged): the accepted set
(Reliable Prediction) must have error <= TARGET_ERROR (0.01) on CALIB.

Fitting procedure (CALIB only, nothing arbitrary):
  1. conf_thr: the v2 method -- smallest calibrated confidence such that
     accepting on confidence alone has error <= TARGET_ERROR.
  2. Every other signal gets a threshold from ONE shared percentile q:
     uncertainty signals (entropy, MI) at the q-th percentile among
     calib-CORRECT samples; margin at the (100-q)-th percentile among
     calib-correct; OOD signals (KNN, Mahalanobis, energy) at the q-th
     percentile of all calib (all in-distribution).
     q is chosen by grid search over {90, 92.5, 95, 97.5, 99} on CALIB:
     the smallest review rate whose accepted-set error <= TARGET_ERROR.
     If no q satisfies the constraint, the q with the smallest
     accepted-set error is chosen and the violation is reported.
  3. A stricter "watch" level is NOT introduced: Human Review Required
     is defined purely by signal count (see decide), so no extra
     threshold is invented.

Decision rule (per sample, n_unc = # uncertainty signals triggered,
n_ood = # OOD signals triggered):
  Reliable Prediction:      n_unc == 0 and n_ood == 0
  Uncertain Prediction:     n_unc == 1 and n_ood == 0
  OOD Detection:            n_ood >= 1 and n_unc < 2
  Human Review Required:    n_unc >= 2 (with or without OOD signals)

Review set = everything not Reliable. "Errors caught" = fraction of
all errors that fall outside Reliable.
"""
import numpy as np

TARGET_ERROR = 0.01
Q_GRID = (90.0, 92.5, 95.0, 97.5, 99.0)

CATEGORIES = ("Reliable Prediction", "Uncertain Prediction",
              "OOD Detection", "Human Review Required")
RELIABLE, UNCERTAIN, OOD, REVIEW = CATEGORIES


def _conf_threshold(conf, correct, target_error=TARGET_ERROR):
    """Smallest conf such that accepting on conf alone has error <= target."""
    order = np.argsort(-conf)
    err = np.cumsum(~correct[order]) / (np.arange(len(order)) + 1)
    ok = np.where(err <= target_error)[0]
    return float(conf[order][ok.max()]) if len(ok) else 1.0


def _signal_thresholds(signals, correct, q, unc_signals, ood_signals):
    """Per-signal thresholds at shared percentile q (correct-only for
    uncertainty signals, all-in-dist for OOD signals). Only the signals
    listed in unc_signals / ood_signals are computed."""
    thr = {}
    for s in unc_signals:
        if s == "conf":
            continue  # conf threshold comes from the v2 method, not a percentile
        if s in ("entropy", "mi"):
            thr[s] = float(np.percentile(signals[s][correct], q))
        elif s == "margin":
            thr[s] = float(np.percentile(signals["margin"][correct], 100 - q))
    for s in ood_signals:
        thr[s] = float(np.percentile(signals[s], q))
    return thr


def decide(signals, thr, unc_signals=("conf", "entropy", "margin", "mi"),
           ood_signals=("knn", "maha", "energy")):
    """signals: dict of (N,) arrays. thr: dict of thresholds.
    unc_signals / ood_signals: which signals count toward n_unc / n_ood
    (lets the ablation run the same rule on a signal subset).
    Trigger directions: conf and margin trigger when BELOW threshold,
    all others when ABOVE. Returns (categories, n_unc, n_ood)."""
    n_unc = np.zeros(len(signals["conf"]), dtype=int)
    for s in unc_signals:
        if s in ("conf", "margin"):
            n_unc += (signals[s] < thr[s]).astype(int)
        else:
            n_unc += (signals[s] > thr[s]).astype(int)
    n_ood = np.zeros(len(signals["conf"]), dtype=int)
    for s in ood_signals:
        n_ood += (signals[s] > thr[s]).astype(int)
    cats = np.full(len(n_unc), RELIABLE, dtype=object)
    cats[(n_ood == 0) & (n_unc == 1)] = UNCERTAIN
    cats[(n_ood >= 1) & (n_unc < 2)] = OOD
    cats[n_unc >= 2] = REVIEW
    return cats, n_unc, n_ood


def evaluate(cats, y, pred):
    """Operating-point summary. y/pred: true/predicted labels."""
    correct = pred == y
    reliable = cats == RELIABLE
    n_err = int((~correct).sum())
    return dict(n=len(y),
                accuracy=float(correct.mean()),
                errors=int(n_err),
                review_rate=float((~reliable).mean()),
                errors_caught=int((~correct & ~reliable).sum()),
                errors_caught_frac=float((~correct & ~reliable).sum() / max(n_err, 1)),
                reliable_error=float((~correct & reliable).sum() / max(reliable.sum(), 1)),
                reliable_n=int(reliable.sum()),
                category_counts={c: int((cats == c).sum()) for c in CATEGORIES},
                category_errors={c: int((~correct & (cats == c)).sum())
                                 for c in CATEGORIES})


def fit_thresholds(signals, y, pred, target_error=TARGET_ERROR, q_grid=Q_GRID,
                   unc_signals=("conf", "entropy", "margin", "mi"),
                   ood_signals=("knn", "maha", "energy")):
    """Fit thresholds on CALIB. Returns (thr dict, fit report)."""
    correct = pred == y
    conf_thr = _conf_threshold(signals["conf"], correct, target_error)
    best = None
    for q in q_grid:
        thr = _signal_thresholds(signals, correct, q, unc_signals, ood_signals)
        thr["conf"] = conf_thr
        cats, _, _ = decide(signals, thr, unc_signals, ood_signals)
        ev = evaluate(cats, y, pred)
        cand = dict(q=q, thr=thr, calib_review_rate=ev["review_rate"],
                    calib_reliable_error=ev["reliable_error"],
                    calib_errors_caught=ev["errors_caught"],
                    constraint_met=bool(ev["reliable_error"] <= target_error))
        if best is None:
            best = cand
        elif cand["constraint_met"] and (not best["constraint_met"]
                                         or cand["calib_review_rate"] < best["calib_review_rate"]):
            best = cand
        elif (not cand["constraint_met"] and not best["constraint_met"]
              and cand["calib_reliable_error"] < best["calib_reliable_error"]):
            best = cand
    thr = dict(best["thr"])
    report = dict(target_error=target_error, q_grid=list(q_grid),
                  chosen_q=best["q"], conf_thr=conf_thr,
                  calib_review_rate=best["calib_review_rate"],
                  calib_reliable_error=best["calib_reliable_error"],
                  calib_errors_caught=best["calib_errors_caught"],
                  constraint_met=best["constraint_met"])
    return thr, report


def v2_rule(signals, conf_thr=0.5594, unc_thr=8.16e-05, ood_thr=0.2301):
    """The frozen v2 decision rule applied to single-head signals:
    reliable iff conf >= conf_thr AND entropy <= unc_thr AND knn <= ood_thr.
    Returns boolean reliable mask. v2 thresholds were fitted on the frozen
    v2 head; here they are applied unchanged to the REPRODUCTION head so
    the comparison is against the same operating point."""
    return ((signals["conf"] >= conf_thr)
            & (signals["entropy"] <= unc_thr)
            & (signals["knn"] <= ood_thr))
