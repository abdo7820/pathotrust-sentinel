"""Trust Engine V3 component ablations with CIs (#7, item 5).

Leave-one-signal-out on the #2 rule, exactly as #2 did it: every
variant's thresholds are re-fit on CALIB under the same <= 0.01
accepted-set-error constraint (``trust_engine_v3.thresholds.
fit_thresholds`` reused, not copied), then applied to val and to
frozen CRC-VAL reporting. The full 7-signal V3 rule is the reference.

Bootstrap CIs (new here; #2 reported points only): thresholds are
FROZEN (fitted once on full calib); only the evaluation set is
resampled (B=1000, tile-level, exploratory). Per replicate: review
rate, errors caught (count AND fraction of the errors present in that
resample), reliable error rate. Paired differences vs the full rule use
the SAME resamples, so the review-rate cost of each component and the
change in errors caught are paired comparisons.
"""
import numpy as np

from .metrics import percentile_ci, paired_difference_ci

UNC_FULL = ("conf", "entropy", "margin", "mi")
OOD_FULL = ("knn", "maha", "energy")
ALL_SIGNALS = UNC_FULL + OOD_FULL


def variant_signal_lists(drop):
    """(unc, ood) tuples for the full rule minus one signal."""
    unc = tuple(s for s in UNC_FULL if s != drop)
    ood = tuple(s for s in OOD_FULL if s != drop)
    return unc, ood


def run_variant(T, drop, sig_calib, y_calib, sig_val, y_val, sig_crc,
                y_crc):
    """One leave-one-out variant (drop=None means the full V3 rule)."""
    if drop is None:
        unc, ood = UNC_FULL, OOD_FULL
        name = "full V3 (7 signals)"
    else:
        unc, ood = variant_signal_lists(drop)
        name = f"V3 minus {drop}"
    thr, rep = T.fit_thresholds(sig_calib, y_calib, sig_calib["pred"],
                                unc_signals=unc, ood_signals=ood)
    out = {"variant": name, "dropped": drop, "unc_signals": list(unc),
           "ood_signals": list(ood), "chosen_q": rep["chosen_q"],
           "calib_review_rate": rep["calib_review_rate"],
           "calib_reliable_error": rep["calib_reliable_error"],
           "calib_errors_caught": rep["calib_errors_caught"],
           "constraint_met": rep["constraint_met"],
           "thresholds": {k: float(v) for k, v in thr.items()}}
    for split, sig, y in (("val", sig_val, y_val), ("crcval", sig_crc, y_crc)):
        cats, _, _ = T.decide(sig, thr, unc, ood)
        ev = T.evaluate(cats, y, sig["pred"])
        out[split] = ev
    return out, thr, (unc, ood)


def bootstrap_variant(T, thr, unc, ood, sig_eval, y_eval, n_reps=1000,
                      seed=30):
    """Bootstrap the operating point of one fitted variant on one split.

    Thresholds frozen; evaluation indices resampled. Returns raw
    replicate arrays for review rate, errors caught (count + fraction
    of errors present), and reliable error rate.
    """
    rng = np.random.default_rng(seed)
    n = len(y_eval)
    correct = sig_eval["pred"] == y_eval
    cats_full, _, _ = T.decide(sig_eval, thr, unc, ood)
    reliable_full = cats_full == "Reliable Prediction"
    reps = {"review_rate": [], "errors_caught": [],
            "errors_caught_frac": [], "errors_present": [],
            "reliable_error_rate": []}
    for _ in range(n_reps):
        idx = rng.integers(0, n, n)
        rel = reliable_full[idx]
        cor = correct[idx]
        reps["review_rate"].append(float((~rel).mean()))
        n_err = int((~cor).sum())
        reps["errors_present"].append(n_err)
        caught = int((~cor & ~rel).sum())
        reps["errors_caught"].append(caught)
        reps["errors_caught_frac"].append(caught / max(n_err, 1))
        reps["reliable_error_rate"].append(
            float((~cor & rel).sum() / max(rel.sum(), 1)))
    return reps


def summarise_reps(reps, level=0.95):
    """Percentile-CI summary of raw bootstrap replicate arrays."""
    out = {}
    for k, v in reps.items():
        out[k] = percentile_ci(np.asarray(v, dtype=np.float64), level=level)
    return out


def paired_review_diff(reps_a, reps_b, level=0.95):
    """Paired CI for (review rate A - review rate B) on same resamples."""
    return paired_difference_ci(np.asarray(reps_a["review_rate"]),
                                np.asarray(reps_b["review_rate"]),
                                level=level)
