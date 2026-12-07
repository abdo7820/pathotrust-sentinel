"""Bootstrap inference for the Statistical Validation & Robustness Audit.

Protocol (documented once, used for every interval in this audit):
  * Unit resampled: ONE TILE (image). No patient/slide identifiers exist
    in the data (see Task B1), so cluster resampling is impossible.
  * Method: nonparametric percentile bootstrap, B replicates, sampling
    with replacement, fixed seed (default 0) via np.random.default_rng.
  * Interval: 95% percentile interval [2.5th, 97.5th] of the bootstrap
    distribution (also reported: bootstrap mean and standard error).
  * Paired comparisons: the SAME resampled index array is used for both
    methods in each replicate, so the difference distribution is a paired
    bootstrap; the interval for A - B is the percentile interval of the
    per-replicate differences.
  * Interpretation: ALL intervals in this audit are EXPLORATORY
    (image-level / tile-level). They quantify sampling variability over
    tiles, NOT over patients or slides, and are therefore potentially
    overconfident for generalisation to new patients/slides/hospitals.
    They must never be presented as patient-level confidence intervals.
  * Zero-event rates: when the point estimate is 0 errors (e.g. the V3
    reliable-set error rate), the percentile bootstrap distribution is
    degenerate at 0. For those rates the exact Clopper-Pearson binomial
    interval is reported instead (documented per metric).
"""
import numpy as np
from scipy.stats import beta as _beta


def percentile_ci(values, level=0.95):
    """Percentile CI of a bootstrap distribution.

    Returns dict(mean, se, lo, hi, level). `values`: (B,) array.
    """
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return dict(mean=float("nan"), se=float("nan"),
                    lo=float("nan"), hi=float("nan"), level=level)
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(v, [a, 1.0 - a])
    return dict(mean=float(v.mean()), se=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                lo=float(lo), hi=float(hi), level=level)


def clopper_pearson(k, n, level=0.95):
    """Exact binomial confidence interval for k successes in n trials.

    Used for rates with zero (or very few) observed events, where the
    percentile bootstrap is degenerate. Returns dict(lo, hi, level).
    """
    if n <= 0:
        return dict(lo=float("nan"), hi=float("nan"), level=level)
    a = (1.0 - level) / 2.0
    lo = 0.0 if k == 0 else float(_beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(_beta.ppf(1.0 - a, k + 1, n - k))
    return dict(lo=lo, hi=hi, level=level)


def bootstrap_indices(n, n_reps, seed=0):
    """Fixed-seed resampled index arrays, shape (n_reps, n)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_reps, n))


def paired_difference_ci(values_a, values_b, level=0.95):
    """Percentile CI of the paired per-replicate difference A - B.

    values_a / values_b: (B,) bootstrap distributions computed on the
    SAME resamples. Returns dict(mean_diff, se, lo, hi, level,
    includes_zero).
    """
    d = np.asarray(values_a, dtype=np.float64) - np.asarray(values_b, dtype=np.float64)
    d = d[np.isfinite(d)]
    a = (1.0 - level) / 2.0
    lo, hi = np.quantile(d, [a, 1.0 - a])
    return dict(mean_diff=float(d.mean()),
                se=float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                lo=float(lo), hi=float(hi), level=level,
                includes_zero=bool(lo <= 0.0 <= hi))
