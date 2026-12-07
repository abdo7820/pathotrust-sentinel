"""Isotonic calibration on top of temperature scaling (#7, item 2).

Method (documented, no CRC-VAL involvement):
  * Base probabilities are the logit-averaged ensemble probs at
    T_ens = 1.3098 (calib-fitted in #2).
  * An isotonic regression is fitted on CALIB ONLY, mapping the model's
    max-probability (confidence) to the empirical correctness indicator.
    ``out_of_bounds='clip'`` so unseen confidences map to the nearest
    fitted value instead of extrapolating.
  * The fitted map is applied to the max probability only; the remaining
    mass (1 - p'_max) is redistributed over the other classes in
    proportion to their original probabilities. This preserves the argmax
    WHENEVER the mapped confidence stays above the rescaled runner-up
    probability — the normal case. It does NOT preserve the argmax when
    the fitted map returns ~0: then the predicted class is zeroed and
    another class takes over (a prediction flip). That degenerate case
    is exactly what happens here, because calib has only 14 samples
    below confidence 0.9 and 5 errors total, so the fitted map is a
    6-point step function mapping conf < ~0.54 to exactly 0.0. The
    flips are quantified in the runner output (``n_argmax_changed``)
    and are part of the finding, not hidden: textbook isotonic
    calibration fitted on a near-perfect calib set is actively harmful.
  * Fitted on calib, evaluated on val + frozen CRC-VAL reporting. Any
    failure to transfer under shift is a finding about calib, not a
    reason to refit: refitting on CRC-VAL is forbidden.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression


def fit_isotonic(calib_probs, calib_correct):
    """Fit the confidence->correctness isotonic map on calib.

    Returns the fitted IsotonicRegression. ``calib_correct`` is boolean.
    """
    conf = np.asarray(calib_probs, dtype=np.float64).max(axis=1)
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(conf, np.asarray(calib_correct, dtype=np.float64))
    return iso


def apply_isotonic(probs, iso):
    """Apply a fitted isotonic map to full probability vectors.

    Argmax-preserving redistribution (see module docstring). Returns a
    new (N, K) array whose rows sum to 1.
    """
    P = np.asarray(probs, dtype=np.float64)
    conf = P.max(axis=1)
    conf_new = np.asarray(iso.predict(conf), dtype=np.float64)
    conf_new = np.clip(conf_new, 0.0, 1.0)
    argmax = P.argmax(axis=1)
    out = np.empty_like(P)
    rest_mass_old = 1.0 - conf
    rest_mass_new = 1.0 - conf_new
    # scale for the non-argmax classes; where the old rest mass is ~0
    # (conf ~ 1) the mass is split uniformly over the other classes.
    scale = np.where(rest_mass_old > 1e-12,
                     rest_mass_new / np.maximum(rest_mass_old, 1e-12),
                     0.0)
    out = P * scale[:, None]
    # uniform split of the new rest mass where the old rest mass was 0
    zero = rest_mass_old <= 1e-12
    if np.any(zero):
        out[zero] = rest_mass_new[zero, None] / (P.shape[1] - 1)
    out[np.arange(len(P)), argmax] = conf_new
    # exact row renormalisation against float drift
    out = out / out.sum(axis=1, keepdims=True)
    return out
