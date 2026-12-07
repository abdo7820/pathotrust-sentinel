"""Conformal predictors: fit quantiles on calib, build sets on new data.

One fitted predictor per (method, alpha). Methods: "split", "aps",
"raps". APS/RAPS use the randomised score with a seeded RNG so results
are reproducible; the RNG stream is consumed in a fixed order
(calib scores first, then each predict call in call order) -- re-fit
to reproduce a run exactly.
"""
import numpy as np

from .scores import (aps_scores, finite_sample_quantile, raps_scores,
                     split_scores)

METHODS = ("split", "aps", "raps")


class ConformalPredictor:
    """Split-conformal predictor for one method and one alpha.

    Fit on calibration probabilities + labels, then predict_sets()
    returns a boolean (n, n_classes) membership matrix.
    """

    def __init__(self, method, alpha, seed=0, k_reg=1, lam=0.01,
                 randomized=True):
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.method = method
        self.alpha = float(alpha)
        self.seed = seed
        self.k_reg = k_reg
        self.lam = lam
        self.randomized = randomized
        self.rng = np.random.default_rng(seed)
        self.qhat = None
        self.n_calib = None

    # -- scoring ------------------------------------------------------
    def _scores(self, probs, y):
        if self.method == "split":
            return split_scores(probs, y)
        if self.method == "aps":
            return aps_scores(probs, y, rng=self.rng,
                              randomized=self.randomized)
        return raps_scores(probs, y, k_reg=self.k_reg, lam=self.lam,
                           rng=self.rng, randomized=self.randomized)

    def fit(self, calib_probs, calib_y):
        """Fit the conformal quantile on the calibration set."""
        scores = self._scores(np.asarray(calib_probs, dtype=np.float64),
                              np.asarray(calib_y))
        self.qhat = finite_sample_quantile(scores, self.alpha)
        self.n_calib = len(calib_y)
        return self

    # -- prediction sets ----------------------------------------------
    def predict_sets(self, probs):
        """Boolean (n, n_classes) membership matrix for the prediction sets.

        split: {y : 1 - p_y <= qhat} -- CAN be empty when even the top
            class has 1 - p_top > qhat (very uncertain sample + small qhat).
        aps/raps: exact inversion of the (randomised, regularised) score --
            include the class at each rank iff its score <= qhat (Romano et
            al. 2020, Algorithm 1 / S-function; Angelopoulos et al. 2021,
            Eq. (4)). The running score is non-decreasing in rank, so the
            set is a prefix of the sorted order, possibly empty; an empty
            inversion is replaced by the argmax (standard guard, e.g.
            TorchCP), so sets are always non-empty and always contain the
            argmax.
        """
        probs = np.asarray(probs, dtype=np.float64)
        n, k = probs.shape
        if self.qhat is None:
            raise RuntimeError("fit() before predict_sets()")
        if self.method == "split":
            return (1.0 - probs) <= self.qhat
        order = np.argsort(-probs, axis=1)
        sp = np.take_along_axis(probs, order, axis=1)
        cum = np.cumsum(sp, axis=1)
        if self.randomized:
            u = self.rng.random(n)
            # randomised score of the class at each rank: cumulative mass
            # through that rank minus u * its probability (Romano et al.
            # 2020; Angelopoulos et al. 2021, Eq. (4), up to the u <-> 1-u
            # convention, which is distributionally identical).
            score_cum = cum - u[:, None] * sp
        else:
            score_cum = cum
        if self.method == "raps":
            rank1 = np.arange(k)[None, :] + 1  # 1-based rank
            score_cum = score_cum + self.lam * np.maximum(rank1 - self.k_reg, 0)
        # Exact inversion of the score (Romano et al. 2020, Algorithm 1 /
        # S-function; Angelopoulos et al. 2021, Eq. (4)): include the class
        # at each rank iff its score <= qhat. The running score is
        # non-decreasing in rank, so the set is a prefix of the sorted
        # order -- possibly empty. An empty inversion is replaced by the
        # argmax (standard guard, e.g. TorchCP), so sets are always
        # non-empty and always contain the argmax.
        # NOTE (audit 2026-12-07): the previous code used the smallest
        # prefix whose running score REACHED qhat, which always keeps the
        # boundary class and is NOT the published construction -- on the
        # PathoTrust data it added exactly one class to (nearly) every
        # set. See the audit report.
        keep = score_cum <= self.qhat
        empty = ~keep.any(axis=1)
        if empty.any():
            keep[np.arange(n)[empty], 0] = True  # rank 0 = argmax
        sets = np.zeros((n, k), dtype=bool)
        np.put_along_axis(sets, order, keep, axis=1)
        return sets


def top1_sets(probs):
    """Trivial baseline: set = {argmax}. Coverage of this baseline is
    exactly the top-1 accuracy."""
    n, k = probs.shape
    sets = np.zeros((n, k), dtype=bool)
    sets[np.arange(n), np.argmax(probs, axis=1)] = True
    return sets
