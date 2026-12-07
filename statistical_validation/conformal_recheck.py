"""Independent re-implementation of the CORRECTED conformal procedure.

Written fresh for this audit from the published definitions (Romano et
al. 2020, Algorithm 1 / S-function; Angelopoulos et al. 2021, Eq. (4)) --
it does not import the audited `conformal` package, so agreement with
`conformal/results/conformal_results.json` is independent evidence.

Published construction (corrected, post-audit):
  * Score (randomised APS): for the true class at rank r (1-based),
    s = sum of sorted probs through rank r  -  u * p_true, u ~ U(0,1).
    (Distributionally identical to the cum-before + u*p_true form.)
  * RAPS: s + lam * max(rank - k_reg, 0), rank 1-based.
  * Split: s = 1 - p_true.
  * qhat: ceil((n+1)(1-alpha))-th smallest calib score (finite-sample
    correction), capped at the maximum score.
  * Set (exact inversion): include the class at each rank iff its score
    <= qhat. The running score is non-decreasing in rank, so the set is
    a prefix, possibly empty. An empty inversion is replaced by the
    argmax (standard guard, e.g. TorchCP) -- sets are always non-empty
    and always contain the argmax.
  * Deterministic APS (randomized=False): score = cumulative mass
    through the rank, no u draw.

RNG protocol (replicated exactly from run_conformal.py so randomised
results are comparable): a fresh np.random.default_rng(0) per
(method, alpha) instance; fit consumes one uniform per calib sample;
each predict_sets call consumes one uniform per sample, in the call
order calib -> val -> crcval. Any deviation from this protocol changes
the randomised draws and therefore the sets -- it is documented, not
hidden, and the comparison reports exact set agreement.
"""
import numpy as np

METHODS = ("split", "aps", "raps")


def _sorted_desc(probs):
    order = np.argsort(-probs, axis=1)
    return np.take_along_axis(probs, order, axis=1), order


def _true_rank(sorted_probs, order, y):
    pos = np.empty_like(order)
    np.put_along_axis(pos, order, np.arange(order.shape[1])[None, :], axis=1)
    return pos[np.arange(len(y)), y]


def finite_sample_quantile(scores, alpha):
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(scores[k - 1])


def split_scores(probs, y):
    return 1.0 - probs[np.arange(len(y)), y]


def aps_scores(probs, y, rng=None, randomized=True):
    sp, order = _sorted_desc(probs)
    rank = _true_rank(sp, order, y)
    cum = np.cumsum(sp, axis=1)
    cum_incl = cum[np.arange(len(y)), rank]
    p_true = probs[np.arange(len(y)), y]
    if randomized:
        if rng is None:
            rng = np.random.default_rng(0)
        u = rng.random(len(y))
        return cum_incl - u * p_true
    return cum_incl


def raps_scores(probs, y, k_reg=1, lam=0.01, rng=None, randomized=True):
    base = aps_scores(probs, y, rng=rng, randomized=randomized)
    sp, order = _sorted_desc(probs)
    rank = _true_rank(sp, order, y)
    return base + lam * np.maximum(rank + 1 - k_reg, 0)


class IndependentConformal:
    """Fresh predictor for one (method, alpha). Mirrors the corrected
    published construction; does not import the audited package."""

    def __init__(self, method, alpha, seed=0, k_reg=1, lam=0.01,
                 randomized=True):
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}")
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

    def _scores(self, probs, y):
        if self.method == "split":
            return split_scores(probs, y)
        if self.method == "aps":
            return aps_scores(probs, y, rng=self.rng,
                              randomized=self.randomized)
        return raps_scores(probs, y, k_reg=self.k_reg, lam=self.lam,
                           rng=self.rng, randomized=self.randomized)

    def fit(self, calib_probs, calib_y):
        scores = self._scores(np.asarray(calib_probs, dtype=np.float64),
                              np.asarray(calib_y))
        self.qhat = finite_sample_quantile(scores, self.alpha)
        return self

    def predict_sets(self, probs):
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
            score_cum = cum - u[:, None] * sp
        else:
            score_cum = cum
        if self.method == "raps":
            rank1 = np.arange(k)[None, :] + 1
            score_cum = score_cum + self.lam * np.maximum(rank1 - self.k_reg, 0)
        # Exact inversion: include iff score <= qhat; empty -> argmax.
        keep = score_cum <= self.qhat
        empty = ~keep.any(axis=1)
        if empty.any():
            keep[np.arange(n)[empty], 0] = True
        sets = np.zeros((n, k), dtype=bool)
        np.put_along_axis(sets, order, keep, axis=1)
        return sets


def top1_sets(probs):
    n, k = probs.shape
    sets = np.zeros((n, k), dtype=bool)
    sets[np.arange(n), np.argmax(probs, axis=1)] = True
    return sets
