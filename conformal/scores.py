"""Conformal scores and probability handling.

Probability source: ensemble-mean logits from the #2 REPRODUCTION
5-seed MLP ensemble. Temperature scaling (T fitted on calib) preserves
the within-sample class ranking, so APS/RAPS orderings are identical
for calibrated and raw probabilities -- only the probability magnitudes
(and therefore the scores, quantiles and set sizes) change.
"""
import numpy as np
from scipy.special import softmax

CLASSES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
N_CLASSES = 9


def ensemble_probs(member_logits, temperature=1.0):
    """Mean the member logits, apply temperature, softmax.

    member_logits: (n_members, n, n_classes) float array.
    temperature: 1.0 = raw ensemble-mean probabilities; T>1 flattens.
    Returns (n, n_classes) probabilities, rows summing to 1.
    """
    mean_logits = np.asarray(member_logits, dtype=np.float64).mean(axis=0)
    return softmax(mean_logits / float(temperature), axis=1)


def finite_sample_quantile(scores, alpha):
    """Standard split-conformal quantile with the finite-sample correction.

    qhat = the ceil((n+1)(1-alpha))-th smallest calibration score
    (capped at the maximum score, i.e. at n). Using this level (rather
    than the plain (1-alpha) quantile) is what gives the marginal
    coverage guarantee P(y in C(x)) >= 1 - alpha under exchangeability.
    """
    scores = np.sort(np.asarray(scores, dtype=np.float64))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(scores[k - 1])


def _sorted_desc(probs):
    """Descending-sorted probs and the permutation that produced them."""
    order = np.argsort(-probs, axis=1)
    sorted_probs = np.take_along_axis(probs, order, axis=1)
    return sorted_probs, order


def _true_rank(sorted_probs, order, y):
    """0-based rank of the true class in the descending order, per sample."""
    # position of class y inside `order`
    pos = np.empty_like(order)
    np.put_along_axis(pos, order, np.arange(order.shape[1])[None, :], axis=1)
    return pos[np.arange(len(y)), y]


def split_scores(probs, y):
    """Split-conformal nonconformity score: 1 - p(true class)."""
    return 1.0 - probs[np.arange(len(y)), y]


def aps_scores(probs, y, rng=None, randomized=True):
    """APS nonconformity score (Romano et al. 2020).

    Cumulative sorted probability up to and including the true class,
    minus u * p_true with u ~ U(0,1) when randomized (the standard
    version; the randomisation is what makes coverage exact rather
    than conservative). With randomized=False the score is the plain
    cumulative mass including the true class (deterministic, conservative).
    """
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
    """RAPS nonconformity score (Angelopoulos et al. 2021).

    APS score + lam * max(rank - k_reg, 0), rank 1-based, i.e. the
    penalty starts once the true class lies beyond the first k_reg
    positions. Defaults k_reg=1, lam=0.01 are the values used in the
    RAPS paper's experiments; they are taken as-is, NOT tuned on any
    evaluation data (see the report's sensitivity table on calib).
    """
    base = aps_scores(probs, y, rng=rng, randomized=randomized)
    sp, order = _sorted_desc(probs)
    rank = _true_rank(sp, order, y)
    penalty = lam * np.maximum(rank + 1 - k_reg, 0)
    return base + penalty
