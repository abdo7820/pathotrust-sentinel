"""Tests for the conformal prediction module (improvement #3).

Run:  venv/bin/python -m pytest conformal/tests/ -q
"""
import json
from pathlib import Path

import numpy as np
import pytest

from conformal.conformal import ConformalPredictor, top1_sets
from conformal.evaluate import conditional_coverage, evaluate_sets, v3_categories
from conformal.scores import (aps_scores, ensemble_probs,
                              finite_sample_quantile, raps_scores,
                              split_scores)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "trust_engine_v3" / "results"


# ---------------------------------------------------------------- helpers
def toy_probs(n=2000, n_classes=4, seed=0, sharp=0.9, flip=0.05):
    """Synthetic probs: true class gets `sharp`, rest split uniformly."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, size=n)
    p = np.full((n, n_classes), (1 - sharp) / (n_classes - 1))
    p[np.arange(n), y] = sharp
    # shuffle class order per row so argmax is not always the true class
    flip_idx = rng.random(n) < flip
    p[flip_idx] = p[flip_idx][:, ::-1]
    return p, y


# ---------------------------------------------------------------- scores
def test_finite_sample_quantile_exact():
    scores = np.arange(1, 101, dtype=float)  # n = 100
    # alpha=0.1 -> ceil(101*0.9)=91 -> 91st smallest = 91
    assert finite_sample_quantile(scores, 0.1) == 91.0
    # alpha=0.05 -> ceil(101*0.95)=96 -> 96
    assert finite_sample_quantile(scores, 0.05) == 96.0
    # alpha=0.5 -> ceil(101*0.5)=51 -> 51
    assert finite_sample_quantile(scores, 0.5) == 51.0


def test_split_scores_match_definition():
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    y = np.array([0, 2])
    np.testing.assert_allclose(split_scores(p, y), [0.3, 0.9])


def test_aps_deterministic_score_is_cumulative_mass():
    p = np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3]])
    y = np.array([1, 0])  # ranks 2nd and 3rd
    s = aps_scores(p, y, randomized=False)
    np.testing.assert_allclose(s, [0.8, 1.0])


def test_raps_zero_lambda_equals_aps():
    p, y = toy_probs(n=500, seed=1)
    rng1 = np.random.default_rng(7)
    rng2 = np.random.default_rng(7)
    a = aps_scores(p, y, rng=rng1, randomized=True)
    r = raps_scores(p, y, k_reg=1, lam=0.0, rng=rng2, randomized=True)
    np.testing.assert_allclose(a, r)


def test_raps_penalty_only_beyond_kreg():
    # true class ranked 3rd (0-based rank 2): penalty lam*(3-1)=2*lam
    p = np.array([[0.5, 0.3, 0.15, 0.05]])
    y = np.array([2])
    s = raps_scores(p, y, k_reg=1, lam=0.01, randomized=False)
    assert s[0] == pytest.approx(0.95 + 0.02)
    # true class ranked 1st: no penalty
    s1 = raps_scores(p, np.array([0]), k_reg=1, lam=0.01, randomized=False)
    assert s1[0] == pytest.approx(0.5)


def test_ensemble_probs_temperature_preserves_ranking_and_sums():
    logits = np.random.default_rng(0).normal(size=(3, 50, 9))
    p_raw = ensemble_probs(logits, temperature=1.0)
    p_cal = ensemble_probs(logits, temperature=1.3098)
    assert np.allclose(p_raw.sum(axis=1), 1.0)
    assert np.allclose(p_cal.sum(axis=1), 1.0)
    # same argmax (temperature is a positive rescale of logits)
    assert (p_raw.argmax(axis=1) == p_cal.argmax(axis=1)).all()
    # calibrated is flatter: max prob closer to uniform
    assert p_cal.max(axis=1).mean() < p_raw.max(axis=1).mean()


# ---------------------------------------------------------------- predictor
def test_split_perfect_model_singletons_full_coverage():
    p_cal, y_cal = toy_probs(n=1000, sharp=0.99, seed=2, flip=0.0)
    p_test, y_test = toy_probs(n=1000, sharp=0.99, seed=3, flip=0.0)
    pred = ConformalPredictor("split", alpha=0.1).fit(p_cal, y_cal)
    ev = evaluate_sets(pred.predict_sets(p_test), y_test)
    assert ev["coverage"] >= 0.99
    assert ev["mean_size"] == pytest.approx(1.0, abs=0.05)


def test_aps_raps_sets_nonempty_and_contain_argmax():
    rng = np.random.default_rng(4)
    p = rng.dirichlet(np.ones(9) * 0.5, size=300)
    y = rng.integers(0, 9, size=300)
    for method in ("aps", "raps"):
        pred = ConformalPredictor(method, alpha=0.1, seed=0).fit(p[:150], y[:150])
        sets = pred.predict_sets(p[150:])
        assert (sets.sum(axis=1) >= 1).all()
        assert sets[np.arange(150), p[150:].argmax(axis=1)].all()


def test_split_can_produce_empty_set():
    # qhat tiny (confident calib) + very uncertain test sample
    p_cal = np.tile(np.array([0.99, 0.005, 0.005]), (200, 1))
    y_cal = np.zeros(200, dtype=int)
    pred = ConformalPredictor("split", alpha=0.1).fit(p_cal, y_cal)
    assert pred.qhat == pytest.approx(0.01)
    p_test = np.array([[0.34, 0.33, 0.33]])  # 1 - 0.34 = 0.66 > 0.01
    sets = pred.predict_sets(p_test)
    assert sets.sum() == 0


def test_coverage_holds_on_synthetic_exchangeable_data():
    # With exchangeable calib/test draws, marginal coverage should be
    # at/above target (up to binomial noise: n=2000, sd ~0.007 at 90%).
    p_cal, y_cal = toy_probs(n=3000, sharp=0.85, seed=5)
    p_test, y_test = toy_probs(n=2000, sharp=0.85, seed=6)
    for method in ("split", "aps", "raps"):
        for alpha in (0.1, 0.05):
            pred = ConformalPredictor(method, alpha=alpha, seed=0).fit(p_cal, y_cal)
            ev = evaluate_sets(pred.predict_sets(p_test), y_test)
            assert ev["coverage"] >= 1 - alpha - 0.03, (method, alpha, ev)


def test_top1_baseline_coverage_is_accuracy():
    p, y = toy_probs(n=500, sharp=0.85, seed=7)
    ev = evaluate_sets(top1_sets(p), y)
    assert ev["coverage"] == pytest.approx((p.argmax(axis=1) == y).mean())
    assert ev["mean_size"] == 1.0
    assert ev["singleton_frac"] == 1.0


def test_evaluate_sets_per_class_counts():
    sets = np.zeros((6, 3), dtype=bool)
    sets[:, 0] = True
    y = np.array([0, 0, 1, 1, 2, 2])
    ev = evaluate_sets(sets, y)
    assert ev["coverage"] == pytest.approx(2 / 6)
    assert ev["per_class"][0]["coverage"] == 1.0
    assert ev["per_class"][1]["coverage"] == 0.0
    assert ev["per_class"][0]["n"] == 2


# ---------------------------------------------------------------- V3 rule
def test_v3_categories_replicate_decide_json():
    """The replicated V3 rule must reproduce the #2 val operating point
    exactly (counts + errors per category from decide.json)."""
    sig = np.load(RESULTS / "signals.npz")
    dec = json.loads((RESULTS / "decide.json").read_text())
    d = np.load(RESULTS / "logits.npz")
    signals = {k: sig[f"val_{k}"] for k in
               ("conf", "entropy", "margin", "mi", "knn", "maha", "energy")}
    cats = v3_categories(signals)
    counts = {c: int((cats == c).sum()) for c in
              ("Reliable Prediction", "Uncertain Prediction",
               "OOD Detection", "Human Review Required")}
    assert counts == dec["val"]["category_counts"]
    pred = sig["val_pred"]
    y = d["y_val"]
    errs = {c: int(((pred != y) & (cats == c)).sum()) for c in counts}
    assert errs == dec["val"]["category_errors"]


# ---------------------------------------------------------------- audit
# Regression tests added by the 2026-12-07 audit. The pre-audit
# predict_sets used the smallest prefix whose running score REACHED qhat
# (always keeping the boundary class); the published construction is the
# exact inversion of the score (Romano et al. 2020, Algorithm 1 /
# S-function; Angelopoulos et al. 2021, Eq. (4)). These tests FAIL on
# that version and PASS on the corrected one.
def _inversion_sets(probs, qhat, u, lam=0.0, k_reg=1):
    """Independent exact inversion: include rank r iff its (regularised)
    randomised score <= qhat; empty inversion -> argmax (the guard)."""
    order = np.argsort(-probs, axis=1)
    sp = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sp, axis=1)
    score = cum - u[:, None] * sp
    if lam:
        rank1 = np.arange(probs.shape[1])[None, :] + 1
        score = score + lam * np.maximum(rank1 - k_reg, 0)
    keep = score <= qhat
    empty = ~keep.any(axis=1)
    if empty.any():
        keep[np.arange(len(probs))[empty], 0] = True
    sets = np.zeros(probs.shape, dtype=bool)
    np.put_along_axis(sets, order, keep, axis=1)
    return sets


def test_aps_raps_sets_equal_score_inversion():
    """predict_sets must equal the exact inversion of the score, computed
    independently with the same RNG stream (fit draws first, then predict
    draws). The pre-audit prefix construction differs by the boundary
    class on (nearly) every sample, so this fails on that version."""
    rng = np.random.default_rng(123)
    n_cal, n_test, k = 400, 300, 5
    p_cal = rng.dirichlet(np.ones(k) * 0.7, size=n_cal)
    y_cal = np.array([rng.choice(k, p=p) for p in p_cal])
    p_test = rng.dirichlet(np.ones(k) * 0.7, size=n_test)
    for method, lam in (("aps", 0.0), ("raps", 0.01)):
        for alpha in (0.1, 0.05):
            kw = dict(k_reg=1, lam=lam) if method == "raps" else {}
            pred = ConformalPredictor(method, alpha, seed=0, **kw).fit(p_cal, y_cal)
            got = pred.predict_sets(p_test)
            r = np.random.default_rng(0)
            r.random(n_cal)  # draws consumed by fit
            u_test = r.random(n_test)
            want = _inversion_sets(p_test, pred.qhat, u_test, lam=lam)
            assert np.array_equal(got, want), (method, alpha)


def test_aps_deterministic_toy_pins_boundary():
    """Hand-computed case: calib all [0.99, 0.005, 0.005] (y=0) gives
    qhat=0.99. Test row [0.6, 0.3, 0.1] has running scores [0.6, 0.9,
    1.0]: the inversion includes ranks with score <= 0.99, i.e. {0, 1}.
    The pre-audit prefix rule returned {0, 1, 2} (first score >= 0.99
    is rank 3)."""
    p_cal = np.tile(np.array([0.99, 0.005, 0.005]), (200, 1))
    y_cal = np.zeros(200, dtype=int)
    pred = ConformalPredictor("aps", alpha=0.1, seed=0,
                              randomized=False).fit(p_cal, y_cal)
    assert pred.qhat == pytest.approx(0.99)
    sets = pred.predict_sets(np.array([[0.6, 0.3, 0.1]]))
    assert sets.tolist() == [[True, True, False]]


def test_aps_empty_inversion_guarded_to_argmax():
    """Same calib (qhat=0.99). Test row [0.995, 0.003, 0.002] has running
    scores [0.995, 0.998, 1.0], all > qhat, so the inversion is empty and
    the guard must return the singleton {argmax}."""
    p_cal = np.tile(np.array([0.99, 0.005, 0.005]), (200, 1))
    y_cal = np.zeros(200, dtype=int)
    pred = ConformalPredictor("aps", alpha=0.1, seed=0,
                              randomized=False).fit(p_cal, y_cal)
    sets = pred.predict_sets(np.array([[0.995, 0.003, 0.002]]))
    assert sets.tolist() == [[True, False, False]]


def test_raps_lambda_zero_sets_equal_aps_sets():
    """RAPS with lam=0 must give identical SETS to APS (not just scores),
    with the same seed."""
    rng = np.random.default_rng(99)
    p = rng.dirichlet(np.ones(9) * 0.5, size=400)
    y = rng.integers(0, 9, size=400)
    pa = ConformalPredictor("aps", 0.1, seed=0).fit(p[:200], y[:200])
    pr = ConformalPredictor("raps", 0.1, seed=0, lam=0.0).fit(p[:200], y[:200])
    assert pa.qhat == pr.qhat
    assert np.array_equal(pa.predict_sets(p[200:]), pr.predict_sets(p[200:]))


def test_conditional_coverage_groups():
    sets = np.ones((4, 2), dtype=bool)
    sets[3, 0] = False
    y = np.array([0, 1, 0, 0])
    out = conditional_coverage(sets, y, {"a": np.array([True, True, False, False]),
                                          "b": np.array([False, False, True, True])})
    assert out["a"]["coverage"] == 1.0
    assert out["b"]["coverage"] == 0.5
    assert out["b"]["mean_size"] == 1.5
