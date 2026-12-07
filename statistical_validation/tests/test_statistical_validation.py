"""Tests for the Statistical Validation & Robustness Audit.

Hand-computed toy values pin the metric/conformal definitions; the
alignment test runs against the real stored artifacts.
"""
import numpy as np
import pytest

from statistical_validation import bootstrap as B
from statistical_validation import conformal_recheck as CR
from statistical_validation import metrics as M

# ---------------------------------------------------------------- metrics
def test_accuracy_macro_f1_toy():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    assert M.accuracy(y, p) == pytest.approx(0.75)
    # class0 F1 = 2/3, class1 F1 = 0.8 -> macro over the 2 present classes
    assert M.macro_f1(y, p, n_classes=2) == pytest.approx((2 / 3 + 0.8) / 2, abs=1e-9)
    # macro over all 9 classes counts the 7 absent classes as F1=0
    assert M.macro_f1(y, p) == pytest.approx((2 / 3 + 0.8) / 9, abs=1e-9)
    prf = M.per_class_prf(y, p)
    assert prf[0]["recall"] == pytest.approx(0.5)
    assert prf[1]["precision"] == pytest.approx(2 / 3)


def test_nll_brier_toy():
    probs = np.array([[0.5, 0.5]])
    assert M.nll(probs, np.array([0])) == pytest.approx(0.693147, abs=1e-6)
    assert M.brier_score(probs, np.array([0])) == pytest.approx(0.5)


def test_ece_zero_and_simple():
    probs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert M.ece(probs, np.array([0, 1]))["ece"] == pytest.approx(0.0)
    probs = np.array([[0.8, 0.2]])
    assert M.ece(probs, np.array([1]))["ece"] == pytest.approx(0.8)


def test_aurc_hand_computed():
    # safest-first already: correct, correct, error, correct
    safety = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([True, True, False, True])
    # risks: 0, 0, 1/3, 1/4 -> mean = 0.145833
    assert M.aurc(safety, correct) == pytest.approx((1 / 3 + 1 / 4) / 4)
    # oracle: 1 error last -> only k=4 has risk 1/4 -> 0.25/4 = 0.0625
    assert M.oracle_aurc(1, 4) == pytest.approx(0.0625)
    assert M.excess_aurc(safety, correct) == pytest.approx((1 / 3 + 1 / 4) / 4 - 0.0625)
    assert M.risk_at_coverage(safety, correct, 0.5)["risk"] == pytest.approx(0.0)
    assert M.coverage_at_risk(safety, correct, 0.0)["coverage"] == pytest.approx(0.5)


def test_evaluate_sets_toy():
    sets = np.array([[True, False, False], [True, True, False]])
    out = M.evaluate_sets(sets, np.array([0, 1]))
    assert out["coverage"] == pytest.approx(1.0)
    assert out["mean_size"] == pytest.approx(1.5)
    assert out["empty_frac"] == pytest.approx(0.0)

# ------------------------------------------------------------- conformal
def test_finite_sample_quantile():
    s = [0.1, 0.2, 0.3, 0.4]
    assert CR.finite_sample_quantile(s, 0.25) == pytest.approx(0.4)  # ceil(5*.75)=4
    assert CR.finite_sample_quantile(s, 0.5) == pytest.approx(0.3)   # ceil(5*.5)=3


def test_aps_scores_deterministic_toy():
    probs = np.array([[0.7, 0.2, 0.1]])
    # true class 1 (rank 1, 0-based): cum through rank = 0.9
    assert CR.aps_scores(probs, np.array([1]), randomized=False)[0] == pytest.approx(0.9)
    assert CR.split_scores(probs, np.array([1]))[0] == pytest.approx(0.8)
    # RAPS with lam=0 is exactly APS
    assert CR.raps_scores(probs, np.array([1]), lam=0.0, randomized=False)[0] == pytest.approx(0.9)
    # RAPS penalty: rank 1 (0-based) -> 1-based 2 -> lam*max(2-1,0)=lam
    assert CR.raps_scores(probs, np.array([1]), k_reg=1, lam=0.01, randomized=False)[0] == pytest.approx(0.91)


def test_predict_sets_exact_inversion_toy():
    probs = np.array([[0.7, 0.2, 0.1], [0.7, 0.2, 0.1], [0.7, 0.2, 0.1]])
    pred = CR.IndependentConformal("aps", 0.1, seed=0, randomized=False)
    pred.qhat = 0.85
    sets = pred.predict_sets(probs)
    # scores per rank: 0.7, 0.9, 1.0 -> only rank 0 <= 0.85
    assert sets[0].tolist() == [True, False, False]
    pred.qhat = 0.95
    sets = pred.predict_sets(probs)
    assert sets[0].tolist() == [True, True, False]
    pred.qhat = 0.5
    sets = pred.predict_sets(probs)
    # exact inversion is empty -> argmax guard keeps rank 0
    assert sets[0].tolist() == [True, False, False]


def test_randomized_reproducible():
    probs = np.random.default_rng(1).random((50, 9))
    probs = probs / probs.sum(axis=1, keepdims=True)
    y = np.random.default_rng(2).integers(0, 9, size=50)
    a = CR.IndependentConformal("aps", 0.1, seed=0)
    a.fit(probs[:25], y[:25])
    s1 = a.predict_sets(probs[25:])
    b = CR.IndependentConformal("aps", 0.1, seed=0)
    b.fit(probs[:25], y[:25])
    s2 = b.predict_sets(probs[25:])
    assert np.array_equal(s1, s2)
    assert a.qhat == b.qhat


def test_top1_sets_are_accuracy():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    sets = CR.top1_sets(probs)
    assert M.evaluate_sets(sets, np.array([0, 2]))["coverage"] == pytest.approx(0.5)

# ------------------------------------------------------------- bootstrap
def test_percentile_ci():
    v = np.arange(1, 101, dtype=float)
    ci = B.percentile_ci(v, level=0.95)
    assert ci["mean"] == pytest.approx(50.5)
    assert ci["lo"] == pytest.approx(np.quantile(v, 0.025))
    assert ci["hi"] == pytest.approx(np.quantile(v, 0.975))


def test_clopper_pearson_zero_events():
    cp = B.clopper_pearson(0, 10, level=0.95)
    assert cp["lo"] == 0.0
    assert cp["hi"] == pytest.approx(1 - 0.025 ** (1 / 10), abs=1e-9)
    cp2 = B.clopper_pearson(10, 10, level=0.95)
    assert cp2["hi"] == 1.0


def test_paired_difference_ci():
    d = B.paired_difference_ci(np.array([0.0, 2.0, 4.0]),
                               np.array([1.0, 1.0, 1.0]))
    assert d["mean_diff"] == pytest.approx(1.0)
    assert d["includes_zero"] is True
    d2 = B.paired_difference_ci(np.array([2.0, 3.0, 4.0]),
                                np.array([0.0, 0.0, 0.0]))
    assert d2["includes_zero"] is False


def test_bootstrap_indices_reproducible():
    a = B.bootstrap_indices(10, 5, seed=0)
    b = B.bootstrap_indices(10, 5, seed=0)
    assert np.array_equal(a, b)
    assert a.shape == (5, 10)

# ------------------------------------------------------------- alignment
def test_alignment_real_artifacts():
    from statistical_validation import load as L
    logits = L.load_logits()
    signals = L.load_signals()
    manifest = L.load_manifest()
    checks = L.verify_alignment(logits, signals, manifest)
    # stored exact fitted temperature (run_conformal.py hardcoded 1.3098)
    assert checks["T_ens"] == pytest.approx(1.30978, abs=1e-4)
    assert abs(checks["T_ens"] - 1.3098) < 3e-5
    for s in ("calib", "val", "crcval"):
        assert checks[s]["logits_shape_ok"]
        assert checks[s]["ids_unique"]
        assert checks[s]["ids_match_manifest"]
    maxdiff = max(checks["signal_recompute_max_abs_diff"].values())
    assert maxdiff < 1e-5, f"signal recompute diff too large: {maxdiff}"
    # `pred` follows a different ensemble rule (mean of member probs);
    # it disagrees with argmax-of-mean-logits on 0/1/19 samples.
    pr = checks["pred_rule"]
    assert pr["calib"]["n_diff_vs_argmax_mean_logits"] == 0
    assert pr["val"]["n_diff_vs_argmax_mean_logits"] == 1
    assert pr["crcval"]["n_diff_vs_argmax_mean_logits"] == 19
    assert all(v["n_diff_vs_argmax_mean_probs"] == 0 for v in pr.values())
