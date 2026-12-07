"""Tests for Statistical Evaluation (#7).

Unit tests use small synthetic data with known answers; cross-checks
against sklearn (AUROC, isotonic behaviour) guard the hand-rolled
implementations (DeLong, Mann-Whitney AUROC, ECE, AURC). No stored
artifact is needed except in the smoke test, which checks the loader
against the audit's verified headline numbers.
"""
import numpy as np
import pytest
from scipy.special import softmax

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from statistical_evaluation import metrics as M
from statistical_evaluation import calibration as C


def test_reliability_bins_and_ece_known():
    # 4 samples: two in bin [0.5, 0.6) wrong, two in [0.9, 1.0] right.
    # conf = max prob; build probs with those max probs.
    probs = np.array([[0.55, 0.45], [0.55, 0.45], [0.95, 0.05], [0.95, 0.05]])
    y = np.array([1, 1, 0, 0])  # first two wrong, last two right
    pred = np.array([0, 0, 0, 0])
    ece, bins = M.ece(probs, y, pred, n_bins=10)
    # bin 5 (0.5-0.6): n=2, acc=0, conf=0.55 -> contribution 0.5*0.55
    # bin 9 (0.9-1.0): n=2, acc=1, conf=0.95 -> contribution 0.5*0.05
    assert ece == pytest.approx(0.5 * 0.55 + 0.5 * 0.05)
    assert bins[5]["n"] == 2 and bins[5]["accuracy"] == pytest.approx(0.0)
    assert bins[9]["n"] == 2 and bins[9]["accuracy"] == pytest.approx(1.0)
    assert bins[0]["n"] == 0


def test_nll_brier_known():
    probs = np.array([[0.8, 0.2], [0.25, 0.75]])
    y = np.array([0, 1])
    assert M.nll(probs, y) == pytest.approx(-(np.log(0.8) + np.log(0.75)) / 2)
    # Brier: sample0 (0.8-1)^2 + (0.2-0)^2 = 0.08; sample1 0.0625+0.0625=0.125
    assert M.brier_score(probs, y) == pytest.approx((0.08 + 0.125) / 2)


def test_auroc_matches_sklearn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    s_in = rng.normal(0, 1, 500)
    s_out = rng.normal(1, 1, 400)
    assert M.auroc_from_scores(s_in, s_out) == pytest.approx(
        roc_auc_score([0] * 500 + [1] * 400, np.r_[s_in, s_out]))
    # perfect separation -> 1.0; identical scores -> 0.5
    assert M.auroc_from_scores(np.zeros(10), np.ones(10)) == pytest.approx(1.0)
    assert M.auroc_from_scores(np.ones(10), np.ones(10)) == pytest.approx(0.5)


def test_fpr95_known():
    s_in = np.arange(100, dtype=float)
    s_out = np.arange(100, 200, dtype=float)
    # 5th pct of s_out = 105 -> in-dist >= 105: none
    assert M.fpr_at_tpr95(s_in, s_out) == pytest.approx(0.0)
    s_out2 = np.arange(50, 150, dtype=float)
    # 5th pct = 55 -> in-dist >= 55: 45/100
    assert M.fpr_at_tpr95(s_in, s_out2) == pytest.approx(0.45)


def test_delong_matches_sklearn_auroc_and_sane_p():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    # Detector A separates well, B is noise on the same samples.
    s_in_a = rng.normal(0, 1, 800)
    s_out_a = rng.normal(1.5, 1, 600)
    s_in_b = rng.normal(0, 1, 800)
    s_out_b = rng.normal(0, 1, 600)
    r = M.delong_paired_auroc(s_in_a, s_out_a, s_in_b, s_out_b)
    assert r["auroc_a"] == pytest.approx(
        roc_auc_score([0] * 800 + [1] * 600, np.r_[s_in_a, s_out_a]), abs=1e-9)
    assert r["auroc_b"] == pytest.approx(
        roc_auc_score([0] * 800 + [1] * 600, np.r_[s_in_b, s_out_b]), abs=1e-9)
    assert r["diff"] > 0.3 and r["p_two_sided"] < 1e-6
    # Identical detectors -> diff 0, se 0, p 1.
    r0 = M.delong_paired_auroc(s_in_a, s_out_a, s_in_a, s_out_a)
    assert r0["diff"] == pytest.approx(0.0)
    assert r0["p_two_sided"] == pytest.approx(1.0)
    # Two independent noise detectors -> large p.
    r1 = M.delong_paired_auroc(s_in_b, s_out_b,
                               rng.normal(0, 1, 800), rng.normal(0, 1, 600))
    assert r1["p_two_sided"] > 0.05


def test_delong_se_agrees_with_bootstrap_ballpark():
    rng = np.random.default_rng(2)
    s_in_a = rng.normal(0, 1, 1500)
    s_out_a = rng.normal(0.8, 1, 1200)
    s_in_b = rng.normal(0, 1, 1500)
    s_out_b = rng.normal(0.5, 1, 1200)
    r = M.delong_paired_auroc(s_in_a, s_out_a, s_in_b, s_out_b)
    diffs = []
    for _ in range(200):
        ii = rng.integers(0, 1500, 1500)
        oo = rng.integers(0, 1200, 1200)
        diffs.append(M.auroc_from_scores(s_in_a[ii], s_out_a[oo])
                     - M.auroc_from_scores(s_in_b[ii], s_out_b[oo]))
    boot_se = float(np.std(diffs, ddof=1))
    # DeLong SE and bootstrap SE should be within a factor of 2.
    assert 0.5 * boot_se < r["se"] < 2.0 * boot_se


def test_aurc_known():
    # 5 samples, 1 error ranked safest (position 1): e_k/k = 1/k each k.
    safety = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    correct = np.array([False, True, True, True, True])
    assert M.aurc(safety, correct) == pytest.approx(np.mean(1 / np.arange(1, 6)))
    # error ranked last: e_k = 0 until k=5 -> AURC = (1/5)/5 = 0.04
    correct2 = np.array([True, True, True, True, False])
    assert M.aurc(safety, correct2) == pytest.approx(0.04)
    assert M.oracle_aurc(1, 5) == pytest.approx(0.04)


def test_isotonic_preserves_argmax_and_is_monotone():
    rng = np.random.default_rng(3)
    # calib: confident probs, mostly correct
    Pc = softmax(rng.normal(0, 1, (2000, 3)), axis=1)
    yc = Pc.argmax(axis=1)
    flip = rng.random(2000) < 0.05
    yc[flip] = (yc[flip] + 1) % 3
    iso = C.fit_isotonic(Pc, Pc.argmax(axis=1) == yc)
    Pnew = C.apply_isotonic(Pc, iso)
    assert (Pnew.argmax(axis=1) == Pc.argmax(axis=1)).all()
    assert np.allclose(Pnew.sum(axis=1), 1.0)
    assert (Pnew >= 0).all()
    # fitted map is non-decreasing in confidence
    grid = np.linspace(0, 1, 50)
    assert np.all(np.diff(iso.predict(grid)) >= -1e-12)


def test_isotonic_improves_ece_on_miscalibrated_synthetic():
    # Overconfident synthetic model: conf 0.9 but right only 60%.
    rng = np.random.default_rng(4)
    n = 4000
    conf = np.full(n, 0.9)
    correct = rng.random(n) < 0.6
    P = np.column_stack([conf, 1 - conf])
    y = np.where(correct, 0, 1)
    pred = np.zeros(n, dtype=int)
    ece_before, _ = M.ece(P, y, pred, n_bins=10)
    iso = C.fit_isotonic(P, correct)
    Pnew = C.apply_isotonic(P, iso)
    ece_after, _ = M.ece(Pnew, y, pred, n_bins=10)
    assert ece_before > 0.25  # badly miscalibrated
    assert ece_after < ece_before


def test_percentile_ci_and_clopper_pearson():
    rng = np.random.default_rng(5)
    vals = rng.normal(10, 1, 2000)
    ci = M.percentile_ci(vals)
    assert ci["lo"] < 10 < ci["hi"] and abs(ci["mean"] - 10) < 0.1
    cp = M.clopper_pearson(0, 9667)
    assert cp["lo"] == 0.0 and 0.0 < cp["hi"] < 0.001
    cp2 = M.clopper_pearson(380, 7180)
    assert cp2["lo"] < 380 / 7180 < cp2["hi"]


def test_per_class_prf_known():
    y = np.array([0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 2])
    prf = M.per_class_prf(y, p, n_classes=3)
    assert prf[0]["recall"] == pytest.approx(0.5)
    assert prf[0]["precision"] == pytest.approx(1.0)
    assert prf[1]["precision"] == pytest.approx(2 / 3)
    assert prf[2]["f1"] == pytest.approx(1.0)


def test_loader_matches_audit_headlines():
    from statistical_evaluation import load as LD
    logits = LD.load_logits()
    signals = LD.load_signals()
    assert abs(signals["T_ens"] - 1.3097799735649787) < 1e-9
    audit = LD.load_audit("verification_metrics.json")
    for s in ("val", "crcval"):
        pred = signals[s]["pred"]
        y = logits[s]["y"]
        assert M.accuracy(y, pred) == pytest.approx(
            audit[s]["accuracy"], abs=1e-12)
        assert M.macro_f1(y, pred) == pytest.approx(
            audit[s]["macro_f1"], abs=1e-12)
        # logit-averaging NLL/Brier/ECE reproduce the audit exactly
        P = LD.ensemble_probs(logits[s]["L"], temperature=signals["T_ens"])
        pred_logit = P.argmax(axis=1)
        assert M.nll(P, y) == pytest.approx(audit[s]["nll_calibrated"], rel=1e-9)
        assert M.brier_score(P, y) == pytest.approx(
            audit[s]["brier_calibrated"], rel=1e-9)
        ece, _ = M.ece(P, y, pred_logit, n_bins=15)
        assert ece == pytest.approx(audit[s]["ece_calibrated_15bin"], rel=1e-9)


def test_isotonic_degenerate_map_flips_low_conf_predictions():
    """Documents the #7 finding: a map fitted on a near-perfect calib
    set returns 0.0 below ~0.54, zeroing the predicted class and flipping
    the argmax (with p_true = 0 for the flipped samples)."""
    rng = np.random.default_rng(6)
    # calib: 2000 samples, all conf ~0.999 and correct except 5 errors.
    Pc = np.full((2000, 3), 0.001)
    Pc[:, 0] = 0.998
    Pc = Pc / Pc.sum(axis=1, keepdims=True)
    correct = np.ones(2000, dtype=bool)
    correct[:5] = False  # 5 errors, all at low conf
    Pc[:5] = np.array([[0.52, 0.47, 0.01]] * 5)
    iso = C.fit_isotonic(Pc, correct)
    # the fitted map sends conf ~0.52 to ~0
    assert iso.predict(np.array([0.52]))[0] < 0.1
    P = np.array([[0.52, 0.47, 0.01]])
    Pnew = C.apply_isotonic(P, iso)
    # argmax flipped: the 0.47 class now dominates, true class prob is 0
    assert Pnew.argmax(axis=1)[0] != 0
    assert Pnew[0, 0] == pytest.approx(0.0)


def test_isotonic_preserves_argmax_when_map_is_sane():
    # A map that never returns ~0 keeps the argmax (the normal case).
    rng = np.random.default_rng(7)
    Pc = softmax(rng.normal(0, 1, (2000, 3)), axis=1)
    yc = Pc.argmax(axis=1)
    iso = C.fit_isotonic(Pc, Pc.argmax(axis=1) == yc)
    P = softmax(rng.normal(0, 1, (500, 3)), axis=1)
    Pnew = C.apply_isotonic(P, iso)
    # flips can only occur where the map returns ~0; count them and
    # require the sane-map case to flip none.
    assert (Pnew.argmax(axis=1) == P.argmax(axis=1)).all()
