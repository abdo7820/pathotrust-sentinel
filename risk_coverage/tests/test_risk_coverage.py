"""Unit tests for risk-coverage (improvement #4).

Synthetic data only, with hand-computed expectations.
Run:  venv/bin/python -m pytest risk_coverage/tests/ -q
"""
import numpy as np
import pytest

from risk_coverage.risk_coverage import (
    aurc,
    coverage_at_risk,
    excess_aurc,
    oracle_aurc,
    percentile_ranks,
    risk_at_coverage,
    risk_coverage_curve,
    score_safety,
    threshold_transfer,
    v3_trust_score,
)


# Hand example A: N=4, errors are the 2 least-safe samples.
# safety desc order -> correct [T, T, F, F]; e=[0,0,1,2]; risk=[0,0,1/3,1/2].
SAFETY_A = np.array([0.9, 0.8, 0.7, 0.6])
CORRECT_A = np.array([True, True, False, False])
AURC_A = (0.0 + 0.0 + 1 / 3 + 0.5) / 4  # 5/24

# Hand example B: N=4, errors interleaved: correct [F, T, F, T] in
# safety-desc order; e=[1,1,2,2]; risk=[1, 1/2, 2/3, 1/2].
SAFETY_B = np.array([0.9, 0.8, 0.7, 0.6])
CORRECT_B = np.array([False, True, False, True])
AURC_B = (1.0 + 0.5 + 2 / 3 + 0.5) / 4  # 2/3


def test_curve_hand_example_a():
    c = risk_coverage_curve(SAFETY_A, CORRECT_A)
    np.testing.assert_allclose(c["coverage"], [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(c["risk"], [0.0, 0.0, 1 / 3, 0.5])
    np.testing.assert_array_equal(c["errors"], [0, 0, 1, 2])
    np.testing.assert_array_equal(c["accepted"], [1, 2, 3, 4])


def test_aurc_hand_examples():
    assert aurc(SAFETY_A, CORRECT_A) == pytest.approx(AURC_A)
    assert aurc(SAFETY_B, CORRECT_B) == pytest.approx(AURC_B)


def test_oracle_aurc():
    # N=4, E=2: oracle e=[0,0,1,2] -> same as example A.
    assert oracle_aurc(2, 4) == pytest.approx(AURC_A)
    assert oracle_aurc(0, 10) == 0.0
    assert oracle_aurc(10, 10) == 1.0
    # N=100, E=1: oracle risk is 0 until k=100, then 1/100 at k=100.
    assert oracle_aurc(1, 100) == pytest.approx(0.01 / 100)


def test_excess_aurc_zero_for_perfect_ranking():
    assert excess_aurc(SAFETY_A, CORRECT_A) == pytest.approx(0.0)
    assert excess_aurc(SAFETY_B, CORRECT_B) == pytest.approx(AURC_B - AURC_A)


def test_aurc_worst_ranking_is_highest():
    # Errors safest-first is the worst possible ranking.
    safety_worst = np.array([0.9, 0.8, 0.7, 0.6])
    correct_worst = np.array([False, False, True, True])
    # e=[1,2,2,2]; risk=[1,1,2/3,1/2]; AURC=(1+1+2/3+1/2)/4=19/24.
    assert aurc(safety_worst, correct_worst) == pytest.approx(19 / 24)
    assert aurc(safety_worst, correct_worst) > aurc(SAFETY_B, CORRECT_B)


def test_coverage_at_risk():
    # Example B, target 0.5: risk<=0.5 at k=2 (0.5) and k=4 (0.5) -> max k=4.
    out = coverage_at_risk(SAFETY_B, CORRECT_B, 0.5)
    assert out["coverage"] == pytest.approx(1.0)
    assert out["accepted"] == 4 and out["errors"] == 2
    # Target 0.0: only k=1 has risk 1.0... no k has risk 0 -> coverage 0.
    out0 = coverage_at_risk(SAFETY_B, CORRECT_B, 0.0)
    assert out0["coverage"] == 0.0 and out0["accepted"] == 0
    # Example A, target 0.0: k=1,2 have risk 0 -> coverage 0.5.
    outa = coverage_at_risk(SAFETY_A, CORRECT_A, 0.0)
    assert outa["coverage"] == pytest.approx(0.5)
    assert outa["accepted"] == 2 and outa["errors"] == 0


def test_risk_at_coverage():
    out = risk_at_coverage(SAFETY_B, CORRECT_B, 0.5)
    assert out["accepted"] == 2 and out["errors"] == 1
    assert out["risk"] == pytest.approx(0.5)
    assert out["selective_accuracy"] == pytest.approx(0.5)
    out = risk_at_coverage(SAFETY_A, CORRECT_A, 0.75)
    assert out["risk"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        risk_at_coverage(SAFETY_A, CORRECT_A, 0.0)
    with pytest.raises(ValueError):
        risk_at_coverage(SAFETY_A, CORRECT_A, 1.5)


def test_percentile_ranks():
    ref = np.array([1.0, 2.0, 3.0])
    r = percentile_ranks(np.array([0.5, 2.0, 5.0]), ref)
    np.testing.assert_allclose(r, [0.0, 0.5, 1.0])
    # Monotone, bounded, ties average.
    r2 = percentile_ranks(np.array([2.0, 2.0]), np.array([2.0, 2.0, 2.0]))
    np.testing.assert_allclose(r2, [0.5, 0.5])


def test_v3_trust_score_monotone_and_bounded():
    rng = np.random.default_rng(0)
    ref = {s: rng.normal(0, 1, 500) for s in
           ("conf", "entropy", "margin", "mi", "knn", "maha", "energy")}
    # Sample X is safer than Y on EVERY signal.
    sig_x = {s: np.array([0.99 if s in ("conf", "margin") else -2.0])
             for s in ref}
    sig_y = {s: np.array([0.01 if s in ("conf", "margin") else 2.0])
             for s in ref}
    tx, inc = v3_trust_score(sig_x, ref)
    ty, _ = v3_trust_score(sig_y, ref)
    assert len(inc) == 7
    assert tx[0] < ty[0]
    assert 0.0 <= tx[0] <= 1.0 and 0.0 <= ty[0] <= 1.0
    # Excluding MI drops it from the average.
    _, inc6 = v3_trust_score(sig_x, ref, exclude=("mi",))
    assert inc6 == ["conf", "entropy", "margin", "knn", "maha", "energy"]


def test_score_safety_orientations():
    sig = dict(conf=np.array([0.9, 0.1]), entropy=np.array([0.01, 2.0]),
               mi=np.array([0.0, 0.5]), knn=np.array([0.05, 0.5]),
               margin=np.array([0.9, 0.1]), maha=np.array([100.0, 3000.0]),
               energy=np.array([-1.0, 1.0]))
    ref = {s: np.array([0.5, 0.5, 0.5]) for s in sig}
    # Sample 0 is safer on every signal -> higher safety for every score.
    for name in ("conf", "entropy", "mi", "knn", "v3_trust"):
        s = score_safety(sig, ref, name)
        assert s[0] > s[1], name
    with pytest.raises(ValueError):
        score_safety(sig, ref, "bogus")


def test_threshold_transfer():
    # Val: 10 samples, 1 error ranked 3rd-safest. Risk<=0.1 at k=2 (0/2)
    # and k=... risk at k=3 is 1/3 > 0.1; k=10 is 1/10 = 0.1 -> max k=10.
    # Use target 0.05 instead: max k with risk<=0.05 is k=2.
    safety_val = np.array([0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5])
    correct_val = np.array([True, True, False, True, True, True, True, True, True, True])
    safety_test = np.array([0.93, 0.88, 0.4])
    correct_test = np.array([True, False, True])
    out = threshold_transfer(safety_val, correct_val, safety_test,
                             correct_test, target_risk=0.05)
    assert out["val_coverage"] == pytest.approx(0.2)
    assert out["val_threshold"] == pytest.approx(0.9)
    # Test: accept safety>=0.9 -> sample 0 only (correct) -> risk 0.
    assert out["test_accepted"] == 1 and out["test_errors"] == 0
    assert out["test_risk"] == pytest.approx(0.0)


def test_input_validation():
    with pytest.raises(ValueError):
        risk_coverage_curve(np.array([1.0, 2.0]), np.array([True]))
    with pytest.raises(ValueError):
        risk_coverage_curve(np.array([]), np.array([], dtype=bool))
