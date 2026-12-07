"""Unit tests for Trust Engine V3 (improvement #2).

Synthetic data only -- no real embeddings or manifest rows are needed.
Run:  venv/bin/python -m pytest trust_engine_v3/tests/ -q
"""
import numpy as np
import pytest
from scipy.special import softmax

from trust_engine_v3 import thresholds as T
from trust_engine_v3.signals import ensemble_logits_to_signals


def _fake_signals(n=500, seed=0, err_rate=0.05):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 9, n)
    pred = y.copy()
    n_err = int(n * err_rate)
    pred[:n_err] = (pred[:n_err] + 1) % 9
    correct = pred == y
    # correct samples: high conf, low entropy, wide margin, low MI, low OOD
    conf = np.where(correct, rng.uniform(0.9, 1.0, n), rng.uniform(0.1, 0.6, n))
    entropy = np.where(correct, rng.uniform(0.0, 0.05, n), rng.uniform(0.5, 2.0, n))
    margin = np.where(correct, rng.uniform(0.7, 1.0, n), rng.uniform(0.0, 0.3, n))
    mi = np.where(correct, rng.uniform(0.0, 1e-4, n), rng.uniform(1e-3, 1e-2, n))
    knn = np.where(correct, rng.uniform(0.05, 0.2, n), rng.uniform(0.2, 0.5, n))
    maha = np.where(correct, rng.uniform(100, 800, n), rng.uniform(800, 3000, n))
    energy = np.where(correct, rng.uniform(-12, -8, n), rng.uniform(-6, -1, n))
    return dict(conf=conf, entropy=entropy, margin=margin, mi=mi,
                knn=knn, maha=maha, energy=energy), y, pred


# ---------------------------------------------------------------- signals
def test_ensemble_signals_shapes_and_ranges():
    rng = np.random.default_rng(0)
    L = rng.normal(0, 2, size=(5, 100, 9))
    sig = ensemble_logits_to_signals(L)
    assert sig["conf"].shape == (100,)
    assert ((sig["conf"] > 0) & (sig["conf"] <= 1)).all()
    assert (sig["entropy"] >= 0).all()
    assert (sig["mi"] >= -1e-9).all()  # MI >= 0 up to float noise
    assert ((sig["margin"] >= 0) & (sig["margin"] <= 1)).all()


def test_ensemble_signals_agreeing_members_have_low_mi():
    # All members identical -> MI ~ 0
    rng = np.random.default_rng(1)
    base = rng.normal(0, 3, size=(1, 50, 9))
    L = np.repeat(base, 5, axis=0)
    sig = ensemble_logits_to_signals(L)
    assert np.allclose(sig["mi"], 0, atol=1e-9)


def test_ensemble_signals_disagreeing_members_have_high_mi():
    rng = np.random.default_rng(2)
    L = np.zeros((5, 50, 9))
    for m in range(5):
        L[m, :, m] = 10.0  # each member votes a different class
    sig = ensemble_logits_to_signals(L)
    assert sig["mi"].mean() > 0.5


def test_energy_varies_with_logit_scale():
    # Energy must be informative: confident (large) logits -> very
    # negative energy; flat logits -> energy near -log(K). (Energy on
    # log-probs would be ~0 for both -- that bug is what this guards.)
    rng = np.random.default_rng(4)
    L_conf = np.tile(np.array([10.0] + [0.0] * 8), (50, 1))[None, :, :]
    L_flat = rng.normal(0, 0.01, size=(1, 50, 9))
    e_conf = ensemble_logits_to_signals(L_conf)["energy"]
    e_flat = ensemble_logits_to_signals(L_flat)["energy"]
    assert e_conf.mean() < -5.0
    assert abs(e_flat.mean() - (-np.log(9))) < 0.5
    assert e_conf.mean() < e_flat.mean()


# ---------------------------------------------------------------- engine
class _StubMember:
    def __init__(self, logits):
        self._L = logits
    def logits(self, X):
        return self._L[:len(X)]


class _StubKNN:
    def score(self, X):
        return np.full(len(X), 0.1)


class _StubMaha:
    def score(self, X):
        return np.full(len(X), 200.0)


def test_engine_report_structure_and_categories():
    from trust_engine_v3.engine import TrustEngineV3
    rng = np.random.default_rng(3)
    n = 20
    # 5 members that all agree strongly on class 0 -> Reliable
    L = np.zeros((5, n, 9))
    L[:, :, 0] = 10.0
    members = [_StubMember(L[m]) for m in range(5)]
    det = dict(knn=_StubKNN(), maha=_StubMaha())
    thr = dict(conf=0.5, entropy=0.5, margin=0.1, mi=1e-3,
               knn=0.3, maha=1000.0, energy=-1.0)
    eng = TrustEngineV3(members, None, det, thr)
    rep = eng.report(rng.normal(size=1024).astype(np.float32), image_id="X-1")
    assert rep["predicted_class"] == "ADI"
    assert rep["status"] == "Reliable Prediction"
    assert rep["human_review"] is False
    assert rep["image_id"] == "X-1"
    assert 0.0 < rep["calibrated_confidence"] <= 1.0
    # now make the embedding OOD: huge KNN distance -> OOD Detection
    det2 = dict(knn=_StubKNN(), maha=_StubMaha())
    det2["knn"] = type("K", (), {"score": lambda self, X: np.full(len(X), 0.9)})()
    eng2 = TrustEngineV3(members, None, det2, thr)
    rep2 = eng2.report(rng.normal(size=1024).astype(np.float32))
    assert rep2["status"] == "OOD Detection"
    assert rep2["human_review"] is True
def test_conf_threshold_accepts_only_high_conf():
    sig, y, pred = _fake_signals()
    thr, _ = T.fit_thresholds(sig, y, pred)
    # errors sit at conf 0.1-0.6, correct at 0.9-1.0: the threshold must
    # land in the gap region (it may admit a few of the highest-conf
    # errors while the 1% accepted-error budget allows).
    assert 0.3 < thr["conf"] < 1.0


def test_fit_thresholds_meets_constraint_on_synthetic_calib():
    sig, y, pred = _fake_signals()
    thr, report = T.fit_thresholds(sig, y, pred)
    assert report["constraint_met"] is True
    assert report["calib_reliable_error"] <= T.TARGET_ERROR
    assert report["chosen_q"] in T.Q_GRID


def test_decide_categories_are_exhaustive_and_exclusive():
    sig, y, pred = _fake_signals()
    thr, _ = T.fit_thresholds(sig, y, pred)
    cats, n_unc, n_ood = T.decide(sig, thr)
    assert set(cats) <= set(T.CATEGORIES)
    assert len(cats) == len(y)
    # a sample with >=2 uncertainty signals is Human Review Required
    assert ((cats[n_unc >= 2] == T.REVIEW).all())
    # a sample with no triggered signal is Reliable
    assert ((cats[(n_unc == 0) & (n_ood == 0)] == T.RELIABLE).all())


def test_evaluate_errors_caught_consistent():
    sig, y, pred = _fake_signals()
    thr, _ = T.fit_thresholds(sig, y, pred)
    cats, _, _ = T.decide(sig, thr)
    ev = T.evaluate(cats, y, pred)
    assert ev["errors_caught"] + ev["category_errors"][T.RELIABLE] == ev["errors"]
    assert abs(ev["review_rate"] + ev["reliable_n"] / ev["n"] - 1) < 1e-9
    assert 0.0 <= ev["reliable_error"] <= 1.0


def test_v2_rule_matches_v2_thresholds():
    sig = dict(conf=np.array([0.9, 0.5, 0.9, 0.9]),
               entropy=np.array([1e-5, 1e-5, 1e-3, 1e-5]),
               knn=np.array([0.1, 0.1, 0.1, 0.5]))
    rel = T.v2_rule(sig)
    assert rel.tolist() == [True, False, False, False]
