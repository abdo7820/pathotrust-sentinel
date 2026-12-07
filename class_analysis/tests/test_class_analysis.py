"""Tests for class_analysis (#8). Synthetic data only -- no stored
artifacts, no embeddings, no model files.
"""
import numpy as np
import pytest

from class_analysis import confusion as cf
from class_analysis import embeddings as emb
from class_analysis import hard_examples as he
from class_analysis import uncertainty as unc
from class_analysis.load import CLASSES, SIGNALS

RNG = np.random.default_rng(0)


def _toy(n=200, n_classes=9):
    y = RNG.integers(0, n_classes, size=n)
    pred = y.copy()
    # inject 20 errors: class 7 (STR) -> 8 (TUM) x8, 7 -> 5 (MUS) x4,
    # 5 -> 7 x8
    err_idx = RNG.choice(n, size=20, replace=False)
    for i, e in enumerate(err_idx):
        if i < 8:
            y[e], pred[e] = 7, 8
        elif i < 12:
            y[e], pred[e] = 7, 5
        else:
            y[e], pred[e] = 5, 7
    sig = {}
    for s in SIGNALS:
        sig[s] = RNG.random(n)
    sig["conf"] = np.where(y == pred, 0.9 + 0.1 * RNG.random(n),
                           0.3 + 0.4 * RNG.random(n))
    sig["margin"] = np.where(y == pred, 0.8 + 0.2 * RNG.random(n),
                             0.1 + 0.3 * RNG.random(n))
    sig["entropy"] = np.where(y == pred, 0.01 * RNG.random(n),
                              0.5 + RNG.random(n))
    thr = {s: 0.5 for s in SIGNALS}
    thr["conf"] = 0.5
    thr["margin"] = 0.5
    ids = np.array([f"ID-{i:04d}" for i in range(n)])
    return y, pred, sig, thr, ids


def test_confusion_matrix_counts():
    y, pred, *_ = _toy()
    cm = cf.confusion_matrix(y, pred)
    assert cm.shape == (9, 9)
    assert cm.sum() == len(y)
    assert int(np.trace(cm)) == int((y == pred).sum())
    assert cm[7, 8] == 8 and cm[7, 5] == 4 and cm[5, 7] == 8


def test_ranked_pairs_sorted_and_excludes_diagonal():
    y, pred, *_ = _toy()
    pairs = cf.ranked_pairs(cf.confusion_matrix(y, pred))
    # two pairs tie at count 8 (MUS->STR, STR->TUM); both must top the list
    assert pairs[0]["count"] == 8 and pairs[1]["count"] == 8
    top = {(p["true"], p["pred"]) for p in pairs[:2]}
    assert top == {("MUS", "STR"), ("STR", "TUM")}
    assert all(p["true"] != p["pred"] for p in pairs)
    counts = [p["count"] for p in pairs]
    assert counts == sorted(counts, reverse=True)
    assert abs(sum(p["frac_of_all_errors"] for p in pairs) - 1.0) < 1e-9


def test_per_class_stats():
    y, pred, *_ = _toy()
    st = cf.per_class_stats(cf.confusion_matrix(y, pred))
    assert st["STR"]["n"] == int((y == 7).sum())
    assert st["STR"]["errors"] == 12
    assert 0.0 <= st["STR"]["f1"] <= 1.0


def test_pair_signal_profile():
    y, pred, sig, *_ = _toy()
    prof = cf.pair_signal_profile(y, pred, sig, 7, 8)
    assert prof["n_confused"] == 8
    assert prof["n_correct"] == int(((y == 7) & (pred == 7)).sum())
    # errors have higher entropy than correct in the toy
    assert (prof["signals"]["entropy"]["confused"]["median"]
            > prof["signals"]["entropy"]["correct"]["median"])


def test_error_flag_fractions_v3_rule():
    y, pred, sig, thr, _ = _toy()
    out = cf.error_flag_fractions(y, pred, sig, thr)
    assert out["n_errors"] == 20
    assert 0.0 <= out["flag_any_v3"] <= 1.0
    assert abs(out["flag_any_v3"] + out["flag_none_v3"] - 1.0) < 1e-9
    # conf < 0.5 flags every toy error (conf in [0.3,0.7) -- check only
    # the fraction is consistent with the raw signal)
    expect = float((sig["conf"][y != pred] < 0.5).mean())
    assert abs(out["flag_conf"] - expect) < 1e-12


def test_v3_flags_categories_cover_all():
    y, pred, sig, thr, _ = _toy()
    cats, n_unc, n_ood = he.v3_flags(sig, thr)
    assert len(cats) == len(y)
    assert set(cats) <= {"Reliable Prediction", "Uncertain Prediction",
                         "OOD Detection", "Human Review Required"}
    # a sample with no triggers at all must be Reliable
    none = (n_unc == 0) & (n_ood == 0)
    assert all(c == "Reliable Prediction" for c in cats[none])
    # n_unc >= 2 must be Human Review Required
    assert all(c == "Human Review Required" for c in cats[n_unc >= 2])


def test_hardest_examples_structure_and_catch():
    y, pred, sig, thr, ids = _toy()
    out = he.hardest_examples(y, pred, ids, sig, thr, top_k=5)
    assert out["n_errors"] == 20
    for key, rows in out["lists"].items():
        assert len(rows) == 5
        for r in rows:
            assert r["true"] != r["pred"]
            assert set(SIGNALS) <= set(r)
            assert "image_id" in r and "v3_category" in r
    # lowest margin list is sorted by ascending margin
    ms = [r["margin"] for r in out["lists"]["lowest_margin"]]
    assert ms == sorted(ms)
    # highest conf error list sorted by descending conf
    cs = [r["conf"] for r in out["lists"]["highest_conf_error"]]
    assert cs == sorted(cs, reverse=True)


def test_per_class_signal_stats_auroc_direction():
    y, pred, sig, *_ = _toy()
    st = unc.per_class_signal_stats(y, pred, sig)
    # toy errors have much higher entropy: AUROC should be >> 0.5 where
    # enough errors exist
    assert st["STR"]["auroc"]["entropy"] > 0.7
    assert st["STR"]["signals"]["entropy"]["error"]["median"] > \
        st["STR"]["signals"]["entropy"]["correct"]["median"]


def test_ece_perfect_and_worst():
    # perfect: conf 1.0, all correct -> ECE 0
    probs = np.zeros((10, 9))
    probs[:, 0] = 1.0
    y = np.zeros(10, dtype=int)
    pred = np.zeros(10, dtype=int)
    assert unc.ece(probs, y, pred) == pytest.approx(0.0)
    # worst: conf 1.0, all wrong -> ECE 1
    y2 = np.ones(10, dtype=int)
    assert unc.ece(probs, y2, pred) == pytest.approx(1.0)


def test_per_class_calibration_signed_gap():
    y, pred, sig, *_ = _toy()
    n = len(y)
    probs = np.full((n, 9), 0.01)
    probs[np.arange(n), pred] = sig["conf"]
    probs = probs / probs.sum(axis=1, keepdims=True)
    cal = unc.per_class_calibration(probs, y, pred)
    for c in CLASSES:
        assert "signed_gap" in cal["by_predicted"][c]
        assert "mean_p_true" in cal["by_true"][c]
    # reliability bins cover all samples
    rows = unc.reliability_bins(probs, y, pred)
    assert sum(r["n"] for r in rows) == n


def test_centroid_distances():
    X = RNG.normal(size=(90, 16)).astype(np.float32)
    y = np.repeat(np.arange(9), 10)
    cents = emb.class_centroids(X, y)
    assert cents.shape == (9, 16)
    d = emb.centroid_distance_matrix(cents)
    assert d.shape == (9, 9)
    assert np.allclose(np.diag(d), 0.0)
    assert np.allclose(d, d.T)
    assert (d >= 0).all() and (d <= 2.0 + 1e-9).all()
    nn = emb.nearest_centroid_classes(d)
    assert len(nn["STR"]) == 8
    assert nn["STR"][0]["dist"] <= nn["STR"][-1]["dist"]


def test_pca_and_subsample():
    X = RNG.normal(size=(300, 32)).astype(np.float32)
    y = RNG.integers(0, 9, size=300)
    coords, evr = emb.pca_project(X[:200], X[200:])
    assert coords.shape == (100, 2)
    assert len(evr) == 2 and 0 < sum(evr) <= 1.0
    pred = y.copy()
    pred[:5] = (pred[:5] + 1) % 9
    idx = emb.stratified_subsample_idx(y, pred, 100, np.random.default_rng(1),
                                       include_classes=(7, 5))
    assert len(idx) <= 100 + 5  # errors + all STR/MUS may exceed target
    assert set(np.where(y == 7)[0]).issubset(set(idx.tolist()))
    assert set(np.where(y != pred)[0]).issubset(set(idx.tolist()))


def test_tsne_small():
    X = RNG.normal(size=(60, 16)).astype(np.float32)
    coords = emb.tsne_project(X, perplexity=10, n_iter=250)
    assert coords.shape == (60, 2)
    assert np.isfinite(coords).all()
