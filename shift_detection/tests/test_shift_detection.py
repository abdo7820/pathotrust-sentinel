"""Unit tests for shift detection (improvement #5).

Synthetic data only, with hand-computed expectations where possible.
Run:  venv/bin/python -m pytest shift_detection/tests/ -q
"""
import numpy as np
import pytest

from shift_detection.detection import combined_rank_score, detection_metrics
from shift_detection.drift import (frechet_distance, frechet_distance_diag,
                                   knn_density, median_bandwidth, mmd_rbf,
                                   per_class_drift, per_dim_shift,
                                   score_distribution_shift)
from shift_detection.image_corruption import (CORRUPTIONS,
                                              apply_corruption,
                                              run_image_corruption_experiment)
from shift_detection.loco import loco_scores
from shift_detection.monitoring import DriftMonitor, partition_batches
from shift_detection.synthetic_corruption import corrupt_embeddings

RNG = np.random.default_rng(0)


# ---------------------------------------------------------------------------
# drift.py
# ---------------------------------------------------------------------------

def test_per_dim_shift_identical_is_zero():
    X = RNG.normal(size=(500, 8))
    r = per_dim_shift(X, X.copy())
    assert r["mean_abs_shift"] == pytest.approx(0.0, abs=1e-12)
    assert r["max_abs_shift"] == pytest.approx(0.0, abs=1e-12)
    assert r["frac_gt_0p5"] == 0.0


def test_per_dim_shift_known_shift():
    # Shift dim 0 by exactly +1 reference std.
    X = RNG.normal(size=(2000, 4))
    Y = X.copy()
    Y[:, 0] += X[:, 0].std()
    r = per_dim_shift(X, Y)
    assert r["shift"][0] == pytest.approx(1.0, abs=0.05)
    assert abs(r["shift"][1]) < 0.1
    assert r["mean_abs_shift"] == pytest.approx(0.25, abs=0.05)


def test_frechet_identical_is_zero_and_shifted_positive():
    X = RNG.normal(size=(500, 6))
    assert frechet_distance(X, X.copy()) == pytest.approx(0.0, abs=1e-6)
    Y = RNG.normal(loc=2.0, size=(500, 6))
    # Mean shift 2 per dim, 6 dims, unit variances: F >= ||diff||^2 = 24.
    assert frechet_distance(X, Y) > 20.0


def test_frechet_diag_matches_full_for_diagonal_data():
    X = RNG.normal(size=(800, 4)) * np.array([1.0, 2.0, 0.5, 3.0])
    Y = RNG.normal(loc=0.5, size=(800, 4)) * np.array([1.0, 2.0, 0.5, 3.0])
    assert frechet_distance_diag(X, Y) == pytest.approx(
        frechet_distance(X, Y), rel=0.15)


def test_mmd_identical_near_zero_shifted_positive():
    X = RNG.normal(size=(400, 5))
    m0 = mmd_rbf(X, X.copy(), n_sub=400, seed=0)
    assert m0["mmd2"] == pytest.approx(0.0, abs=1e-9)
    Y = RNG.normal(loc=1.5, size=(400, 5))
    m1 = mmd_rbf(X, Y, n_sub=400, seed=0)
    assert m1["mmd"] > 0.1
    # Deterministic given the seed.
    assert mmd_rbf(X, Y, n_sub=400, seed=0)["mmd2"] == m1["mmd2"]


def test_median_bandwidth_positive():
    X = RNG.normal(size=(100, 3))
    Y = RNG.normal(loc=1.0, size=(100, 3))
    g = median_bandwidth(X, Y, seed=0)
    assert g > 0 and np.isfinite(g)


def test_per_class_drift_identical_and_shifted():
    X = RNG.normal(size=(600, 4))
    y = np.repeat([0, 1, 2], 200)
    r = per_class_drift(X, y, X.copy(), y.copy())
    assert all(v["cos_dist"] == pytest.approx(0.0, abs=1e-9) for v in r.values())
    Y = X.copy()
    Y[y == 1] += np.array([3.0, 0, 0, 0])
    r2 = per_class_drift(X, y, Y, y.copy())
    assert r2[1]["cos_dist"] > r2[0]["cos_dist"]
    assert r2[1]["std_euclid_per_dim"] > 1.0
    assert r2[0]["std_euclid_per_dim"] == pytest.approx(0.0, abs=1e-9)


def test_knn_density_shifted_is_larger():
    # Cosine geometry: clusters separated in DIRECTION, not along one
    # diagonal (isotropic Gaussians shifted along (1,1,...) keep almost
    # the same cosine neighbourhoods). Reference points point along +x0.
    ref = RNG.normal(size=(2000, 8))
    ref[:, 0] += 3.0
    close = RNG.normal(size=(200, 8))
    close[:, 0] += 3.0
    far = RNG.normal(size=(200, 8))
    far[:, 1] += 3.0  # same norm, orthogonal direction
    d_close = knn_density(ref, close, k=5, ref_subsample=1000, seed=0)
    d_far = knn_density(ref, far, k=5, ref_subsample=1000, seed=0)
    assert d_far.mean() > d_close.mean() + 0.2
    assert (d_close >= 0).all() and (d_close <= 2).all()


def test_score_distribution_shift():
    a = RNG.normal(size=1000)
    b = RNG.normal(size=1000)
    r0 = score_distribution_shift(a, b)
    assert r0["ks_stat"] < 0.1
    c = RNG.normal(loc=1.0, size=1000)
    r1 = score_distribution_shift(a, c)
    assert r1["ks_stat"] > 0.3
    assert r1["wasserstein_over_iqr"] > 0.5


# ---------------------------------------------------------------------------
# detection.py
# ---------------------------------------------------------------------------

def test_detection_metrics_perfect_separation():
    s_in = np.zeros(100)
    s_out = np.ones(100)
    r = detection_metrics(s_in, s_out)
    assert r["auroc"] == pytest.approx(1.0)
    assert r["fpr95"] == pytest.approx(0.0)
    assert r["far_at_val95"] == pytest.approx(1.0)


def test_detection_metrics_no_separation():
    s_in = RNG.normal(size=2000)
    s_out = RNG.normal(size=2000)
    r = detection_metrics(s_in, s_out)
    assert r["auroc"] == pytest.approx(0.5, abs=0.03)
    # Threshold at val 95th pct flags ~5% of in-dist by construction;
    # for identical distributions it flags ~5% of shifted too.
    assert r["far_at_val95"] == pytest.approx(0.05, abs=0.03)


def test_detection_metrics_inverted_score():
    # Confidence-like: low = shifted.
    s_in = np.full(100, 0.99)
    s_out = np.full(100, 0.01)
    r = detection_metrics(s_in, s_out, higher_is_shifted=False)
    assert r["auroc"] == pytest.approx(1.0)


def test_combined_rank_score():
    ref = {"a": np.arange(100, dtype=float), "b": np.arange(100, dtype=float)}
    s = combined_rank_score({"a": np.array([0.0, 99.0]),
                             "b": np.array([0.0, 99.0])}, ref)
    assert s[0] < 0.05 and s[1] > 0.95


# ---------------------------------------------------------------------------
# synthetic_corruption.py (SYNTHETIC EMBEDDING-LEVEL PROXY)
# ---------------------------------------------------------------------------

def test_corrupt_gaussian_noise_increases_variance():
    X = RNG.normal(size=(500, 16))
    Y = corrupt_embeddings(X, "gaussian_noise", 1.0, seed=0,
                           ref_std=np.ones(16))
    assert Y.var() > X.var()
    assert Y.shape == X.shape
    # Deterministic given the seed.
    Y2 = corrupt_embeddings(X, "gaussian_noise", 1.0, seed=0,
                            ref_std=np.ones(16))
    assert np.array_equal(Y, Y2)


def test_corrupt_norm_scale():
    X = RNG.normal(size=(100, 8))
    Y = corrupt_embeddings(X, "norm_scale", 2.0, seed=0)
    assert np.allclose(np.linalg.norm(Y, axis=1),
                       2.0 * np.linalg.norm(X, axis=1))


def test_corrupt_mean_shift_moves_mean():
    X = RNG.normal(size=(500, 8))
    Y = corrupt_embeddings(X, "mean_shift", 1.0, seed=0,
                           ref_std=np.ones(8))
    assert np.linalg.norm(Y.mean(0) - X.mean(0)) == pytest.approx(1.0, abs=0.1)


def test_corrupt_dim_dropout_zeroes_dims():
    X = RNG.normal(size=(100, 20))
    Y = corrupt_embeddings(X, "dim_dropout", 0.25, seed=0)
    zero_cols = (np.abs(Y).max(axis=0) == 0)
    assert zero_cols.sum() == pytest.approx(5, abs=2)
    assert np.allclose(Y[:, ~zero_cols], X[:, ~zero_cols])


def test_corrupt_unknown_kind_raises():
    with pytest.raises(ValueError):
        corrupt_embeddings(np.zeros((4, 4)), "nope", 1.0)


# ---------------------------------------------------------------------------
# image_corruption.py (pipeline only -- experiment BLOCKED)
# ---------------------------------------------------------------------------

def _rgb(seed=0, h=32, w=32):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_brightness_raises_mean_and_preserves_shape():
    img = _rgb()
    out = apply_corruption(img, "brightness", 1.3)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert out.astype(float).mean() > img.astype(float).mean()


def test_contrast_flattens_std():
    img = _rgb()
    out = apply_corruption(img, "contrast", 0.7)
    assert out.astype(float).std() < img.astype(float).std()


def test_saturation_zero_is_grey():
    img = _rgb()
    out = apply_corruption(img, "saturation", 0.5)
    assert out.shape == img.shape
    grey = np.asarray(img, dtype=float).mean(axis=2)
    out_spread = np.abs(out.astype(float) - grey[..., None]).mean()
    in_spread = np.abs(img.astype(float) - grey[..., None]).mean()
    assert out_spread < in_spread


def test_gaussian_noise_increases_variance():
    img = np.full((16, 16, 3), 128, dtype=np.uint8)
    out = apply_corruption(img, "gaussian_noise", 25.0)
    assert out.astype(float).std() > 10.0


def test_gaussian_blur_reduces_high_frequency_energy():
    img = _rgb()
    out = apply_corruption(img, "gaussian_blur", 2.0)
    lap = lambda a: np.abs(np.diff(a.astype(float), axis=1)).mean()
    assert lap(out) < lap(img)


def test_jpeg_roundtrip_changes_pixels_preserves_shape():
    img = _rgb()
    out = apply_corruption(img, "jpeg", 30)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert not np.array_equal(out, img)


def test_image_corruption_bad_inputs_raise():
    with pytest.raises(ValueError):
        apply_corruption(_rgb(), "nope", 1.0)
    with pytest.raises(ValueError):
        apply_corruption(_rgb(), "brightness", 9.9)
    with pytest.raises(ValueError):
        apply_corruption(np.zeros((10, 10), dtype=np.uint8), "brightness", 1.3)


def test_image_experiment_reports_blocked():
    r = run_image_corruption_experiment()
    assert r["status"] == "BLOCKED"
    assert r["pipeline_ready"] is True
    assert set(r["corruptions"]) == set(CORRUPTIONS)


# ---------------------------------------------------------------------------
# loco.py
# ---------------------------------------------------------------------------

def test_loco_detects_far_held_out_class():
    rng = np.random.default_rng(0)
    # 3 clusters separated in DIRECTION (orthogonal axes): cosine KNN
    # can only separate them this way -- isotropic blobs shifted along
    # one diagonal share the same direction and look near-identical
    # under cosine distance.
    means = [np.eye(8)[0] * 5, np.eye(8)[1] * 5, np.eye(8)[2] * 5]
    Xtr = np.vstack([rng.normal(loc=m, size=(300, 8)) for m in means])
    ytr = np.repeat([0, 1, 2], 300)
    X_held = rng.normal(loc=means[2], size=(100, 8))  # class 2, unseen
    X_in = rng.normal(loc=means[0], size=(100, 8))    # in-dist (class 0)
    r = loco_scores(Xtr, ytr, held_class=2, X_held=X_held, X_indist=X_in,
                    k=5, knn_ref_subsample=500, seed=0)
    assert r["knn"]["auroc"] > 0.95
    assert r["maha"]["auroc"] > 0.95
    assert r["n_fit"] == 600


# ---------------------------------------------------------------------------
# monitoring.py
# ---------------------------------------------------------------------------

def test_monitor_in_dist_batches_rarely_alert_shifted_always():
    rng = np.random.default_rng(0)
    X_ref = rng.normal(size=(5000, 8))
    X_cal = rng.normal(size=(2000, 8))
    mon = DriftMonitor(batch_size=128, knn_ref_subsample=2000,
                       seed=0).fit(X_ref, X_cal, n_null_batches=50)
    # Per-sample 95th-pct thresholds flag ~5% of fresh in-dist samples.
    s = mon.sample_scores(rng.normal(size=(2000, 8)))
    far = ((s["knn_density"] >= mon.sample_thr_["knn_density"])
           | (s["maha"] >= mon.sample_thr_["maha"])).mean()
    assert 0.03 < far < 0.20
    # In-dist batches: low alert rate.
    in_batches = partition_batches(rng.normal(size=(1280, 8)),
                                   batch_size=128, seed=1)
    rate_in, _ = mon.batch_alert_rate(in_batches)
    assert rate_in <= 0.3
    # Shifted batches (+2 in one dim): high alert rate.
    sh = rng.normal(size=(1280, 8))
    sh[:, 0] += 2.0
    sh_batches = partition_batches(sh, batch_size=128, seed=2)
    rate_sh, _ = mon.batch_alert_rate(sh_batches)
    assert rate_sh >= 0.8
    # Batch thresholds exist for every metric.
    assert set(mon.batch_thr_) == {"mean_knn_density", "mean_maha", "mmd",
                                   "diag_frechet", "frac_flagged"}
