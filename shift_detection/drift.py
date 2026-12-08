"""Embedding-level distribution-shift detection for PathoTrust v3.

Improvement #5 of the v3 master prompt. Works purely from the staged
phikon2 embeddings (train/val/calib/crcval) and the saved #2 signals --
no retraining, no .pkl loads, no raw images (none are reachable; see
image_corruption.py, whose experiment is BLOCKED).

Metrics implemented here
------------------------
* per-dimension mean/std shift (standardised by the reference std),
* Frechet distance between Gaussians fitted to two embedding sets
  (full covariance, plus a diagonal-covariance variant for small batches),
* MMD with an RBF kernel (median-heuristic bandwidth, subsampled with a
  fixed seed and a split-half no-shift control),
* per-class drift (cosine distance and standardised Euclidean distance
  between class means, reference vs shifted, with the in-dist control),
* KNN-density scores (mean cosine distance to the k nearest reference
  embeddings; reference subsampled -- see knn_density),
* score-distribution shift for saved per-sample signals (two-sample KS
  statistic and 1-Wasserstein distance).

Val-optimism caveat (#1): val metrics are optimistic (same-slide tiles
almost certainly mixed across train/val/calib; only CRC-VAL is a clean
generalisation estimate). Every val-based number in this step carries it.
CRC-VAL is used here ONLY as the shifted distribution for drift
evaluation -- never to fit thresholds.
"""
from pathlib import Path

import numpy as np
from scipy import linalg, stats

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


# ---------------------------------------------------------------------------
# Per-dimension shift
# ---------------------------------------------------------------------------

def per_dim_shift(X_ref, X_test):
    """Standardised per-dimension mean shift.

    Returns dict with:
      mean_abs_shift : mean over dims of |mean_test - mean_ref| / std_ref
      max_abs_shift  : max over dims of the same
      frac_gt_0.5    : fraction of dims with |shift| > 0.5 (a large shift)
      shift          : the (D,) standardised shift vector itself
      std_ratio      : per-dim std_test / std_ref (median and IQR reported)
    """
    X_ref = np.asarray(X_ref, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    mu_r, sd_r = X_ref.mean(0), X_ref.std(0)
    sd_r = np.where(sd_r == 0, 1.0, sd_r)
    shift = (X_test.mean(0) - mu_r) / sd_r
    ratio = X_test.std(0) / sd_r
    return dict(
        mean_abs_shift=float(np.abs(shift).mean()),
        max_abs_shift=float(np.abs(shift).max()),
        frac_gt_0p5=float((np.abs(shift) > 0.5).mean()),
        frac_gt_1p0=float((np.abs(shift) > 1.0).mean()),
        shift=shift,
        std_ratio_median=float(np.median(ratio)),
        std_ratio_iqr=[float(np.percentile(ratio, 25)),
                       float(np.percentile(ratio, 75))],
    )


# ---------------------------------------------------------------------------
# Frechet distance
# ---------------------------------------------------------------------------

def _cov(X):
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(0, keepdims=True)
    return (Xc.T @ Xc) / max(len(X) - 1, 1)


def frechet_distance(X_ref, X_test, eps=1e-6):
    """Frechet distance between Gaussians fitted to X_ref and X_test.

    F = ||mu_r - mu_t||^2 + Tr(C_r + C_t - 2 sqrt(C_r C_t)).
    A ridge eps*I is added to both covariances for numerical stability.
    Returns 0.0 for two identical inputs (up to fp error, clipped at 0).
    """
    X_ref = np.asarray(X_ref, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    mu_r, mu_t = X_ref.mean(0), X_test.mean(0)
    C_r = _cov(X_ref) + eps * np.eye(X_ref.shape[1])
    C_t = _cov(X_test) + eps * np.eye(X_test.shape[1])
    diff = mu_r - mu_t
    covmean = linalg.sqrtm(C_r @ C_t)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fd = float(diff @ diff + np.trace(C_r + C_t - 2 * covmean))
    return max(fd, 0.0)


def frechet_distance_diag(X_ref, X_test):
    """Diagonal-covariance Frechet distance (usable on small batches).

    Uses per-dimension variances only, so it is defined even when the
    batch size is far below the embedding dimension.
    """
    X_ref = np.asarray(X_ref, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    return frechet_diag_from_stats(X_ref.mean(0), X_ref.var(0), X_test)


def column_stats(X, chunk=4096):
    """Per-column float64 (mean, variance) without a float64 copy of X."""
    n, d = X.shape
    total = np.zeros(d)
    for i in range(0, n, chunk):
        total += np.asarray(X[i:i + chunk], dtype=np.float64).sum(0)
    mean = total / n
    sq = np.zeros(d)
    for i in range(0, n, chunk):
        sq += np.square(np.asarray(X[i:i + chunk], dtype=np.float64) - mean).sum(0)
    return mean, sq / n


def frechet_diag_from_stats(mu_r, v_r, X_test):
    """frechet_distance_diag with precomputed reference mean/variance."""
    X_test = np.asarray(X_test, dtype=np.float64)
    mu_t, v_t = X_test.mean(0), X_test.var(0)
    diff = mu_r - mu_t
    return float(diff @ diff + np.sum(v_r + v_t - 2 * np.sqrt(np.maximum(v_r * v_t, 0))))


# ---------------------------------------------------------------------------
# MMD (RBF kernel)
# ---------------------------------------------------------------------------

def _rbf_kernel(X, Y, gamma):
    """RBF kernel matrix exp(-gamma * ||x-y||^2), chunked over rows of X."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    x2 = np.sum(X * X, axis=1, keepdims=True)
    y2 = np.sum(Y * Y, axis=1, keepdims=True).T
    out = np.empty((len(X), len(Y)), dtype=np.float64)
    for i in range(0, len(X), 512):
        d2 = x2[i:i + 512] + y2 - 2.0 * (X[i:i + 512] @ Y.T)
        out[i:i + 512] = np.exp(-gamma * np.maximum(d2, 0.0))
    return out


def median_bandwidth(X, Y, seed=0, n_pairs=2000):
    """Median-heuristic gamma from random cross pairs of X and Y."""
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(X), size=n_pairs)
    iy = rng.integers(0, len(Y), size=n_pairs)
    d = np.linalg.norm(np.asarray(X)[ix] - np.asarray(Y)[iy], axis=1)
    med = np.median(d)
    if med <= 0:
        return 1.0
    return 1.0 / (2.0 * med * med)


def mmd_rbf(X, Y, gamma=None, n_sub=2000, seed=0):
    """Biased (V-statistic) squared MMD with an RBF kernel.

    Both sets are subsampled to n_sub rows (fixed seed) -- justified
    because the kernel matrices are O(n^2) memory and the MMD estimate
    is already stable at n=2000 (checked in the runner with n=5000).
    Returns dict(mmd2, mmd, gamma, n). gamma defaults to the median
    heuristic computed on the subsamples.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X)
    Y = np.asarray(Y)
    xs = X[rng.choice(len(X), size=min(n_sub, len(X)), replace=False)]
    ys = Y[rng.choice(len(Y), size=min(n_sub, len(Y)), replace=False)]
    if gamma is None:
        gamma = median_bandwidth(xs, ys, seed=seed)
    kxx = _rbf_kernel(xs, xs, gamma)
    kyy = _rbf_kernel(ys, ys, gamma)
    kxy = _rbf_kernel(xs, ys, gamma)
    mmd2 = float(kxx.mean() + kyy.mean() - 2.0 * kxy.mean())
    return dict(mmd2=mmd2, mmd=float(np.sqrt(max(mmd2, 0.0))),
                gamma=float(gamma), n=int(len(xs)))


# ---------------------------------------------------------------------------
# Per-class drift
# ---------------------------------------------------------------------------

def per_class_drift(X_ref, y_ref, X_test, y_test):
    """Per-class mean drift between a reference and a test embedding set.

    For each class present in both sets: cosine distance between the
    class means, and the Euclidean distance between the means divided
    by sqrt(D) after standardising by the reference per-dim std
    (so 1.0 means a one-reference-std shift per dimension on average).
    Returns dict class -> dict(cos_dist, std_euclid_per_dim, n_ref, n_test).
    """
    X_ref = np.asarray(X_ref, dtype=np.float64)
    X_test = np.asarray(X_test, dtype=np.float64)
    sd_r = X_ref.std(0)
    sd_r = np.where(sd_r == 0, 1.0, sd_r)
    out = {}
    for k in sorted(set(np.unique(y_ref)) & set(np.unique(y_test))):
        mr = X_ref[y_ref == k].mean(0)
        mt = X_test[y_test == k].mean(0)
        cos = 1.0 - float(mr @ mt / (np.linalg.norm(mr) * np.linalg.norm(mt)))
        std_euclid = float(np.linalg.norm((mt - mr) / sd_r) / np.sqrt(X_ref.shape[1]))
        out[int(k)] = dict(cos_dist=cos, std_euclid_per_dim=std_euclid,
                           n_ref=int((y_ref == k).sum()),
                           n_test=int((y_test == k).sum()))
    return out


# ---------------------------------------------------------------------------
# KNN density (mean distance to the k nearest reference embeddings)
# ---------------------------------------------------------------------------

def knn_density(X_ref, X, k=10, ref_subsample=None, seed=0):
    """Mean cosine distance to the k nearest reference embeddings.

    Higher = sparser neighbourhood = more drifted / more OOD. Differs
    from the v2 KNN score (distance to the k-th neighbour only) by
    averaging over all k neighbours, which is less noisy per sample.

    ref_subsample: cap on reference rows (fixed-seed random draw).
    Justification: the density estimate is stable at 10k references
    (neighbourhoods are dense in 1024-d at this sample size) and the
    full 80k reference makes scoring ~8x slower on this VM.
    Computed with a float32 matmul after L2 normalisation (cosine via
    inner product), chunked over query rows to bound memory.
    """
    rng = np.random.default_rng(seed)
    X_ref = np.asarray(X_ref, dtype=np.float32)
    X = np.asarray(X, dtype=np.float32)
    if ref_subsample is not None and len(X_ref) > ref_subsample:
        X_ref = X_ref[rng.choice(len(X_ref), size=ref_subsample, replace=False)]
    Rn = X_ref / np.linalg.norm(X_ref, axis=1, keepdims=True)
    out = np.empty(len(X), dtype=np.float64)
    for i in range(0, len(X), 2000):
        Q = X[i:i + 2000]
        Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
        sim = Qn @ Rn.T  # (chunk, n_ref) cosine similarities
        # k largest similarities -> k smallest distances
        part = np.partition(sim, -k, axis=1)[:, -k:]
        out[i:i + 2000] = 1.0 - part.mean(axis=1)
    return out


# ---------------------------------------------------------------------------
# Distribution shift of a 1-D per-sample score
# ---------------------------------------------------------------------------

def score_distribution_shift(s_ref, s_test):
    """Two-sample KS statistic/p-value and 1-Wasserstein distance."""
    s_ref = np.asarray(s_ref, dtype=np.float64)
    s_test = np.asarray(s_test, dtype=np.float64)
    ks = stats.ks_2samp(s_ref, s_test)
    w = stats.wasserstein_distance(s_ref, s_test)
    # Normalised Wasserstein: divide by the reference IQR so metrics with
    # different scales are comparable in the report table.
    iqr = np.percentile(s_ref, 75) - np.percentile(s_ref, 25)
    return dict(ks_stat=float(ks.statistic), ks_p=float(ks.pvalue),
                wasserstein=float(w),
                wasserstein_over_iqr=float(w / iqr) if iqr > 0 else float("nan"),
                median_ref=float(np.median(s_ref)),
                median_test=float(np.median(s_test)),
                median_shift=float(np.median(s_test) - np.median(s_ref)))
