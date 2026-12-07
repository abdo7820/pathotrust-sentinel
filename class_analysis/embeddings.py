"""Embedding visualisation (#8.2): PCA, t-SNE on a justified subsample,
and centroid distances between classes.

Centroids are computed on the TRAIN split (the in-distribution
reference). CRC-VAL / val class centroids are compared against them.
Distances are Euclidean on L2-normalised embeddings (cosine geometry),
which is the geometry the KNN OOD score uses.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from .load import CLASSES


def l2_normalize(X):
    X = np.asarray(X, dtype=np.float64)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def class_centroids(X, y, classes=CLASSES):
    """Mean L2-normalised embedding per class -> (9, D) float64."""
    Xn = l2_normalize(X)
    cents = []
    for i in range(len(classes)):
        m = np.asarray(y) == i
        cents.append(Xn[m].mean(axis=0) if m.sum() else np.zeros(X.shape[1]))
    return np.stack(cents)


def centroid_distance_matrix(centroids):
    """Pairwise Euclidean distance between L2-normalised centroids
    (0 = identical direction, sqrt(2) = orthogonal, 2 = opposite)."""
    C = l2_normalize(centroids)
    d = np.sqrt(np.maximum(
        2.0 - 2.0 * (C @ C.T), 0.0))
    np.fill_diagonal(d, 0.0)  # exact zero on the diagonal (float noise)
    return d


def nearest_centroid_classes(dist, classes=CLASSES):
    """For each class, the other classes sorted by centroid distance."""
    out = {}
    for i, c in enumerate(classes):
        order = np.argsort(dist[i])
        out[c] = [{"class": classes[j], "dist": float(dist[i, j])}
                  for j in order if j != i]
    return out


def pca_project(X_fit, X_map, n_components=2, random_state=0):
    """Fit PCA on X_fit (reference), project X_map. Returns
    (coords (N,2), explained_variance_ratio)."""
    pca = PCA(n_components=n_components, random_state=random_state)
    pca.fit(np.asarray(X_fit, dtype=np.float64))
    return (pca.transform(np.asarray(X_map, dtype=np.float64)),
            pca.explained_variance_ratio_.tolist())


def tsne_project(X, perplexity=30, random_state=0, n_iter=1000):
    """t-SNE on a subsample (caller justifies the subsample). Returns
    (N,2) coords. Uses sklearn Barnes-Hut; deterministic seed."""
    tsne = TSNE(n_components=2, perplexity=perplexity,
                random_state=random_state, max_iter=n_iter,
                init="pca", learning_rate="auto")
    return tsne.fit_transform(np.asarray(X, dtype=np.float64))


def stratified_subsample_idx(y, pred, n_target, rng, include_all_errors=True,
                             include_classes=None):
    """Subsample indices for visualisation: all errors + all samples of
    include_classes + a stratified random draw of the rest, totalling
    ~n_target. Deterministic given rng. Returns sorted index array.
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    keep = set()
    if include_all_errors:
        keep.update(np.where(y != pred)[0].tolist())
    if include_classes:
        for c in include_classes:
            keep.update(np.where(y == c)[0].tolist())
    rest = np.array([i for i in range(len(y)) if i not in keep])
    n_rest = max(0, n_target - len(keep))
    if n_rest and len(rest):
        # Stratified by true class.
        chosen = []
        classes, counts = np.unique(y[rest], return_counts=True)
        for c, cnt in zip(classes, counts):
            pool = rest[y[rest] == c]
            k = int(round(n_rest * cnt / len(rest)))
            k = min(k, len(pool))
            chosen.append(rng.choice(pool, size=k, replace=False))
        keep.update(np.concatenate(chosen).tolist())
    return np.array(sorted(keep), dtype=np.int64)
