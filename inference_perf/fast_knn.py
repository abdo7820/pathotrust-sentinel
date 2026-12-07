"""Efficient nearest-neighbour search for the KNN OOD score.

The v2 detector is exact sklearn brute-force cosine KNN (k=10) over the
79,994 train embeddings (1024-d). Score = cosine distance of the k-th
nearest neighbour. Alternatives compared here:

  ExactMatmulKNN -- exact: L2-normalise once, score = X @ X_train.T,
                    k-th largest similarity via argpartition. Same
                    result as brute force up to float32 rounding.
  FaissFlatKNN   -- faiss IndexFlatIP on normalised vectors: exact,
                    inner product = cosine similarity.
  FaissHnswKNN   -- faiss IndexHNSWFlat (approximate): recall must be
                    verified; any decision flip is reported.
  BallTreeKNN    -- sklearn NearestNeighbors algorithm="ball_tree",
                    metric="cosine" (valid in sklearn: BallTree
                    supports cosine distance).

All return (distances, indices) with distances = 1 - cosine similarity
of the k-th neighbour for the score, and full (N, k) arrays when asked.
"""
import numpy as np


def _normalize(X):
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


class ExactMatmulKNN:
    """Exact kNN via normalised matrix multiplication (float32)."""

    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y=None):
        self.Xn = _normalize(X)
        return self

    def kth_distance(self, X, chunk=512):
        """(N,) cosine distance of the k-th neighbour. Chunked to bound memory."""
        Xn = _normalize(X)
        out = np.empty(len(Xn), dtype=np.float32)
        for i in range(0, len(Xn), chunk):
            S = Xn[i:i + chunk] @ self.Xn.T          # (b, N_train)
            kth = np.partition(S, -self.k, axis=1)[:, -self.k]
            out[i:i + chunk] = 1.0 - kth
        return out

    def kneighbors(self, X, chunk=512):
        """(distances (N,k), indices (N,k)) sorted nearest-first."""
        Xn = _normalize(X)
        D = np.empty((len(Xn), self.k), dtype=np.float32)
        I = np.empty((len(Xn), self.k), dtype=np.int64)
        for i in range(0, len(Xn), chunk):
            S = Xn[i:i + chunk] @ self.Xn.T
            idx = np.argpartition(-S, self.k - 1, axis=1)[:, :self.k]
            sim = np.take_along_axis(S, idx, axis=1)
            order = np.argsort(-sim, axis=1)
            idx = np.take_along_axis(idx, order, axis=1)
            sim = np.take_along_axis(sim, order, axis=1)
            D[i:i + chunk] = 1.0 - sim
            I[i:i + chunk] = idx
        return D, I


class FaissFlatKNN:
    """faiss IndexFlatIP on normalised vectors -- exact cosine kNN."""

    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y=None):
        import faiss
        self._faiss = faiss
        Xn = _normalize(X)
        self.index = faiss.IndexFlatIP(Xn.shape[1])
        self.index.add(np.ascontiguousarray(Xn))
        return self

    def kth_distance(self, X, chunk=512):
        D, _ = self.kneighbors(X, chunk=chunk)
        return D[:, -1].astype(np.float32)

    def kneighbors(self, X, chunk=512):
        import numpy as _np
        Xn = _normalize(X)
        D = _np.empty((len(Xn), self.k), dtype=_np.float32)
        I = _np.empty((len(Xn), self.k), dtype=_np.int64)
        for i in range(0, len(Xn), chunk):
            sim, idx = self.index.search(
                _np.ascontiguousarray(Xn[i:i + chunk]), self.k)
            D[i:i + chunk] = 1.0 - sim
            I[i:i + chunk] = idx
        return D, I


class FaissHnswKNN:
    """faiss IndexHNSWFlat (approximate). efSearch controls recall/speed."""

    def __init__(self, k=10, M=32, ef_construction=200, ef_search=64):
        self.k = k
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search

    def fit(self, X, y=None):
        import faiss
        Xn = _normalize(X)
        # NOTE: IndexHNSWFlat defaults to METRIC_L2. For cosine search the
        # index MUST be built with METRIC_INNER_PRODUCT on normalised
        # vectors; with L2, search returns squared L2 distances and
        # treating them as similarities silently corrupts the KNN score
        # (this bug was caught by the decision-flip check in #9: 973/1000
        # flips with L2 vs 0 expected -- see run_bench log / report).
        self.index = faiss.IndexHNSWFlat(Xn.shape[1], self.M,
                                         faiss.METRIC_INNER_PRODUCT)
        self.index.hnsw.efConstruction = self.ef_construction
        self.index.hnsw.efSearch = self.ef_search
        self.index.add(np.ascontiguousarray(Xn))
        return self

    def kth_distance(self, X, chunk=512):
        D, _ = self.kneighbors(X, chunk=chunk)
        return D[:, -1].astype(np.float32)

    def kneighbors(self, X, chunk=512):
        Xn = _normalize(X)
        D = np.empty((len(Xn), self.k), dtype=np.float32)
        I = np.empty((len(Xn), self.k), dtype=np.int64)
        for i in range(0, len(Xn), chunk):
            sim, idx = self.index.search(
                np.ascontiguousarray(Xn[i:i + chunk]), self.k)
            D[i:i + chunk] = 1.0 - sim
            I[i:i + chunk] = idx
        return D, I


class BallTreeKNN:
    """NOT VALID for cosine: sklearn raises ValueError -- BallTree (and
    KDTree) do not support the cosine metric. Kept only so the failed
    attempt is recorded in code; fit() raises the sklearn error."""

    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y=None):
        from sklearn.neighbors import NearestNeighbors
        self.nn = NearestNeighbors(n_neighbors=self.k, metric="cosine",
                                   algorithm="ball_tree").fit(X)
        return self

    def kth_distance(self, X):
        return self.nn.kneighbors(X)[0][:, -1]

    def kneighbors(self, X):
        return self.nn.kneighbors(X)


def recall_at_k(exact_idx, approx_idx, k=10):
    """Mean fraction of the exact top-k neighbour set recovered."""
    exact_idx = np.asarray(exact_idx)[:, :k]
    approx_idx = np.asarray(approx_idx)[:, :k]
    hits = [len(set(e) & set(a)) / k for e, a in zip(exact_idx, approx_idx)]
    return float(np.mean(hits))
