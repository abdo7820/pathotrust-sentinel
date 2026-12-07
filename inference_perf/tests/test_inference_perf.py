"""Tests for inference_perf (#9). All synthetic / small; no model files."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent / "space-build"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from inference_perf.fast_knn import (BallTreeKNN, ExactMatmulKNN,  # noqa: E402
                                     FaissFlatKNN, FaissHnswKNN, recall_at_k)
from inference_perf.fast_signals import (fast_mahalanobis,  # noqa: E402
                                        fused_logits_signals)
from inference_perf.cache import DiskEmbeddingStore, EmbeddingCache  # noqa: E402
from inference_perf.timing import summarize  # noqa: E402


@pytest.fixture()
def small():
    rng = np.random.default_rng(0)
    Xtr = rng.normal(size=(2000, 64)).astype(np.float32)
    Xq = rng.normal(size=(50, 64)).astype(np.float32)
    return Xtr, Xq


def test_matmul_knn_matches_sklearn(small):
    from medtrust.ood import KNN
    Xtr, Xq = small
    ref = KNN(k=10).fit(Xtr).score(Xq)
    got = ExactMatmulKNN(k=10).fit(Xtr).kth_distance(Xq)
    assert np.max(np.abs(ref - got)) < 1e-5


def test_matmul_kneighbors_indices_match(small):
    from sklearn.neighbors import NearestNeighbors
    Xtr, Xq = small
    _, I_ref = NearestNeighbors(n_neighbors=10, metric="cosine").fit(Xtr).kneighbors(Xq)
    _, I_got = ExactMatmulKNN(k=10).fit(Xtr).kneighbors(Xq)
    assert recall_at_k(I_ref, I_got, k=10) == 1.0


def test_faiss_flat_matches_sklearn(small):
    from medtrust.ood import KNN
    Xtr, Xq = small
    ref = KNN(k=10).fit(Xtr).score(Xq)
    got = FaissFlatKNN(k=10).fit(Xtr).kth_distance(Xq)
    assert np.max(np.abs(ref - got)) < 1e-5


def test_faiss_hnsw_recall_and_scores(small):
    from sklearn.neighbors import NearestNeighbors
    Xtr, Xq = small
    ref = NearestNeighbors(n_neighbors=10, metric="cosine").fit(Xtr).kneighbors(Xq)
    hnsw = FaissHnswKNN(k=10, ef_search=64).fit(Xtr)
    D, I = hnsw.kneighbors(Xq)
    assert recall_at_k(ref[1], I, k=10) >= 0.95
    # Scores must also agree: recall alone cannot catch a wrong metric
    # (L2-ranked neighbours on normalised vectors have ~identical sets
    # but completely different 10th-neighbour distances).
    assert np.max(np.abs(D[:, -1] - ref[0][:, -1])) < 0.05


def test_balltree_cosine_is_invalid(small):
    """sklearn BallTree/KDTree do NOT support cosine -- recorded, not used."""
    from sklearn.neighbors import NearestNeighbors
    Xtr, Xq = small
    with pytest.raises(ValueError, match="not valid"):
        NearestNeighbors(n_neighbors=10, metric="cosine",
                         algorithm="ball_tree").fit(Xtr)


def test_fused_signals_match_original():
    from medtrust.calibration import TemperatureScaling
    from trust_engine_v3.signals import ensemble_logits_to_signals
    rng = np.random.default_rng(1)
    L = rng.normal(size=(5, 200, 9)).astype(np.float32)
    cal = TemperatureScaling()
    cal.T = 1.172
    ref = ensemble_logits_to_signals(L, calibrator=cal)
    got = fused_logits_signals(L, temperature=1.172)
    for k in ("conf", "entropy", "margin", "mi", "energy"):
        # float32 input logits: 1e-6 tolerance is float32 rounding level;
        # decision thresholds are ~1e-3, so this cannot flip a decision.
        assert np.max(np.abs(ref[k] - got[k])) < 1e-6, k


def test_fast_mahalanobis_matches_v2():
    from medtrust.ood import Mahalanobis
    rng = np.random.default_rng(2)
    Xtr = rng.normal(size=(3000, 32))
    ytr = rng.integers(0, 3, size=3000)
    Xq = rng.normal(size=(100, 32))
    m = Mahalanobis().fit(Xtr, ytr)
    ref = m.score(Xq)
    got = fast_mahalanobis(m.mu, m.P, Xq)
    assert np.max(np.abs(ref - got)) / np.maximum(1.0, np.abs(ref)).max() < 1e-9


def test_fast_mahalanobis_blas_matches_v2():
    from medtrust.ood import Mahalanobis
    from inference_perf.fast_signals import fast_mahalanobis_blas
    rng = np.random.default_rng(2)
    Xtr = rng.normal(size=(3000, 32))
    ytr = rng.integers(0, 3, size=3000)
    Xq = rng.normal(size=(100, 32))
    m = Mahalanobis().fit(Xtr, ytr)
    ref = m.score(Xq)
    got = fast_mahalanobis_blas(m.mu, m.P, Xq)
    assert np.max(np.abs(ref - got)) / np.maximum(1.0, np.abs(ref)).max() < 1e-12


def test_cache_hit_miss_and_eviction(tmp_path):
    c = EmbeddingCache(capacity=3)
    assert c.get("a") is None
    c.put("a", np.ones(4, dtype=np.float32))
    c.put("b", np.ones(4, dtype=np.float32) * 2)
    assert np.allclose(c.get("a"), 1.0)
    X, mask = c.get_many(["a", "b", "zz"])
    assert X is None and mask.tolist() == [True, True, False]
    c.put("c", np.zeros(4, dtype=np.float32))
    c.put("d", np.zeros(4, dtype=np.float32))  # evicts "a" (FIFO)
    assert c.get("a") is None and len(c) == 3
    assert c.memory_bytes() > 0


def test_disk_store_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    ids = np.array(["img_%03d" % i for i in range(100)])
    X = rng.normal(size=(100, 16)).astype(np.float32)
    store = DiskEmbeddingStore(tmp_path / "store.npz").build(ids, X)
    assert np.allclose(store.get("img_042"), X[42])
    assert store.get("missing") is None
    assert np.allclose(store.get_many(ids[:5]), X[:5])


def test_fast_batch_signals_accepts_hnsw_detector():
    """fast_batch_signals must work with any detector exposing
    kth_distance (matmul / faiss), not only the exact one -- this
    was a real crash in rerun_batch (FaissHnswKNN has no .score)."""
    from inference_perf.fast_signals import fast_batch_signals
    from inference_perf.fast_knn import FaissHnswKNN
    rng = np.random.default_rng(5)
    Xtr = rng.normal(size=(500, 32)).astype(np.float32)
    Xq = rng.normal(size=(20, 32)).astype(np.float32)
    ytr = rng.integers(0, 3, size=500)
    from medtrust.ood import Mahalanobis
    m = Mahalanobis().fit(Xtr.astype(np.float64), ytr)
    L = rng.normal(size=(2, 20, 9))
    sig = fast_batch_signals(L, Xq, 1.3,
                             {"knn": FaissHnswKNN(k=5, ef_search=32).fit(Xtr),
                              "maha_fast": (m.mu, m.P)}, maha_mode="blas")
    assert sig["knn"].shape == (20,) and np.isfinite(sig["knn"]).all()
    assert sig["pred"].shape == (20,)


def test_summarize():
    s = summarize([0.1, 0.2, 0.3], label="x")
    assert s["n"] == 3 and s["mean"] == pytest.approx(0.2) and s["p50"] == pytest.approx(0.2)
