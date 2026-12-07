"""Fused signal computation: same maths as v2 / #2, fewer redundant ops.

The original path (trust_engine_v3.signals.ensemble_logits_to_signals)
calls uncertainty.ensemble_scores, which computes entropy + margin +
a full sort of the ensemble-mean probs -- then discards all of them
(only mutual_info is used) -- and then recomputes conf/entropy/margin
from the calibrated mean logits. The fused version computes each
quantity once:

  P      = softmax(member_logits)            (M, N, K) -- once
  mi     = entropy(mean P) - mean entropy(P)
  Lmean  = mean(member_logits) / T           (N, K) calibrated
  Pm     = softmax(Lmean); conf/entropy/margin from Pm
  energy = -logsumexp(Lmean)                 (T=1 after calibration)

Mahalanobis uses the same Ledoit-Wolf precision as v2; the fast form
computes all 9 class distances with one batched einsum instead of 9
separate einsum calls (identical arithmetic up to summation order).
"""
import numpy as np
from scipy.special import logsumexp, softmax


def _entropy(P):
    return -(P * np.log(np.clip(P, 1e-12, 1))).sum(-1)


def _margin(P):
    s = np.sort(P, -1)
    return s[..., -1] - s[..., -2]


def fused_logits_signals(member_logits, temperature):
    """member_logits: (M, N, K) raw logits. temperature: float T.

    Returns dict conf/entropy/margin/mi/energy, each (N,).
    Numerically identical to signals.ensemble_logits_to_signals with a
    TemperatureScaling(T) calibrator, up to float64 rounding.
    """
    L = np.asarray(member_logits, dtype=np.float64)
    P = softmax(L, -1)                       # (M, N, K), once
    Pm_ens = P.mean(0)
    mi = _entropy(Pm_ens) - _entropy(P).mean(0)
    Lmean = L.mean(0) / float(temperature)   # calibrated mean logits
    Pm = softmax(Lmean, 1)
    return dict(conf=Pm.max(1), entropy=_entropy(Pm), margin=_margin(Pm),
                mi=mi, energy=-logsumexp(Lmean, axis=1))


def fast_mahalanobis(mu, precision, X):
    """Class-conditional Mahalanobis min-distance, batched einsum.

    mu: (K, D), precision: (D, D) float64, X: (N, D). Returns (N,).
    Same result as medtrust.ood.Mahalanobis.score up to summation order.
    """
    X = np.asarray(X, dtype=np.float64)
    diff = X[:, None, :] - mu[None, :, :]          # (N, K, D)
    d = np.einsum("nkd,de,nke->nk", diff, precision, diff)
    return d.min(1)


def fast_mahalanobis_blas(mu, precision, X):
    """Mahalanobis min-distance via BLAS GEMM (identical result, ~30x
    faster than the einsum form at B>=32 on this VM).

    d_k = rowwise_sum((X - mu_k) @ P * (X - mu_k)). The (X-mu_k) @ P
    product is a BLAS dgemm; np.einsum with three operands is a plain
    C loop and runs ~1 GFLOP/s here, which is why Mahalanobis -- not
    KNN -- dominates the batched path (15.7 s of 18.8 s at B=1024).
    Max relative deviation vs v2: ~1e-15 (see stage_decomp.json).
    """
    X = np.asarray(X, dtype=np.float64)
    out = np.empty((len(X), len(mu)))
    for k, m in enumerate(mu):
        D = X - m
        out[:, k] = np.einsum("ij,ij->i", D @ precision, D)
    return out.min(1)


def fast_batch_signals(member_logits, X, temperature, detectors, maha_mode="einsum"):
    """Full 7-signal dict for a batch, fused logits + fast Maha + exact
    matmul KNN (see fast_knn.ExactMatmulKNN -- the caller passes a
    detector dict with 'knn' exposing kth_distance and 'maha' as a
    (mu, precision) tuple when the fast path is wanted).
    maha_mode: "einsum" (validated) or "blas" (same result, ~30x faster).
    """
    sig = fused_logits_signals(member_logits, temperature)
    knn = detectors["knn"]
    if hasattr(knn, "kth_distance"):       # ExactMatmulKNN, Faiss*KNN
        sig["knn"] = knn.kth_distance(X)
    else:                                  # v2 sklearn KNN
        sig["knn"] = knn.score(X)
    mu, prec = detectors["maha_fast"]
    if maha_mode == "blas":
        sig["maha"] = fast_mahalanobis_blas(mu, prec, X)
    else:
        sig["maha"] = fast_mahalanobis(mu, prec, X)
    sig["pred"] = softmax(np.asarray(member_logits, dtype=np.float64).mean(0), -1).argmax(1)
    return sig
