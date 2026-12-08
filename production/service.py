"""Production service core for PathoTrust v3 (improvement #10).

Embedding-mode service: input is a 1024-d Phikon-v2 embedding.
Returns the FULL v3 report: predicted class, calibrated confidence,
all 7 signals with per-signal flags, the V3 4-way decision, the
randomised APS conformal set (alpha from config, corrected #3
construction), the human-review flag, and a per-stage latency
breakdown (fast exact path from #9: fused logits signals + matmul
KNN + BLAS Mahalanobis).

Loads ONLY the versioned reproduction artifact built by
build_artifact.py (joblib heads + refs.npz + manifest), validated
through config.load_config. NEVER loads any frozen v2 .pkl.

NN search mode comes from the config: "exact" (default, decision
identical to #2) or "hnsw" (opt-in; #9 measured 2/1,000 CRC-VAL
decision flips at ef=128 -- the service reports the mode on every
report so a flip can never be silent).
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax

PROD_DIR = Path(__file__).resolve().parent
ROOT = PROD_DIR.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "space-build"))

import joblib  # noqa: E402
from conformal.conformal import ConformalPredictor  # noqa: E402
from inference_perf.fast_knn import ExactMatmulKNN, FaissHnswKNN  # noqa: E402
from inference_perf.fast_signals import (  # noqa: E402
    fast_mahalanobis_blas, fused_logits_signals)
from shift_detection.drift import column_stats  # noqa: E402
from shift_detection.monitoring import DriftMonitor  # noqa: E402
from trust_engine_v3 import thresholds as T  # noqa: E402

from .config import DEFAULT_CONFIG, load_config  # noqa: E402

EMBEDDING_DIM = 1024
SIGNAL_NAMES = ("conf", "entropy", "margin", "mi", "knn", "maha", "energy")
# Trigger direction: True = flags when ABOVE threshold, False = BELOW.
FLAG_ABOVE = dict(conf=False, entropy=True, margin=False, mi=True,
                  knn=True, maha=True, energy=True)


def _l2_normalize_inplace(X, chunk=4096):
    """Same maths as _l2_normalize, overwriting X (float32) to save RAM."""
    for i in range(0, len(X), chunk):
        part = X[i:i + chunk]
        n = np.linalg.norm(part, axis=1, keepdims=True)
        n[n == 0] = 1.0
        part /= n
    return X


def _l2_normalize(X):
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


class ServiceError(ValueError):
    """Bad input to the service (wrong shape, non-finite values)."""


def validate_embedding(embedding):
    """(1024,) finite float64 array or raise ServiceError."""
    try:
        x = np.asarray(embedding, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ServiceError(f"embedding is not a numeric vector: {exc}") from exc
    if x.shape != (EMBEDDING_DIM,):
        raise ServiceError(
            f"embedding must have {EMBEDDING_DIM} values, got {x.shape[0]}")
    if not np.isfinite(x).all():
        raise ServiceError("embedding contains non-finite values")
    return x


class ProductionService:
    """Loads the versioned artifact once; predict_one / predict_batch."""

    def __init__(self, config_path=DEFAULT_CONFIG):
        self.config = load_config(config_path)
        self.model_id = self.config.model_id
        self.classes = list(self.config.classes)
        self.temperature = self.config.temperature
        self.thr = dict(self.config.thresholds)
        t0 = time.perf_counter()
        self.members = joblib.load(self.config.heads_path)
        refs = np.load(self.config.refs_path)
        X_train = np.require(refs["X_train"], np.float32, ["C", "W"])
        self.y_train = np.asarray(refs["y_train"])
        self.maha_mu = np.asarray(refs["maha_mu"], dtype=np.float64)
        self.maha_precision = np.asarray(refs["maha_precision"], dtype=np.float64)
        self.class_baseline = np.asarray(refs["class_baseline"], dtype=np.float64)
        # -- drift monitor (reconstructed from fitted state) -----------
        # Built first: it takes what it needs from the raw embeddings, which
        # are then normalised in place for the KNN (one copy in RAM, not two).
        self.drift = self._reconstruct_drift(refs, X_train)
        # -- NN search (config-pinned) --------------------------------
        nn = self.config.nn_search
        if nn["mode"] == "exact":
            self.knn = ExactMatmulKNN(k=int(nn.get("k", 10)))
            self.knn.Xn = _l2_normalize_inplace(X_train)
        else:
            self.knn = FaissHnswKNN(k=int(nn.get("k", 10)),
                                    ef_search=int(nn.get("hnsw_ef_search", 128)))
            self.knn.fit(X_train)
        self.nn_mode = nn["mode"]
        del X_train
        # -- conformal (qhat fitted on calib at build time) ------------
        cc = self.config.conformal
        self.conformal = ConformalPredictor(method=cc["method"],
                                            alpha=float(cc["alpha"]),
                                            seed=int(cc.get("seed", 0)))
        self.conformal.qhat = float(cc["qhat"])
        self.conformal.n_calib = int(
            self.config.manifest["conformal"]["n_calib"])
        # Pre-normalised drift KNN reference: DriftMonitor.sample_scores
        # re-normalises its 10k reference on EVERY call (the main cost of
        # the per-prediction drift flag). Same maths as
        # shift_detection.drift.knn_density, reference normalised once.
        self._drift_knn_ref_n = _l2_normalize(self.drift.X_knn_ref_)
        self.load_seconds = time.perf_counter() - t0

    def _reconstruct_drift(self, refs, X_train):
        dm_cfg = self.config.drift_monitor
        mon = DriftMonitor(batch_size=int(dm_cfg["batch_size"]), k=10,
                           knn_ref_subsample=10000, seed=0,
                           min_votes=int(dm_cfg.get("min_votes", 2)),
                           flagged_frac_alert=float(
                               dm_cfg.get("flagged_frac_alert", 0.20)))
        mon.ref_mean_, mon.ref_var_ = column_stats(X_train)
        mon.X_knn_ref_ = X_train[np.asarray(refs["drift_knn_ref_idx"])]
        mon.X_mmd_ref_ = X_train[np.asarray(refs["drift_mmd_ref_idx"])]
        mon.gamma_ = float(np.asarray(refs["drift_gamma"])[0])
        mon.mu_ = np.asarray(refs["drift_mu"], dtype=np.float64)
        mon.precision_ = np.asarray(refs["drift_precision"], dtype=np.float64)
        mon.sample_thr_ = {k: float(v) for k, v in dm_cfg["sample_thr"].items()}
        mon.batch_thr_ = {k: float(v) for k, v in dm_cfg["batch_thr"].items()}
        mon.n_null_batches_ = int(
            self.config.manifest["drift_monitor"]["n_null_batches"])
        return mon

    # -- core computation ----------------------------------------------
    def _member_logits(self, X):
        """(M, N, K) raw logits (log-probabilities, v2 Classifier)."""
        return np.stack([m.logits(X) for m in self.members])

    def _signals(self, member_logits, X):
        """7 signals + pred + calibrated probs, fused fast path (#9)."""
        sig = fused_logits_signals(member_logits, self.temperature)
        sig["knn"] = self.knn.kth_distance(X)
        sig["maha"] = fast_mahalanobis_blas(self.maha_mu,
                                            self.maha_precision, X)
        Lmean = np.asarray(member_logits, dtype=np.float64).mean(0)
        Pm = softmax(Lmean / self.temperature, axis=1)
        sig["pred"] = Pm.argmax(1)
        sig["probs"] = Pm
        return sig

    def _decide(self, sig):
        cats, n_unc, n_ood = T.decide(sig, self.thr)
        return cats, n_unc, n_ood

    def _assemble(self, sig, cats, n_unc, n_ood, sets, lat, image_ids):
        reports = []
        for i in range(len(cats)):
            flags = {s: bool((sig[s][i] > self.thr[s]) if FLAG_ABOVE[s]
                             else (sig[s][i] < self.thr[s]))
                     for s in SIGNAL_NAMES}
            pred = int(sig["pred"][i])
            notes = []
            if cats[i] == T.OOD:
                notes.append(
                    f"Embedding is far from the training distribution "
                    f"({int(n_ood[i])} OOD signal(s) above threshold).")
            elif cats[i] == T.UNCERTAIN:
                notes.append("One uncertainty signal outside the validated range.")
            elif cats[i] == T.REVIEW:
                notes.append(
                    f"{int(n_unc[i])} uncertainty signal(s) triggered"
                    + (f" and {int(n_ood[i])} OOD signal(s)"
                       if n_ood[i] else "")
                    + "; human review required.")
            reports.append(dict(
                model_id=self.model_id,
                image_id=image_ids[i] if image_ids else None,
                predicted_class=self.classes[pred],
                predicted_class_idx=pred,
                calibrated_confidence=float(sig["conf"][i]),
                probabilities={c: float(sig["probs"][i][j])
                               for j, c in enumerate(self.classes)},
                signals={s: float(sig[s][i]) for s in SIGNAL_NAMES},
                signal_flags=flags,
                signal_thresholds={s: float(self.thr[s]) for s in SIGNAL_NAMES},
                n_uncertainty_signals=int(n_unc[i]),
                n_ood_signals=int(n_ood[i]),
                decision=str(cats[i]),
                human_review=bool(cats[i] != T.RELIABLE),
                conformal=dict(
                    method=self.conformal.method,
                    alpha=float(self.conformal.alpha),
                    set=[self.classes[j] for j in np.where(sets[i])[0]],
                    size=int(sets[i].sum())),
                nn_search_mode=self.nn_mode,
                latency_ms=lat,
                notes=notes,
                disclaimer=("Research prototype. Not a medical device. "
                            "Valid only within the evaluated dataset scope. "
                            "Val-based numbers are optimistic (#1: slide "
                            "disjointness unproven); CRC-VAL is the clean "
                            "generalisation estimate.")))
        return reports

    # -- public API ------------------------------------------------------
    def predict_one(self, embedding, image_id=None):
        """Full v3 report for one 1024-d embedding."""
        x = validate_embedding(embedding)
        t = {}
        t0 = time.perf_counter()
        L = self._member_logits(x[None].astype(np.float32))
        t["mlp_logits_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        sig = self._signals(L, x[None].astype(np.float32))
        t["signals_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        cats, n_unc, n_ood = self._decide(sig)
        t["decide_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        sets = self.conformal.predict_sets(sig["probs"])
        t["conformal_ms"] = (time.perf_counter() - t0) * 1000
        t["total_ms"] = (t["mlp_logits_ms"] + t["signals_ms"]
                         + t["decide_ms"] + t["conformal_ms"])
        return self._assemble(sig, cats, n_unc, n_ood, sets, t,
                              [image_id])[0]

    def predict_batch(self, embeddings, image_ids=None):
        """Full v3 reports for an (N, 1024) embedding matrix (N <= 1024).

        Latency is reported per batch and per sample (mean).
        """
        X = np.asarray(embeddings, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != EMBEDDING_DIM:
            raise ServiceError(
                f"embeddings must be (N, {EMBEDDING_DIM}), got {X.shape}")
        if len(X) == 0 or len(X) > 1024:
            raise ServiceError("batch size must be 1..1024")
        if not np.isfinite(X).all():
            raise ServiceError("embeddings contain non-finite values")
        if image_ids is not None and len(image_ids) != len(X):
            raise ServiceError("image_ids length must match batch size")
        t = {}
        t0 = time.perf_counter()
        L = self._member_logits(X.astype(np.float32))
        t["mlp_logits_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        sig = self._signals(L, X.astype(np.float32))
        t["signals_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        cats, n_unc, n_ood = self._decide(sig)
        t["decide_ms"] = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        sets = self.conformal.predict_sets(sig["probs"])
        t["conformal_ms"] = (time.perf_counter() - t0) * 1000
        t["total_ms"] = (t["mlp_logits_ms"] + t["signals_ms"]
                         + t["decide_ms"] + t["conformal_ms"])
        t["per_sample_ms"] = t["total_ms"] / len(X)
        t["n"] = len(X)
        return self._assemble(sig, cats, n_unc, n_ood, sets, t,
                              list(image_ids) if image_ids else None)

    # -- drift -----------------------------------------------------------
    def sample_drift_flags(self, X):
        """Per-sample drift flags vs the #5 95th-pct calib thresholds.

        Same maths as DriftMonitor.sample_scores (knn_density = mean
        cosine distance to the k=10 nearest of the 10k reference;
        global Mahalanobis), but the reference is normalised once at
        load instead of on every call -- verified equivalent in
        test_service.py::test_sample_drift_flags_match_monitor.
        """
        X = np.asarray(X, dtype=np.float32)
        Xn = _l2_normalize(X)
        S = Xn @ self._drift_knn_ref_n.T
        k = self.drift.k
        part = np.partition(S, -k, axis=1)[:, -k:]
        knn_density = 1.0 - part.mean(axis=1)
        maha = self.drift._maha(X)
        flagged = ((knn_density >= self.drift.sample_thr_["knn_density"])
                   | (maha >= self.drift.sample_thr_["maha"]))
        return dict(knn_density=knn_density, maha=maha, flagged=flagged)

    def drift_batch(self, X):
        """Batch drift metrics + alert for one (B, 1024) batch."""
        metrics = self.drift.batch_metrics(np.asarray(X, dtype=np.float32))
        alert, fired = self.drift.alert(metrics)
        return dict(metrics=metrics, alert=bool(alert), fired=list(fired),
                    thresholds={k: float(v)
                                for k, v in self.drift.batch_thr_.items()})
