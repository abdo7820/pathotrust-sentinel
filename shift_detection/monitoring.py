"""Batch drift monitoring: thresholds fitted on calib, alert rules, spec.

Deployment shape (production wiring is #10's job; this module is the
pure logic):
  * Per-sample drift scores: KNN-density (mean cosine distance to the k
    nearest train embeddings) and global Mahalanobis distance (single
    Gaussian on train, Ledoit-Wolf covariance). Per-sample alert
    thresholds are the 95th percentile of the CALIB distribution of
    each score -- so ~5% of in-dist samples flag by construction.
  * Per-batch metrics (batch size B, default 256): mean KNN-density,
    mean Mahalanobis, MMD (RBF) of the batch vs a fixed train subsample,
    diagonal-Frechet vs the train reference, and the fraction of the
    batch's samples above the per-sample 95th-pct thresholds.
  * Batch alert thresholds: the 99th percentile of each batch metric
    over bootstrap batches drawn from CALIB (the no-shift null). A
    batch alerts when >= `min_votes` batch metrics exceed their 99th-pct
    null threshold, OR the flagged fraction exceeds `flagged_frac_alert`
    (default 0.20, i.e. 2x the ~9.75% expected under no shift, since
    the flagged fraction is the union of two 5% per-score rules).
  * Implied false-alarm rate: ~1% per batch metric by construction at
    the 99th pct; the realised batch FAR is measured on held-out VAL
    batches in the runner (val is in-dist, modulo the #1 optimism caveat).

All thresholds are fitted on CALIB (train is the reference). CRC-VAL is
never used to fit -- it only appears in the runner as the shifted
evaluation set.
"""
import numpy as np
from sklearn.covariance import LedoitWolf

from .drift import (column_stats, frechet_diag_from_stats, knn_density, median_bandwidth,
                    mmd_rbf)

BATCH_METRICS = ("mean_knn_density", "mean_maha", "mmd", "diag_frechet",
                 "frac_flagged")


class DriftMonitor:
    def __init__(self, batch_size=256, k=10, knn_ref_subsample=10000,
                 alert_quantile=0.99, min_votes=2, flagged_frac_alert=0.20,
                 seed=0):
        self.batch_size = batch_size
        self.k = k
        self.knn_ref_subsample = knn_ref_subsample
        self.alert_quantile = alert_quantile
        self.min_votes = min_votes
        self.flagged_frac_alert = flagged_frac_alert
        self.seed = seed

    # -- fitting ---------------------------------------------------------
    def fit(self, X_ref, X_calib, n_null_batches=200):
        """Fit detectors + thresholds on train (reference) and calib.

        X_ref: train embeddings; X_calib: calib embeddings (in-dist).
        """
        rng = np.random.default_rng(self.seed)
        self.X_ref_ = np.asarray(X_ref, dtype=np.float32)
        X_calib = np.asarray(X_calib, dtype=np.float32)
        self.ref_mean_, self.ref_var_ = column_stats(self.X_ref_)
        # KNN reference subsample (fixed seed) and its normalised copy.
        if len(self.X_ref_) > self.knn_ref_subsample:
            self.X_knn_ref_ = self.X_ref_[rng.choice(
                len(self.X_ref_), size=self.knn_ref_subsample, replace=False)]
        else:
            self.X_knn_ref_ = self.X_ref_
        # Global Gaussian on the train reference.
        Xr64 = self.X_ref_.astype(np.float64)
        self.mu_ = Xr64.mean(0)
        self.precision_ = LedoitWolf().fit(Xr64 - self.mu_).precision_
        # MMD reference subsample + bandwidth (fixed once).
        self.X_mmd_ref_ = self.X_ref_[rng.choice(
            len(self.X_ref_), size=min(512, len(self.X_ref_)), replace=False)]
        self.gamma_ = median_bandwidth(self.X_mmd_ref_, self.X_mmd_ref_,
                                       seed=self.seed)
        # Per-sample thresholds: 95th pct of the calib scores.
        cal_knn = knn_density(self.X_knn_ref_, X_calib, k=self.k,
                              ref_subsample=None)
        cal_maha = self._maha(X_calib)
        self.sample_thr_ = dict(knn_density=float(np.percentile(cal_knn, 95)),
                                maha=float(np.percentile(cal_maha, 95)))
        self.calib_sample_scores_ = dict(knn_density=cal_knn, maha=cal_maha)
        # Batch null: bootstrap batches from calib, 99th pct per metric.
        null_rows = []
        for _ in range(n_null_batches):
            idx = rng.integers(0, len(X_calib), size=self.batch_size)
            null_rows.append(self.batch_metrics(X_calib[idx]))
        self.batch_thr_ = {
            m: float(np.percentile([r[m] for r in null_rows],
                                   100 * self.alert_quantile))
            for m in BATCH_METRICS}
        self.n_null_batches_ = n_null_batches
        return self

    # -- per-sample scores ------------------------------------------------
    def _maha(self, X):
        X = np.asarray(X, dtype=np.float64) - self.mu_
        out = np.empty(len(X))
        for i in range(0, len(X), 2000):
            out[i:i + 2000] = np.einsum("ij,jk,ik->i", X[i:i + 2000],
                                        self.precision_, X[i:i + 2000])
        return out

    def sample_scores(self, X):
        """Per-sample (knn_density, maha) for an embedding matrix."""
        return dict(knn_density=knn_density(self.X_knn_ref_, X, k=self.k,
                                            ref_subsample=None),
                    maha=self._maha(X))

    # -- batch metrics / alerts -------------------------------------------
    def batch_metrics(self, X_batch):
        X_batch = np.asarray(X_batch, dtype=np.float32)
        s = self.sample_scores(X_batch)
        flagged = ((s["knn_density"] >= self.sample_thr_["knn_density"])
                   | (s["maha"] >= self.sample_thr_["maha"]))
        mmd = mmd_rbf(X_batch, self.X_mmd_ref_, gamma=self.gamma_,
                      n_sub=min(256, len(X_batch)), seed=self.seed)
        return dict(
            mean_knn_density=float(s["knn_density"].mean()),
            mean_maha=float(s["maha"].mean()),
            mmd=float(mmd["mmd"]),
            diag_frechet=float(frechet_diag_from_stats(
                self.ref_mean_, self.ref_var_, X_batch)),
            frac_flagged=float(flagged.mean()),
        )

    def alert(self, metrics):
        """Return (alert_bool, list_of_fired_rules) for one batch's metrics."""
        fired = [m for m in BATCH_METRICS
                 if metrics[m] >= self.batch_thr_[m]]
        # frac_flagged has its own rule (2x the ~9.75% no-shift union
        # expectation); it also counts as a vote through batch_thr_.
        if metrics["frac_flagged"] >= self.flagged_frac_alert \
                and "frac_flagged" not in fired:
            fired.append(f"frac_flagged>={self.flagged_frac_alert:.2f}")
        votes = len([f for f in fired if not f.startswith("frac_flagged")])
        is_alert = votes >= self.min_votes or \
            metrics["frac_flagged"] >= self.flagged_frac_alert
        return bool(is_alert), fired

    def batch_alert_rate(self, batches):
        """Fraction of batches (list of embedding matrices) that alert."""
        n_alert = 0
        rows = []
        for b in batches:
            m = self.batch_metrics(b)
            a, fired = self.alert(m)
            n_alert += int(a)
            rows.append(dict(metrics=m, alert=a, fired=fired))
        return (n_alert / len(batches) if batches else float("nan")), rows


def partition_batches(X, batch_size=256, seed=0, shuffle=True):
    """Split X into consecutive (optionally shuffled) batches of batch_size."""
    X = np.asarray(X)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X)) if shuffle else np.arange(len(X))
    return [X[idx[i:i + batch_size]]
            for i in range(0, len(X) - batch_size + 1, batch_size)]
