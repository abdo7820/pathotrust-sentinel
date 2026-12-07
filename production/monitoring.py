"""Monitoring store for PathoTrust v3 production (improvement #10).

Components:
  PredictionLog        append-only JSONL prediction log (one line per
                       prediction: timestamp, model id, decision,
                       signals summary, conformal size, latency).
  Aggregates           in-memory running counters: totals, per-decision
                       counts, human-review rate, accepted-prediction
                       rate, latency p50/p95 (last 2,000), predicted
                       class histogram, per-sample drift flags.
  ClassDistributionMonitor  watches the predicted-class histogram in
                       batches of B=256: total-variation distance vs
                       the train label baseline; alerts at the 99th
                       percentile of the same statistic over VAL
                       batches (fitted in build_artifact.py; realised
                       val FAR and the frozen CRC-VAL alert rate are in
                       the manifest).
  ReviewRateMonitor    same construction for the human-review rate
                       per batch of 256.
  DriftBatchAccumulator  accumulates incoming embeddings until a full
                       batch of 256 is ready, then runs the #5 drift
                       monitor and records the alert.

rollup(log_path) rebuilds Aggregates from a JSONL log (restart /
audit path). Nothing here fits anything on CRC-VAL: all thresholds
come from the config/manifest (fitted on calib/val at build time).
"""
import json
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# JSONL prediction log
# --------------------------------------------------------------------------
class PredictionLog:
    """Append-only JSONL log. Each line is one prediction."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, report, drift_flagged=None):
        entry = dict(
            ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            model_id=report["model_id"],
            image_id=report.get("image_id"),
            predicted_class=report["predicted_class"],
            predicted_class_idx=report["predicted_class_idx"],
            decision=report["decision"],
            human_review=bool(report["human_review"]),
            calibrated_confidence=report["calibrated_confidence"],
            conformal_size=report["conformal"]["size"],
            latency_ms_total=report["latency_ms"]["total_ms"],
            drift_flagged=(None if drift_flagged is None
                           else bool(drift_flagged)))
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def read_all(self):
        if not self.path.exists():
            return []
        rows = []
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows


# --------------------------------------------------------------------------
# In-memory aggregates
# --------------------------------------------------------------------------
class Aggregates:
    """Running counters updated per prediction; snapshot() is /metrics."""

    def __init__(self, classes):
        self.classes = list(classes)
        self.n = 0
        self.decision_counts = Counter()
        self.review_n = 0
        self.latencies = deque(maxlen=2000)
        self.class_hist = Counter()
        self.drift_flagged_n = 0
        self.drift_flagged_known = 0
        self.conformal_sizes = Counter()
        self.started_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    def update(self, report, drift_flagged=None):
        self.n += 1
        self.decision_counts[report["decision"]] += 1
        self.review_n += int(bool(report["human_review"]))
        self.latencies.append(float(report["latency_ms"]["total_ms"]))
        self.class_hist[report["predicted_class"]] += 1
        self.conformal_sizes[int(report["conformal"]["size"])] += 1
        if drift_flagged is not None:
            self.drift_flagged_known += 1
            self.drift_flagged_n += int(bool(drift_flagged))

    def snapshot(self):
        lat = np.array(sorted(self.latencies)) if self.latencies else np.array([])
        return dict(
            n_predictions=self.n,
            started_ts=self.started_ts,
            per_decision_counts={c: int(self.decision_counts.get(c, 0))
                                 for c in ("Reliable Prediction",
                                           "Uncertain Prediction",
                                           "OOD Detection",
                                           "Human Review Required")},
            human_review_rate=(self.review_n / self.n if self.n else 0.0),
            accepted_prediction_rate=(
                self.decision_counts.get("Reliable Prediction", 0) / self.n
                if self.n else 0.0),
            latency_ms=dict(
                p50=float(np.percentile(lat, 50)) if len(lat) else None,
                p95=float(np.percentile(lat, 95)) if len(lat) else None,
                n=len(lat)),
            class_histogram={c: int(self.class_hist.get(c, 0))
                             for c in self.classes},
            drift_flagged_rate=(
                self.drift_flagged_n / self.drift_flagged_known
                if self.drift_flagged_known else None),
            drift_flagged_known=self.drift_flagged_known,
            conformal_size_counts={str(k): int(v)
                                   for k, v in self.conformal_sizes.items()})


def rollup(log_path, classes):
    """Rebuild Aggregates from a JSONL log (restart / audit path)."""
    agg = Aggregates(classes)
    log = PredictionLog(log_path)
    for row in log.read_all():
        agg.n += 1
        agg.decision_counts[row["decision"]] += 1
        agg.review_n += int(row["human_review"])
        agg.latencies.append(float(row["latency_ms_total"]))
        agg.class_hist[row["predicted_class"]] += 1
        agg.conformal_sizes[int(row["conformal_size"])] += 1
        if row.get("drift_flagged") is not None:
            agg.drift_flagged_known += 1
            agg.drift_flagged_n += int(row["drift_flagged"])
    return agg


# --------------------------------------------------------------------------
# Batch monitors (thresholds fitted at build time, pinned in config)
# --------------------------------------------------------------------------
class _BatchMonitor:
    """Base: accumulate items into batches of B; score each full batch."""

    def __init__(self, batch_size, threshold, name):
        self.batch_size = int(batch_size)
        self.threshold = float(threshold)
        self.name = name
        self._buf = []
        self.history = []          # list of dicts: {statistic, threshold, alert}
        self.n_alerts = 0
        self.n_batches = 0

    def _statistic(self, batch):
        raise NotImplementedError

    def update(self, item):
        """Feed one item; returns the batch result dict when a batch
        completes, else None."""
        self._buf.append(item)
        if len(self._buf) < self.batch_size:
            return None
        batch, self._buf = self._buf, []
        stat = self._statistic(batch)
        alert = bool(stat >= self.threshold)
        self.n_batches += 1
        self.n_alerts += int(alert)
        row = dict(batch=self.n_batches, statistic=float(stat),
                   threshold=self.threshold, alert=alert)
        self.history.append(row)
        return row

    @property
    def pending(self):
        return len(self._buf)

    def status(self):
        return dict(name=self.name, batch_size=self.batch_size,
                    threshold=self.threshold, n_batches=self.n_batches,
                    n_alerts=self.n_alerts, pending=self.pending,
                    last=(self.history[-1] if self.history else None))


class ClassDistributionMonitor(_BatchMonitor):
    """Total-variation distance between the batch's predicted-class
    histogram and the train label baseline. Alert at the val-p99
    threshold (fitted at build time)."""

    def __init__(self, baseline, batch_size, threshold):
        super().__init__(batch_size, threshold, "class_distribution")
        self.baseline = np.asarray(baseline, dtype=np.float64)

    def _statistic(self, batch):
        counts = np.bincount(np.asarray(batch, dtype=int), minlength=9)
        p = counts / max(len(batch), 1)
        return 0.5 * float(np.abs(p - self.baseline).sum())


class ReviewRateMonitor(_BatchMonitor):
    """Human-review rate per batch of B. Alert at the val-p99 threshold
    (fitted at build time)."""

    def __init__(self, batch_size, threshold):
        super().__init__(batch_size, threshold, "review_rate")

    def _statistic(self, batch):
        return float(np.mean(np.asarray(batch, dtype=float)))


# --------------------------------------------------------------------------
# Drift batch accumulator
# --------------------------------------------------------------------------
class DriftBatchAccumulator:
    """Accumulates embeddings until a full batch is ready, then runs
    the service's drift_batch() and records the outcome."""

    def __init__(self, service, batch_size=256):
        self.service = service
        self.batch_size = int(batch_size)
        self._buf = []
        self.history = []
        self.n_alerts = 0
        self.n_batches = 0

    def update(self, embedding):
        """Feed one embedding; returns the drift result when a batch
        completes, else None."""
        self._buf.append(np.asarray(embedding, dtype=np.float32))
        if len(self._buf) < self.batch_size:
            return None
        X = np.stack(self._buf)
        self._buf = []
        res = self.service.drift_batch(X)
        self.n_batches += 1
        self.n_alerts += int(res["alert"])
        row = dict(batch=self.n_batches, alert=bool(res["alert"]),
                   fired=list(res["fired"]), metrics=res["metrics"])
        self.history.append(row)
        return row

    @property
    def pending(self):
        return len(self._buf)

    def status(self):
        return dict(batch_size=self.batch_size, n_batches=self.n_batches,
                    n_alerts=self.n_alerts, pending=self.pending,
                    last=(self.history[-1] if self.history else None))
