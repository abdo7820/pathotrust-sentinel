"""Monitoring tests: JSONL log + rollup, batch monitors vs manifest.

The class-distribution and review-rate monitors are checked against
the manifest's fitted thresholds and frozen alert rates, recomputed
from the STORED #2 predictions (signals.npz) -- the same inputs the
build used, so the rates must reproduce exactly.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from production.monitoring import (Aggregates, ClassDistributionMonitor,
                                   PredictionLog, ReviewRateMonitor, rollup)
from shift_detection.monitoring import partition_batches
from trust_engine_v3 import thresholds as T

ROOT = Path(__file__).resolve().parent.parent.parent
PROD = ROOT / "production"
MANIFEST = json.loads((PROD / "artifacts" / "manifest.json").read_text())


def _stored_preds(split):
    d = np.load(ROOT / "trust_engine_v3" / "results" / "signals.npz",
                allow_pickle=True)
    keys = ("conf", "entropy", "margin", "mi", "knn", "maha", "energy", "pred")
    sig = {k: d[f"{split}_{k}"] for k in keys}
    thr = MANIFEST["thresholds"]
    cats, _, _ = T.decide(sig, thr)
    return sig["pred"], cats


def _fake_report(decision="Reliable Prediction", pred_class="TUM",
                 pred_idx=8, review=False):
    return dict(model_id="test", image_id=None, predicted_class=pred_class,
                predicted_class_idx=pred_idx, decision=decision,
                human_review=review, calibrated_confidence=0.99,
                conformal=dict(size=1),
                latency_ms=dict(total_ms=7.0))


def test_log_append_read_rollup(tmp_path):
    log = PredictionLog(tmp_path / "predictions.jsonl")
    for dec, rev in (("Reliable Prediction", False),
                     ("OOD Detection", True),
                     ("Human Review Required", True)):
        log.append(_fake_report(decision=dec, review=rev))
    rows = log.read_all()
    assert len(rows) == 3
    assert rows[0]["decision"] == "Reliable Prediction"
    assert rows[0]["model_id"] == "test"
    agg = rollup(tmp_path / "predictions.jsonl",
                 ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR",
                  "TUM"])
    snap = agg.snapshot()
    assert snap["n_predictions"] == 3
    assert snap["human_review_rate"] == pytest.approx(2 / 3)
    assert snap["accepted_prediction_rate"] == pytest.approx(1 / 3)
    assert snap["per_decision_counts"]["OOD Detection"] == 1
    assert snap["latency_ms"]["p50"] == pytest.approx(7.0)


def test_aggregates_snapshot_empty():
    agg = Aggregates(["ADI", "TUM"])
    snap = agg.snapshot()
    assert snap["n_predictions"] == 0
    assert snap["human_review_rate"] == 0.0
    assert snap["latency_ms"]["p50"] is None


def test_class_distribution_monitor_reproduces_manifest():
    cfg = MANIFEST["class_distribution_monitor"]
    baseline = np.array(cfg["baseline"])
    mon = ClassDistributionMonitor(baseline, batch_size=cfg["batch_size"],
                                   threshold=cfg["threshold"])
    pred_va, _ = _stored_preds("val")
    # Feed in the SAME shuffled order the build used (seed 1): the
    # stored predictions are in shard order (class-grouped), so feeding
    # them sequentially would make every batch single-class and alert.
    shuffled_va = np.concatenate(partition_batches(pred_va, 256, seed=1))
    for x in shuffled_va:
        mon.update(int(x))
    assert mon.n_batches == len(partition_batches(pred_va, 256, seed=1))
    val_far = mon.n_alerts / mon.n_batches
    assert val_far == pytest.approx(cfg["val_alert_rate"])
    mon_cv = ClassDistributionMonitor(baseline, batch_size=cfg["batch_size"],
                                      threshold=cfg["threshold"])
    pred_cv, _ = _stored_preds("crcval")
    shuffled_cv = np.concatenate(partition_batches(pred_cv, 256, seed=2))
    for x in shuffled_cv:
        mon_cv.update(int(x))
    crc_far = mon_cv.n_alerts / mon_cv.n_batches
    assert crc_far == pytest.approx(cfg["crcval_alert_rate"])
    assert crc_far > val_far  # shifted distribution alerts far more often


def test_review_rate_monitor_reproduces_manifest():
    cfg = MANIFEST["review_rate_monitor"]
    _, cats_va = _stored_preds("val")
    mon = ReviewRateMonitor(batch_size=cfg["batch_size"],
                            threshold=cfg["threshold"])
    # Same shuffled order as the build (seed 1 for val, seed 2 for
    # crcval); sequential feeding would cluster the STR/MUS errors.
    rev_va = np.array([int(c != T.RELIABLE) for c in cats_va])
    for x in np.concatenate(partition_batches(rev_va, 256, seed=1)):
        mon.update(int(x))
    assert mon.n_alerts / mon.n_batches == pytest.approx(cfg["val_alert_rate"])
    _, cats_cv = _stored_preds("crcval")
    mon_cv = ReviewRateMonitor(batch_size=cfg["batch_size"],
                               threshold=cfg["threshold"])
    rev_cv = np.array([int(c != T.RELIABLE) for c in cats_cv])
    for x in np.concatenate(partition_batches(rev_cv, 256, seed=2)):
        mon_cv.update(int(x))
    assert mon_cv.n_alerts / mon_cv.n_batches == pytest.approx(
        cfg["crcval_alert_rate"])
    assert mon_cv.n_alerts / mon_cv.n_batches > mon.n_alerts / mon.n_batches


def test_batch_monitor_pending_and_status():
    mon = ReviewRateMonitor(batch_size=4, threshold=0.5)
    assert mon.update(1) is None
    assert mon.pending == 1
    assert mon.update(0) is None
    assert mon.update(0) is None
    row = mon.update(1)
    assert row is not None and row["statistic"] == pytest.approx(0.5)
    assert row["alert"] is True
    assert mon.status()["n_batches"] == 1
