"""FastAPI v3 app for PathoTrust production (improvement #10).

Embedding-mode API (input = 1024-d Phikon-v2 embedding; image upload
needs the backbone -- BLOCKED on this VM, see the report).

Endpoints:
  GET  /health         liveness + model id + load time
  GET  /version        full artifact manifest (pinned versions)
  POST /predict        one embedding -> full v3 report
  POST /predict_batch  up to 256 embeddings -> list of reports
  GET  /metrics        running rates, per-decision counts, latency
                       p50/p95, drift-alert status, class histogram
  GET  /monitor        class-distribution / review-rate / drift batch
                       monitor status + recent batch history
  POST /drift_batch    run the #5 drift monitor on a supplied batch
                       (thresholds fitted at B=256; other sizes are
                       reported with their size)

Every prediction is appended to the JSONL log and feeds the in-memory
aggregates and the batch monitors. No live server is claimed unless
one is actually running:
  venv/bin/python -m production.app   (uvicorn on 127.0.0.1:8000)
or: venv/bin/uvicorn production.app:create_app --factory
"""
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import DEFAULT_CONFIG
from .monitoring import (Aggregates, ClassDistributionMonitor,
                         DriftBatchAccumulator, PredictionLog,
                         ReviewRateMonitor)
from .service import ProductionService, ServiceError, validate_embedding

_started = time.time()


class PredictRequest(BaseModel):
    embedding: list[float] = Field(..., min_length=1024, max_length=1024)
    image_id: str | None = None


class PredictBatchRequest(BaseModel):
    embeddings: list[list[float]] = Field(..., min_length=1, max_length=256)
    image_ids: list[str] | None = None


class DriftBatchRequest(BaseModel):
    embeddings: list[list[float]] = Field(..., min_length=32, max_length=1024)


def create_app(config_path=DEFAULT_CONFIG, service=None):
    """Build the FastAPI app. Pass a pre-loaded ProductionService to
    share one artifact load (tests); otherwise one is loaded here."""
    t0 = time.perf_counter()
    if service is None:
        service = ProductionService(config_path)
    cfg = service.config
    log = PredictionLog(cfg.log_path)
    agg = Aggregates(service.classes)
    # Resume aggregates from the existing log (restart-safe).
    if cfg.log_path.exists():
        from .monitoring import rollup
        agg = rollup(cfg.log_path, service.classes)
    class_mon = ClassDistributionMonitor(
        service.class_baseline,
        batch_size=int(cfg.class_distribution_monitor["batch_size"]),
        threshold=float(cfg.class_distribution_monitor["threshold"]))
    review_mon = ReviewRateMonitor(
        batch_size=int(cfg.review_rate_monitor["batch_size"]),
        threshold=float(cfg.review_rate_monitor["threshold"]))
    drift_acc = DriftBatchAccumulator(
        service, batch_size=int(cfg.drift_monitor["batch_size"]))

    app = FastAPI(title="PathoTrust v3 (embedding-mode)",
                  version=cfg.model_id)

    @app.get("/health")
    def health():
        return dict(status="ok", model_id=service.model_id,
                    artifact_loaded=True,
                    load_seconds=round(service.load_seconds, 2),
                    nn_search_mode=service.nn_mode,
                    uptime_seconds=round(time.time() - _started, 1))

    @app.get("/version")
    def version():
        return service.config.manifest

    def _record(report, embedding):
        try:
            flags = service.sample_drift_flags(
                __import__("numpy").asarray(embedding, dtype=float)[None])
            drift_flagged = bool(flags["flagged"][0])
        except Exception:
            drift_flagged = None
        log.append(report, drift_flagged=drift_flagged)
        agg.update(report, drift_flagged=drift_flagged)
        class_mon.update(report["predicted_class_idx"])
        review_mon.update(int(report["human_review"]))
        drift_acc.update(embedding)

    @app.post("/predict")
    def predict(req: PredictRequest):
        try:
            x = validate_embedding(req.embedding)
            report = service.predict_one(x, image_id=req.image_id)
        except ServiceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        _record(report, x)
        return report

    @app.post("/predict_batch")
    def predict_batch(req: PredictBatchRequest):
        if req.image_ids is not None and len(req.image_ids) != len(req.embeddings):
            raise HTTPException(
                status_code=422,
                detail="image_ids length must match embeddings length")
        try:
            reports = service.predict_batch(req.embeddings,
                                            image_ids=req.image_ids)
        except ServiceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        for rep, emb in zip(reports, req.embeddings):
            _record(rep, emb)
        return dict(n=len(reports), reports=reports)

    @app.get("/metrics")
    def metrics():
        snap = agg.snapshot()
        snap["monitors"] = dict(class_distribution=class_mon.status(),
                                review_rate=review_mon.status(),
                                drift_batches=drift_acc.status())
        snap["model_id"] = service.model_id
        snap["log_file"] = str(cfg.log_path)
        snap["log_lines"] = len(log.read_all())
        return snap

    @app.get("/monitor")
    def monitor():
        return dict(
            model_id=service.model_id,
            class_distribution=dict(
                **class_mon.status(),
                baseline={c: float(v) for c, v in
                          zip(service.classes, service.class_baseline)},
                recent_history=class_mon.history[-20:]),
            review_rate=dict(**review_mon.status(),
                             recent_history=review_mon.history[-20:]),
            drift_batches=dict(**drift_acc.status(),
                               recent_history=drift_acc.history[-20:]),
            note=("Batch thresholds fitted on val batches (B=256) at the "
                  "99th percentile; CRC-VAL alert rates in the manifest "
                  "are frozen reporting only."))

    @app.post("/drift_batch")
    def drift_batch(req: DriftBatchRequest):
        import numpy as np
        X = np.asarray(req.embeddings, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != 1024 or not np.isfinite(X).all():
            raise HTTPException(
                status_code=422,
                detail="embeddings must be (N, 1024) finite floats")
        res = service.drift_batch(X)
        res["batch_size"] = len(X)
        res["thresholds_fitted_at_batch_size"] = int(
            cfg.drift_monitor["batch_size"])
        return res

    app.state.service = service
    app.state.started = _started
    app.state.load_seconds = time.perf_counter() - t0
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
