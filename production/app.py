"""FastAPI v3 app for PathoTrust production (improvement #10).

Embedding-mode API (input = 1024-d Phikon-v2 embedding; image upload
needs the backbone -- BLOCKED on this VM, see the report).

Endpoints:
  GET  /               web interface (static/index.html)
  GET  /samples        staged val samples; /samples/{i} adds the embedding
  GET  /features       which optional features are configured
  POST /chat           chatbot (CHAT_PASSWORD + GROQ_API_KEY)
  POST /predict_image  image -> report, through the embedder service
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
import json
import os
import time
from pathlib import Path
from typing import Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .config import DEFAULT_CONFIG
from .monitoring import (Aggregates, ClassDistributionMonitor,
                         DriftBatchAccumulator, PredictionLog,
                         ReviewRateMonitor)
from .samples import load_samples
from .security import (RateLimiter, chat_enabled, check_api_key,
                       check_chat_password)
from .service import ProductionService, ServiceError, validate_embedding

INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def require_api_key(x_api_key: str | None = Header(None)):
    check_api_key(x_api_key)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class NeighborsRequest(BaseModel):
    embedding: list[float] = Field(..., min_length=1024, max_length=1024)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=12)
    sample: int | None = Field(None, ge=1)
    embedding: list[float] | None = Field(None, min_length=1024, max_length=1024)
    image_id: str | None = Field(None, max_length=200)

_started = time.time()


class PredictRequest(BaseModel):
    embedding: list[float] = Field(..., min_length=1024, max_length=1024)
    image_id: str | None = None


class PredictBatchRequest(BaseModel):
    embeddings: list[list[float]] = Field(..., min_length=1, max_length=256)
    image_ids: list[str] | None = None


class DriftBatchRequest(BaseModel):
    embeddings: list[list[float]] = Field(..., min_length=32, max_length=1024)


def create_app(config_path=DEFAULT_CONFIG, service=None, llm=None):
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

    samples = load_samples()

    def _sample_meta(i):
        return dict(index=i, image_id=samples["image_ids"][i],
                    true_class=service.classes[int(samples["y"][i])],
                    decision=samples["decisions"][i])

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(INDEX_HTML, media_type="text/html")

    @app.get("/samples")
    def list_samples():
        return dict(samples=[_sample_meta(i)
                             for i in range(len(samples["image_ids"]))])

    @app.get("/samples/{i}")
    def get_sample(i: int):
        if not 0 <= i < len(samples["image_ids"]):
            raise HTTPException(status_code=404, detail="no such sample")
        return dict(**_sample_meta(i),
                    embedding=samples["embeddings"][i].astype(float).tolist())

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

    @app.post("/predict", dependencies=[Depends(require_api_key)])
    def predict(req: PredictRequest):
        try:
            x = validate_embedding(req.embedding)
            report = service.predict_one(x, image_id=req.image_id)
        except ServiceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        _record(report, x)
        return report

    @app.post("/predict_batch", dependencies=[Depends(require_api_key)])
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

    @app.get("/metrics", dependencies=[Depends(require_api_key)])
    def metrics():
        snap = agg.snapshot()
        snap["monitors"] = dict(class_distribution=class_mon.status(),
                                review_rate=review_mon.status(),
                                drift_batches=drift_acc.status())
        snap["model_id"] = service.model_id
        snap["log_file"] = str(cfg.log_path)
        snap["log_lines"] = len(log.read_all())
        return snap

    @app.get("/monitor", dependencies=[Depends(require_api_key)])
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

    @app.post("/drift_batch", dependencies=[Depends(require_api_key)])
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

    attempts = RateLimiter(20)
    chats = RateLimiter(10)
    images = RateLimiter(20)
    chat_log = cfg.log_path.parent / "chat.jsonl"
    index_cache = []

    @app.post("/neighbors", dependencies=[Depends(require_api_key)])
    def neighbors(req: NeighborsRequest):
        from .agent.tools import Toolbox
        try:
            x = validate_embedding(req.embedding)
        except ServiceError as exc:
            raise HTTPException(422, str(exc)) from exc
        box = Toolbox(service, samples, None, None,
                      dict(embedding=x, image_id=None))
        return box.similar_cases()

    @app.get("/features")
    def features():
        return dict(chat=chat_enabled() or llm is not None,
                    image_upload=bool(os.environ.get("EMBEDDER_URL")),
                    api_key_required=bool(os.environ.get("API_KEY")))

    def _analytics():
        snap = agg.snapshot()
        snap.pop("started_ts", None)
        snap["monitors"] = {
            name: dict(n_batches=m.n_batches, pending=m.pending)
            for name, m in (("class_distribution", class_mon),
                            ("review_rate", review_mon),
                            ("drift", drift_acc))}
        return snap

    @app.post("/chat")
    def chat(req: ChatRequest, x_chat_password: str | None = Header(None)):
        attempts.check()
        if llm is None:
            check_chat_password(x_chat_password)
        chats.check()
        if req.messages[-1].role != "user":
            raise HTTPException(422, "the last message must be from the user")
        # Imported on first use so the API alone does not pay for them.
        from .agent.graph import run_agent
        from .agent.llm import LLMError, groq_complete
        from .agent.retrieval import ReportIndex
        from .agent.tools import Toolbox
        if not index_cache:
            index_cache.append(ReportIndex())
        case = None
        try:
            if req.embedding is not None:
                case = dict(embedding=validate_embedding(req.embedding),
                            image_id=req.image_id or "uploaded case")
            elif req.sample is not None and req.sample <= len(samples["image_ids"]):
                i = req.sample - 1
                case = dict(embedding=samples["embeddings"][i].astype(float),
                            image_id=samples["image_ids"][i])
        except ServiceError as exc:
            raise HTTPException(422, str(exc)) from exc
        toolbox = Toolbox(service, samples, index_cache[0], _analytics, case)
        try:
            out = run_agent(llm or groq_complete, toolbox,
                            [m.model_dump() for m in req.messages])
        except LLMError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        chat_log.parent.mkdir(parents=True, exist_ok=True)
        with chat_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(
                ts=time.time(), question=req.messages[-1].content[:500],
                case=case["image_id"] if case else None,
                tools=[dict(tool=c["tool"], args=c["args"])
                       for c in out["tool_calls"]],
                unverified_figures=out["unverified_figures"]),
                ensure_ascii=False) + "\n")
        return out

    @app.post("/predict_image", dependencies=[Depends(require_api_key)])
    async def predict_image(request: Request):
        url = os.environ.get("EMBEDDER_URL")
        if not url:
            raise HTTPException(503, "image upload is off: set EMBEDDER_URL")
        images.check()
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(413, "image larger than 10 MB")
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                r = await client.post(
                    url.rstrip("/") + "/embed", content=bytes(data),
                    headers={"X-Embedder-Token":
                             os.environ.get("EMBEDDER_TOKEN", "")})
        except httpx.HTTPError as exc:
            raise HTTPException(502, "embedder unreachable") from exc
        if r.status_code == 422:
            raise HTTPException(422, "not a usable image")
        if r.status_code != 200:
            raise HTTPException(502, f"embedder returned {r.status_code}")
        try:
            x = validate_embedding(r.json()["embedding"])
            report = await run_in_threadpool(service.predict_one, x, "image")
        except (ServiceError, KeyError, ValueError) as exc:
            raise HTTPException(502, "embedder sent a bad embedding") from exc
        await run_in_threadpool(_record, report, x)
        return dict(report=report, embedding=x.tolist())

    app.state.service = service
    app.state.started = _started
    app.state.load_seconds = time.perf_counter() - t0
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
