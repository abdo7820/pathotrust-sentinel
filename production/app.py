"""FastAPI v3 app for PathoTrust production (improvement #10).

Embedding-mode API (input = 1024-d Phikon-v2 embedding; image upload
needs the backbone -- BLOCKED on this VM, see the report).

Endpoints:
  GET  /               the React web interface (frontend/dist, built by
                       Vite — see frontend/README.md; CI and Docker build
                       it, never commit a prebuilt dist/)
  GET  /analyze        the Test page — same React shell (SPA fallback),
                       so a direct visit or refresh loads the app
  GET  /samples        staged val samples; /samples/{i} adds the embedding
  GET  /features       which optional features are configured
  POST /chat           chatbot (CHAT_PASSWORD + GROQ_API_KEY)
  POST /predict_image  image -> report, through the embedder service
  POST /explain_image  image -> report + occlusion heatmap (4x4 gray-patch
                       occlusion through the embedder service)
  POST /explain_jobs   start an async explain job (same result as
                       /explain_image); GET /explain_jobs/{id} polls it.
                       Use the jobs on slow embedders: a 17-call
                       occlusion run takes minutes and a synchronous
                       request drops the connection.
  GET  /static/...     legacy static assets: the pre-React 3D dashboard
                       (dashboard-3d.html) + three.js (kept for the
                       "Open full screen" link; the React UI does not
                       depend on them)
  GET  /data/...       the React app's static data (CRC-VAL snapshot
                       for the 3D embedding cloud), served from dist/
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
import asyncio
import io
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image as PILImage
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

# React frontend build output (Vite). Built by CI and Docker from
# frontend/ — never commit a prebuilt dist/; the app fails loudly at
# startup when it is missing so a broken frontend build can never
# silently serve the old static page.
FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096
HEATMAP_GRID = 4
HEATMAP_FILL = (128, 128, 128)
# Below this max calibrated-probability drop the occlusion signal is
# numerical dust (saturated softmax: the v3 explainability finding),
# so the heatmap falls back to the embedding-shift signal.
HEATMAP_PROB_DROP_FLOOR = 1e-4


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


async def _read_image_body(request: Request) -> bytes:
    """Read raw request bytes with the shared 10 MB limit."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "image larger than 10 MB")
    return bytes(data)


async def _embed_bytes(url: str, data: bytes):
    """POST raw image bytes to the embedder /embed.

    Returns the validated (1024,) embedding array. Error mapping:
    502 when the embedder is unreachable or answers non-200, 422 when
    it rejects the image, 502 when it sends a bad embedding.
    """
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(
                url.rstrip("/") + "/embed", content=data,
                headers={"X-Embedder-Token":
                         os.environ.get("EMBEDDER_TOKEN", "")})
    except httpx.HTTPError as exc:
        raise HTTPException(502, "embedder unreachable") from exc
    if r.status_code == 422:
        raise HTTPException(422, "not a usable image")
    if r.status_code != 200:
        raise HTTPException(502, f"embedder returned {r.status_code}")
    try:
        return validate_embedding(r.json()["embedding"])
    except (ServiceError, KeyError, ValueError) as exc:
        raise HTTPException(502, "embedder sent a bad embedding") from exc


def _open_tile_image(data: bytes):
    """Decode uploaded bytes to an RGB PIL image (422 if unusable)."""
    try:
        img = PILImage.open(io.BytesIO(data))
        if img.width * img.height > MAX_IMAGE_PIXELS:
            raise ValueError("image has too many pixels")
        img.load()
        return img.convert("RGB")
    except Exception as exc:  # noqa: BLE001 - any decode failure is a 422
        raise HTTPException(422, "not a usable image") from exc


def _masked_variants(img, grid: int = HEATMAP_GRID):
    """Gray-patch occlusion variants on a grid over the 224x224 tile.

    Returns a list of ((row, col), png_bytes). The model sees the
    224x224 resize, so masking happens on that resize; the grid is
    relative, so the UI can overlay it on the image at any size.
    """
    tile = img.resize((224, 224), PILImage.LANCZOS)
    cell = 224 // grid
    variants = []
    for r in range(grid):
        for c in range(grid):
            m = tile.copy()
            px = m.load()
            for y in range(r * cell, (r + 1) * cell):
                for x in range(c * cell, (c + 1) * cell):
                    px[x, y] = HEATMAP_FILL
            buf = io.BytesIO()
            m.save(buf, format="PNG")
            variants.append(((r, c), buf.getvalue()))
    return variants


def _heatmap_values(base_emb, masked, base_prob, grid: int = HEATMAP_GRID):
    """Occlusion importance per grid cell, normalised to [0, 1].

    ``masked`` is a list of ((row, col), embedding-or-None,
    prob-or-None) for the predicted class. Primary signal is the drop
    in the predicted class's calibrated probability (the spec). When
    the largest drop is below HEATMAP_PROB_DROP_FLOOR the softmax is
    saturated and the drops are numerical dust (the v3 explainability
    finding), so the map falls back to the embedding shift
    (1 - cosine to the base embedding), which is always defined.
    Returns (values, prob_drops, method). Failed cells get 0.
    """
    prob_drops = np.zeros((grid, grid))
    shifts = np.zeros((grid, grid))
    base_n = base_emb / (np.linalg.norm(base_emb) or 1.0)
    for (r, c), emb, prob in masked:
        if emb is None or prob is None:
            continue
        prob_drops[r, c] = max(0.0, base_prob - prob)
        shifts[r, c] = max(0.0, 1.0 - float(
            emb / (np.linalg.norm(emb) or 1.0) @ base_n))
    if prob_drops.max() >= HEATMAP_PROB_DROP_FLOOR:
        method = "prob_drop"
        mx = prob_drops.max()
        values = prob_drops / mx if mx > 0 else prob_drops
    else:
        method = "embedding_shift"
        mx = shifts.max()
        values = shifts / mx if mx > 0 else shifts
    return (np.round(values, 4).tolist(),
            np.round(prob_drops, 6).tolist(), method)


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

    # Public static assets (UI + 3D monitoring dashboard). The API-key
    # gate still applies to every /predict*, /metrics, /monitor and
    # /neighbors route; only the static files are unauthenticated, as
    # the web interface itself already is at GET /.
    app.mount("/static",
              StaticFiles(directory=Path(__file__).resolve().parent
                          / "static"),
              name="static")

    samples = load_samples()

    def _sample_meta(i):
        return dict(index=i, image_id=samples["image_ids"][i],
                    true_class=service.classes[int(samples["y"][i])],
                    decision=samples["decisions"][i])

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
                      dict(embedding=x, image_id=None, source="upload"))
        return box.similar_cases()

    @app.get("/features")
    def features():
        return dict(chat=chat_enabled() or llm is not None,
                    chat_password_required=bool(
                        os.environ.get("CHAT_PASSWORD")),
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
                            image_id=req.image_id or "uploaded case",
                            source="upload")
            elif req.sample is not None and req.sample <= len(samples["image_ids"]):
                i = req.sample - 1
                case = dict(embedding=samples["embeddings"][i].astype(float),
                            image_id=samples["image_ids"][i],
                            source="sample")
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
        data = await _read_image_body(request)
        x = await _embed_bytes(url, data)
        report = await run_in_threadpool(service.predict_one, x, "image")
        await run_in_threadpool(_record, report, x)
        return dict(report=report, embedding=x.tolist())

    async def _explain_pipeline(url, data, img, on_mask_done=None):
        """Shared explain pipeline for /explain_image and the async jobs.

        Returns dict(report, embedding, heatmap). on_mask_done(done,
        total) is called after each masked variant is embedded.
        """
        x = await _embed_bytes(url, data)
        report = await run_in_threadpool(service.predict_one, x, "image")
        await run_in_threadpool(_record, report, x)
        pred_class = report["predicted_class"]
        base_prob = float(report["probabilities"][pred_class])
        variants = _masked_variants(img, HEATMAP_GRID)
        sem = asyncio.Semaphore(4)
        done = {"n": 0}

        async def _embed_one(variant):
            (r, c), png = variant
            async with sem:
                try:
                    emb = await _embed_bytes(url, png)
                except HTTPException:
                    emb = None
                done["n"] += 1
                if on_mask_done is not None:
                    on_mask_done(done["n"], len(variants))
                return (r, c), emb

        embedded = await asyncio.gather(
            *[_embed_one(v) for v in variants])
        failed = sum(1 for _, emb in embedded if emb is None)
        if failed > len(variants) // 4:
            raise HTTPException(
                502, f"embedder failed on {failed}/{len(variants)} "
                     "masked images")
        ok = [(rc, emb) for rc, emb in embedded if emb is not None]
        probs = {}
        if ok:
            reps = await run_in_threadpool(
                service.predict_batch,
                [emb.tolist() for _, emb in ok])
            for (rc, _), rep in zip(ok, reps):
                probs[rc] = float(rep["probabilities"][pred_class])
        masked = [((r, c), emb, probs.get((r, c)))
                  for (r, c), emb in embedded]
        values, prob_drops, method = _heatmap_values(
            x, masked, base_prob, HEATMAP_GRID)
        return dict(report=report, embedding=x.tolist(),
                    heatmap=dict(grid=HEATMAP_GRID, method=method,
                                 values=values, prob_drops=prob_drops,
                                 base_prob=base_prob,
                                 predicted_class=pred_class,
                                 cells_failed=failed,
                                 partial=failed > 0))

    # Async explain jobs: the live embedder needs ~15 s per image, so a
    # 17-call occlusion run takes minutes and a synchronous request
    # drops the connection. POST /explain_jobs starts the job and
    # returns immediately with a job id; GET /explain_jobs/{id} polls
    # its progress and result. The synchronous /explain_image stays for
    # local/fast use. The worker runs in a daemon thread with its own
    # event loop (asyncio.run), not as a task on the request loop: a
    # task created with asyncio.create_task inside a request never runs
    # under some servers / test clients, while a thread is
    # loop-independent. Job-store updates are single dict operations,
    # atomic under the GIL.
    EXPLAIN_JOB_TIMEOUT_S = 600
    EXPLAIN_JOB_MAX = 20
    explain_jobs = {}

    async def _run_explain_job(job_id, url, data, img):
        job = explain_jobs[job_id]

        def _progress(done, total):
            job["progress"] = dict(done=done, total=total)

        try:
            result = await asyncio.wait_for(
                _explain_pipeline(url, data, img, _progress),
                timeout=EXPLAIN_JOB_TIMEOUT_S)
            job.update(status="done", result=result)
        except asyncio.TimeoutError:
            job.update(status="failed",
                       error="explanation timed out after "
                             f"{EXPLAIN_JOB_TIMEOUT_S}s")
        except HTTPException as exc:
            job.update(status="failed", error=str(exc.detail))
        except Exception as exc:  # noqa: BLE001 - a job must never hang
            job.update(status="failed", error=str(exc))

    def _run_explain_job_thread(job_id, url, data, img):
        asyncio.run(_run_explain_job(job_id, url, data, img))

    @app.post("/explain_jobs", dependencies=[Depends(require_api_key)],
              status_code=202)
    async def create_explain_job(request: Request):
        url = os.environ.get("EMBEDDER_URL")
        if not url:
            raise HTTPException(503, "image upload is off: set EMBEDDER_URL")
        images.check()
        data = await _read_image_body(request)
        img = _open_tile_image(data)
        job_id = uuid.uuid4().hex[:16]
        explain_jobs[job_id] = dict(
            job_id=job_id, status="running",
            progress=dict(done=0, total=HEATMAP_GRID * HEATMAP_GRID),
            result=None, error=None, created=time.time())
        if len(explain_jobs) > EXPLAIN_JOB_MAX:
            finished = [k for k, j in explain_jobs.items()
                        if j["status"] in ("done", "failed")]
            finished.sort(key=lambda k: explain_jobs[k]["created"])
            for k in finished[:len(explain_jobs) - EXPLAIN_JOB_MAX]:
                del explain_jobs[k]
        thread = threading.Thread(
            target=_run_explain_job_thread,
            args=(job_id, url, data, img), daemon=True)
        thread.start()
        return dict(job_id=job_id, status="running",
                    progress=explain_jobs[job_id]["progress"])

    @app.get("/explain_jobs/{job_id}",
             dependencies=[Depends(require_api_key)])
    def get_explain_job(job_id: str):
        job = explain_jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such explain job")
        return dict(job_id=job["job_id"], status=job["status"],
                    progress=job["progress"], result=job["result"],
                    error=job["error"])

    @app.post("/explain_image", dependencies=[Depends(require_api_key)])
    async def explain_image(request: Request):
        """Image -> report + occlusion heatmap (synchronous).

        Same input contract and error mapping as /predict_image, plus a
        4x4 gray-patch occlusion map over the tile: each cell is masked
        in turn, re-embedded through the embedder service, and re-scored
        by the trust service. The heatmap marks which regions drive the
        prediction (see _heatmap_values for the importance signal and
        its saturated-softmax fallback). The base case is recorded once,
        like /predict_image; masked variants are not recorded. Prefer
        the async /explain_jobs on slow embedders: this call blocks
        until all 17 embeddings return.
        """
        url = os.environ.get("EMBEDDER_URL")
        if not url:
            raise HTTPException(503, "image upload is off: set EMBEDDER_URL")
        images.check()
        data = await _read_image_body(request)
        img = _open_tile_image(data)
        return await _explain_pipeline(url, data, img)

    # SPA route: the Test page (/analyze) serves the same built
    # React shell, so a direct visit or refresh loads the app
    # instead of a 404. Registered before the static mount (which
    # would 404 on /analyze); every API route above takes
    # precedence, and /assets + /data keep being served by the
    # mount below. Both spellings are registered so /analyze/
    # does not depend on the redirect-slashes behaviour.
    @app.get("/analyze")
    @app.get("/analyze/")
    def spa_analyze():
        return FileResponse(FRONTEND_DIST / "index.html")

    # React frontend (Vite build) at / — mounted LAST so every API
    # route above takes precedence. StaticFiles(html=True) serves
    # dist/index.html at the root and the built assets + data under
    # their paths (/assets/..., /data/...). The build runs in CI and
    # Docker; a missing dist/ is a loud startup failure, not a silent
    # fallback to the old static page.
    if not FRONTEND_DIST.is_dir():
        raise RuntimeError(
            "frontend/dist is missing — run `npm run build` in frontend/ "
            "(CI and Docker build it automatically)")
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True),
              name="frontend")

    app.state.service = service
    app.state.started = _started
    app.state.load_seconds = time.perf_counter() - t0
    return app


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="127.0.0.1", port=8000)
