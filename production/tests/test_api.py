"""FastAPI tests via TestClient (no live server needed)."""
import numpy as np

from production.samples import load_samples


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["artifact_loaded"] is True
    assert body["nn_search_mode"] in ("exact", "hnsw")


def test_version(client, service):
    r = client.get("/version")
    assert r.status_code == 200
    body = r.json()
    assert body["model_id"] == service.model_id
    assert body["temperature"] == service.temperature
    assert body["thresholds"]["knn"] == service.thr["knn"]
    assert body["conformal"]["qhat"] == service.config.conformal["qhat"]


def test_predict_roundtrip(client, service):
    s = load_samples()
    x = s["embeddings"][0].astype(float).tolist()
    before = client.get("/metrics").json()["n_predictions"]
    r = client.post("/predict", json={"embedding": x,
                                      "image_id": s["image_ids"][0]})
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] in service.classes
    assert body["decision"] == s["decisions"][0]
    assert body["predicted_class"] in body["conformal"]["set"]
    after = client.get("/metrics").json()
    assert after["n_predictions"] == before + 1
    assert after["per_decision_counts"][body["decision"]] >= 1


def test_predict_bad_embedding(client):
    r = client.post("/predict", json={"embedding": [0.0] * 1023})
    assert r.status_code == 422
    # non-numeric values are rejected by request validation (NaN cannot
    # even be sent as JSON -- httpx refuses it client-side -- so the
    # service-level NaN check is covered in test_service.py instead)
    r = client.post("/predict", json={"embedding": ["x"] * 1024})
    assert r.status_code == 422


def test_predict_batch(client, service):
    s = load_samples()
    X = s["embeddings"][:4].astype(float).tolist()
    r = client.post("/predict_batch",
                    json={"embeddings": X,
                          "image_ids": s["image_ids"][:4]})
    assert r.status_code == 200
    body = r.json()
    assert body["n"] == 4
    assert [rep["decision"] for rep in body["reports"]] == \
        list(s["decisions"][:4])


def test_predict_batch_too_large(client):
    r = client.post("/predict_batch",
                    json={"embeddings": [[0.0] * 1024] * 257})
    assert r.status_code == 422


def test_metrics_shape(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    body = r.json()
    for k in ("n_predictions", "per_decision_counts", "human_review_rate",
              "accepted_prediction_rate", "latency_ms", "class_histogram",
              "monitors", "model_id"):
        assert k in body
    assert set(body["per_decision_counts"]) == {
        "Reliable Prediction", "Uncertain Prediction", "OOD Detection",
        "Human Review Required"}
    assert set(body["monitors"]) == {"class_distribution", "review_rate",
                                     "drift_batches"}


def test_monitor_endpoint(client):
    r = client.get("/monitor")
    assert r.status_code == 200
    body = r.json()
    assert "baseline" in body["class_distribution"]
    assert len(body["class_distribution"]["baseline"]) == 9
    assert abs(sum(body["class_distribution"]["baseline"].values()) - 1.0) < 1e-9


def test_drift_batch_endpoint_crcval_alerts(client):
    from trust_engine_v3.data import load_shards
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent.parent
    Xc, _, _ = load_shards(root / "data" / "embeddings" / "phikon2" / "crcval")
    rng = np.random.default_rng(2)
    batch = Xc[rng.permutation(len(Xc))[:256]].astype(float).tolist()
    r = client.post("/drift_batch", json={"embeddings": batch})
    assert r.status_code == 200
    body = r.json()
    assert body["batch_size"] == 256
    assert body["alert"] is True  # #5: 28/28 CRC-VAL batches alert
    assert set(body["metrics"]) == {"mean_knn_density", "mean_maha", "mmd",
                                    "diag_frechet", "frac_flagged"}


def test_web_ui_and_samples(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "PathoTrust Sentinel" in page.text
    listed = client.get("/samples").json()["samples"]
    assert listed
    one = client.get("/samples/0").json()
    assert len(one["embedding"]) == 1024
    assert client.get(f"/samples/{len(listed)}").status_code == 404


def _tiny_png():
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (200, 120, 140)).save(buf, format="PNG")
    return buf.getvalue()


def test_explain_image_no_embedder_503(client, monkeypatch):
    monkeypatch.delenv("EMBEDDER_URL", raising=False)
    r = client.post("/explain_image", content=_tiny_png())
    assert r.status_code == 503


def test_explain_image_bad_image_422(client, monkeypatch):
    monkeypatch.setenv("EMBEDDER_URL", "http://127.0.0.1:9")
    r = client.post("/explain_image", content=b"not an image at all")
    assert r.status_code == 422


def test_explain_image_returns_grid(client, monkeypatch, service):
    import production.app as app_mod
    from production.samples import load_samples
    s = load_samples()
    base = s["embeddings"][0].astype(float)
    rng = np.random.default_rng(0)
    calls = {"n": 0}

    async def fake_embed(url, data):
        calls["n"] += 1
        if calls["n"] == 1:
            return base
        return base + rng.normal(0, 0.05, 1024)

    monkeypatch.setenv("EMBEDDER_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(app_mod, "_embed_bytes", fake_embed)
    r = client.post("/explain_image", content=_tiny_png())
    assert r.status_code == 200
    body = r.json()
    assert len(body["embedding"]) == 1024
    assert body["report"]["predicted_class"] in service.classes
    hm = body["heatmap"]
    assert hm["grid"] == 4
    assert hm["method"] in ("prob_drop", "embedding_shift")
    vals = hm["values"]
    assert len(vals) == 4 and all(len(row) == 4 for row in vals)
    assert all(0.0 <= v <= 1.0 for row in vals for v in row)
    assert max(v for row in vals for v in row) > 0
    assert calls["n"] == 17  # base + 16 masked variants


def test_monitoring_dashboard_static(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "/static/dashboard-3d.html" in page.text
    dash = client.get("/static/dashboard-3d.html")
    assert dash.status_code == 200
    assert "per_class_f1_reproduction" in dash.text
    assert "reproduction ensemble" in dash.text
    # No "Monitoring" label anywhere the user can see here either.
    assert "Monitoring" not in dash.text
    assert "المراقبة" not in dash.text
    assert "Live overview" in dash.text
    js = client.get("/static/assets/three.min.js")
    assert js.status_code == 200
    assert len(js.content) > 100_000


def test_explain_jobs_no_embedder_503(client, monkeypatch):
    monkeypatch.delenv("EMBEDDER_URL", raising=False)
    r = client.post("/explain_jobs", content=_tiny_png())
    assert r.status_code == 503


def test_explain_jobs_bad_image_422(client, monkeypatch):
    monkeypatch.setenv("EMBEDDER_URL", "http://127.0.0.1:9")
    r = client.post("/explain_jobs", content=b"not an image at all")
    assert r.status_code == 422


def test_explain_jobs_unknown_404(client):
    r = client.get("/explain_jobs/doesnotexist")
    assert r.status_code == 404


def test_explain_jobs_flow(client, monkeypatch, service):
    import time

    import production.app as app_mod
    from production.samples import load_samples
    s = load_samples()
    base = s["embeddings"][0].astype(float)
    rng = np.random.default_rng(0)
    calls = {"n": 0}

    async def fake_embed(url, data):
        calls["n"] += 1
        if calls["n"] == 1:
            return base
        return base + rng.normal(0, 0.05, 1024)

    monkeypatch.setenv("EMBEDDER_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(app_mod, "_embed_bytes", fake_embed)
    r = client.post("/explain_jobs", content=_tiny_png())
    assert r.status_code == 202
    body = r.json()
    job_id = body["job_id"]
    assert body["status"] == "running"
    assert body["progress"] == {"done": 0, "total": 16}
    # Poll until the background job finishes (fast fake embedder).
    for _ in range(200):
        time.sleep(0.05)
        body = client.get(f"/explain_jobs/{job_id}").json()
        if body["status"] in ("done", "failed"):
            break
    assert body["status"] == "done", body.get("error")
    assert body["progress"]["done"] == 16
    res = body["result"]
    assert len(res["embedding"]) == 1024
    assert res["report"]["predicted_class"] in service.classes
    hm = res["heatmap"]
    assert hm["grid"] == 4
    assert hm["method"] in ("prob_drop", "embedding_shift")
    vals = hm["values"]
    assert len(vals) == 4 and all(len(row) == 4 for row in vals)
    assert all(0.0 <= v <= 1.0 for row in vals for v in row)
    assert max(v for row in vals for v in row) > 0
    assert calls["n"] == 17  # base + 16 masked variants


def test_web_ui_run_flow_markers(client):
    page = client.get("/")
    assert page.status_code == 200
    text = page.text
    # Explicit Run flow + batch upload + KPI dashboard markers. The full
    # monitoring (KPI cards, 3D dashboard, /metrics panel) lives in the
    # Dashboard home tab; there is no separate Monitoring tab.
    assert 'id="stagedName"' in text
    assert 'id="batchDrop"' in text
    assert 'id="batchFiles"' in text
    assert 'id="dashKpi"' in text
    assert 'id="kpiOut"' not in text
    assert 'data-tab="mon"' not in text
    assert 'id="monOut"' in text
    assert "/explain_jobs" in text
    assert "/static/dashboard-3d.html" in text
    # Single scrolling page: no tabs at all, and the safety note survives
    # as a one-line footer (the amber banner is gone).
    assert 'data-tab=' not in text
    assert 'role="tablist"' not in text
    assert "Research prototype, not a medical device" in text
    # No validation-sample list anywhere in the UI.
    assert 'id="list"' not in text
    assert "Validation samples" not in text
    assert "عينات التحقق" not in text


def test_web_ui_dashboard_monitoring_first(client):
    page = client.get("/")
    assert page.status_code == 200
    text = page.text
    # Monitoring is the beginning of the Dashboard: the 3D monitoring
    # card (normal screen size, not full-screen) comes first, then the
    # /metrics panel, then the "What we built" summary and the Key
    # figures below it.
    assert 'id="monCard"' in text
    assert 'class="monframe"' in text
    # Normal screen: no full-screen breakout class, iframe is 700px tall.
    assert "fullbleed" not in text
    assert "height:700px" in text
    assert "90vh" not in text
    # No big hero header: a slim top bar instead, with small anchor
    # links to the three stacked sections.
    assert 'class="hero"' not in text
    assert 'id="globe"' not in text
    assert 'class="topbar"' in text
    assert 'href="#dash"' in text
    assert 'href="#one"' in text
    assert 'href="#batch"' in text
    assert 'id="lang"' in text
    assert 'id="status"' in text
    assert 'href="/docs"' in text
    # No "Monitoring" anywhere the user can see: the 3D card is just
    # part of the Dashboard ("Live overview").
    assert "Monitoring" not in text
    assert "المراقبة" not in text
    assert "Live overview" in text
    assert text.index('id="monCard"') < text.index('id="monOut"')
    assert text.index('id="monOut"') < text.index('id="dashSteps"')
    assert text.index('id="dashSteps"') < text.index('id="dashKpi"')
    assert 'id="dashKpi"' in text
    # Batch results show a visible thumbnail per row (~96px).
    assert "width:96px" in text


def test_features_chat_no_password_needed(client, monkeypatch):
    # The chatbot is on when Groq is configured; a chat password is
    # optional and only enforced when one is set (see security.py).
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("CHAT_PASSWORD", raising=False)
    body = client.get("/features").json()
    assert body["chat"] is True
    assert body["chat_password_required"] is False
    monkeypatch.setenv("CHAT_PASSWORD", "secret")
    body = client.get("/features").json()
    assert body["chat"] is True
    assert body["chat_password_required"] is True


def test_chat_without_password(client, monkeypatch):
    import production.agent.graph as graph_mod

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("CHAT_PASSWORD", raising=False)

    def fake_run_agent(complete, toolbox, history):
        return dict(answer="canned", tool_calls=[],
                    unverified_figures=[])

    monkeypatch.setattr(graph_mod, "run_agent", fake_run_agent)
    r = client.post("/chat", json={"messages": [
        {"role": "user", "content": "Why was this sent to review?"}]})
    assert r.status_code == 200, r.text
    assert r.json()["answer"] == "canned"


def test_web_ui_dashboard_default(client):
    page = client.get("/")
    assert page.status_code == 200
    text = page.text
    # Single scrolling page: no tabs at all. All three sections stack in
    # order — Live overview dashboard content, Analyze, Batch review —
    # and all are visible (nothing hidden). The standalone chatbot tab is
    # folded away (the case chatbot lives under the Analyze results) and
    # the Monitoring tab is folded into the Dashboard (it holds all of
    # monitoring now).
    assert 'data-tab=' not in text
    assert 'role="tablist"' not in text
    assert 'aria-selected' not in text
    assert '<section id="dash"' in text
    assert '<section id="one">' in text
    assert '<section id="batch" class="grid">' in text
    assert text.index('id="monCard"') < text.index('id="one"')
    assert text.index('id="one"') < text.index('id="batch"')
    assert 'id="dashKpi"' in text
    assert 'id="dashSteps"' in text
    # Slim top bar with anchor links to the sections.
    assert 'class="topbar"' in text
    assert 'href="#dash"' in text
    assert 'href="#one"' in text
    assert 'href="#batch"' in text
    # Real progress bars (predict + heatmap + batch) and the case chatbot.
    assert 'id="runProg"' in text
    assert 'id="batchProg"' in text
    assert 'id="caseChat"' in text
    assert 'progEl(' in text
    assert 'etaText(' in text
    # No validation-sample list anywhere in the UI.
    assert 'id="list"' not in text
    assert "Validation samples" not in text
