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


def _bundle(client):
    """Fetch the React shell at / and its built JS bundle.

    The root page is now only a shell (<div id="root"> + script tag);
    the UI markers live in the built bundle, so marker tests read it.
    The 3D code is lazy-loaded, so the helper also fetches every chunk
    the main bundle references (Cloud3D, ThreeBackground, three) and
    concatenates them with the main bundle.
    """
    import re

    page = client.get("/")
    assert page.status_code == 200
    text = page.text
    assert "PathoTrust Sentinel" in text
    assert '<div id="root">' in text
    m = re.search(r'src="(/assets/index-[^"]+\.js)"', text)
    assert m, text[:500]
    main = client.get(m.group(1))
    assert main.status_code == 200
    js = main.text
    for name in sorted(set(re.findall(r'"assets/([A-Za-z0-9_.-]+\.js)"',
                                       main.text))):
        chunk = client.get("/assets/" + name)
        assert chunk.status_code == 200, name
        js += "\n" + chunk.text
    return text, js


def _css(client):
    """Fetch the built CSS bundle (for the no-full-screen assertions)."""
    import re

    page = client.get("/")
    m = re.search(r'href="(/assets/index-[^"]+\.css)"', page.text)
    assert m, page.text[:500]
    css = client.get(m.group(1))
    assert css.status_code == 200
    return css.text


def test_monitoring_dashboard_static(client):
    # The 3D data is now the React app's snapshot JSON (same real
    # CRC-VAL data as the old dashboard-3d.html embedded). The legacy
    # standalone page is still served for the "Open full screen" link.
    _, js = _bundle(client)
    data = client.get("/data/dashboard-data.json")
    assert data.status_code == 200
    body = data.json()
    assert "per_class_f1_reproduction" in body
    assert len(body["points"]) == 1170
    assert body["classes"] == ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS",
                                "NORM", "STR", "TUM"]
    assert "reproduction ensemble" in js or "Reproduction ensemble" in js
    dash = client.get("/static/dashboard-3d.html")
    assert dash.status_code == 200
    assert "per_class_f1_reproduction" in dash.text
    assert "reproduction ensemble" in dash.text
    # No "Monitoring" label anywhere the user can see here either.
    assert "Monitoring" not in dash.text
    assert "المراقبة" not in dash.text
    assert "Monitoring" not in js
    assert "Live overview" in js
    assert "Live overview" in dash.text
    js3 = client.get("/static/assets/three.min.js")
    assert js3.status_code == 200
    assert len(js3.content) > 100_000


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
    _, js = _bundle(client)
    # Explicit Run flow + batch upload + KPI dashboard markers. The full
    # monitoring (KPI cards, 3D dashboard, /metrics panel) lives in the
    # Dashboard home section; there is no separate Monitoring tab.
    # Markers live in the built bundle now (the root page is a shell).
    # The Test page is its own route (/analyze); the home page holds
    # the Live overview + Batch review.
    assert "stagedName" in js
    assert "batchDrop" in js
    assert "batchFiles" in js
    assert "dashKpi" in js
    assert "kpiOut" not in js
    assert 'data-tab="mon"' not in js
    assert "monOut" in js
    assert "/explain_jobs" in js
    assert "/static/dashboard-3d.html" in js
    assert "/analyze" in js
    # No tabs at all, and the safety note survives as a one-line
    # footer (the amber banner is gone).
    assert "data-tab=" not in js
    assert "tablist" not in js
    assert "Research prototype, not a medical device" in js
    # No validation-sample list anywhere in the UI.
    assert 'id="list"' not in js
    assert "Validation samples" not in js
    assert "عينات التحقق" not in js
    # Case chatbot under the Analyze results (PR #8 fix: it sends the
    # uploaded embedding with each question).
    assert "caseChat" in js
    assert "/chat" in js
    assert "image_id" in js
    # Command Center restyle: no invented values from the design
    # mockup anywhere in the shipped UI (its 92.7% confidence,
    # 1,284/hr throughput, "Dr. Lee", v1.4.2, Lung/Skin classes,
    # "08 GPUS" were all placeholders, never real data).
    assert "92.7%" not in js
    assert "1,284" not in js
    assert "Dr. Lee" not in js
    assert "v1.4.2" not in js
    assert "Lung" not in js
    assert "08 GPUS" not in js


def test_web_ui_dashboard_monitoring_first(client):
    _, js = _bundle(client)
    css = _css(client)
    # Command Center layout: the big KPI tiles (Key figures) lead the
    # Dashboard, then the 3D cloud card (normal screen size, not
    # full-screen) with the system-health + drift rail, then the
    # charts and the live feed, then the "What we built" summary.
    # The section ids live in the built bundle now.
    assert "monCard" in js
    assert "cloudCanvas" in js
    assert "cloudWrap" in css
    # Normal screen: no full-screen breakout class, no viewport-height
    # iframe; the cloud is a fixed-height section.
    assert "fullbleed" not in css
    assert "90vh" not in css
    assert "height:560px" in css
    # No big hero header: a slim top bar instead, with page links
    # (Dashboard home, Test at /analyze, Batch anchor on the home).
    assert "globe" not in js
    assert "topbar" in js
    assert "#dash" in js
    assert "/analyze" in js
    assert "#batch" in js
    assert "العربية" in js
    assert "Online" in js
    assert "/docs" in js
    # Command Center panels: operations badge, system health, drift,
    # live activity feed — all fed by real snapshot / live data.
    assert "OPERATIONS" in js
    assert "System health" in js
    assert "Live activity" in js
    # No "Monitoring" anywhere the user can see: the 3D card is just
    # part of the Dashboard ("Live overview").
    assert "Monitoring" not in js
    assert "المراقبة" not in js
    assert "Live overview" in js
    assert "monOut" in js
    assert "dashSteps" in js
    assert "dashKpi" in js
    # Batch results show a visible thumbnail per row (~96px).
    assert "width:96" in js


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
    _, js = _bundle(client)
    # Two pages, no tabs at all. Home (/) stacks the Live overview
    # dashboard content and the Batch review; the Test page (/analyze)
    # holds the Analyze flow + case chatbot. The standalone chatbot
    # tab is folded away (the case chatbot lives under the Analyze
    # results) and the Monitoring tab is folded into the Dashboard
    # (it holds all of monitoring now). Section ids live in the built
    # bundle now.
    assert "data-tab=" not in js
    assert "tablist" not in js
    assert "aria-selected" not in js
    assert "id:`dash`" in js
    assert "id:`one`" in js
    assert "id:`batch`" in js
    assert "monCard" in js
    assert "dashKpi" in js
    assert "dashSteps" in js
    # Slim top bar with page links (Dashboard home, Test, Batch anchor).
    assert "topbar" in js
    assert "#dash" in js
    assert "/analyze" in js
    assert "#batch" in js
    # Real progress bars (predict + heatmap + batch) and the case chatbot.
    assert "runProg" in js
    assert "batchProg" in js
    assert "caseChat" in js
    assert "progPredict" in js
    assert "heatComputing" in js
    assert "≈ {n}s left" in js
    # No validation-sample list anywhere in the UI.
    assert 'id="list"' not in js
    assert "Validation samples" not in js


def test_spa_analyze_route(client):
    # The Test page is its own route: the SPA fallback serves the
    # same React shell on a direct visit or refresh of /analyze
    # (both spellings), instead of a 404.
    for path in ("/analyze", "/analyze/"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert '<div id="root">' in r.text
        assert "PathoTrust Sentinel" in r.text
    home = client.get("/")
    assert home.status_code == 200
    assert '<div id="root">' in home.text
