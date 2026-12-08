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
