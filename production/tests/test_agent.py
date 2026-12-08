"""Copilot, access control and embedder tests (no network, no Groq key)."""
import io
import json

import pytest

from production.agent.guard import unverified_figures
from production.agent.retrieval import ReportIndex
from production.app import create_app


def _call(name, **args):
    return dict(role="assistant", content="", tool_calls=[dict(
        id="c1", type="function",
        function=dict(name=name, arguments=json.dumps(args)))])


def _scripted(*replies):
    it = iter(replies)

    def complete(messages, tools):
        return dict(next(it))
    return complete


@pytest.mark.parametrize("name,args", [
    ("classify_case", {}), ("trust_assessment", dict(sample=2)),
    ("similar_cases", {}), ("generate_report", {}), ("analytics", {}),
    ("search_reports", dict(query="distribution shift detection"))])
def test_every_tool_through_the_graph(service, name, args):
    from fastapi.testclient import TestClient
    llm = _scripted(_call(name, **args), dict(role="assistant", content="done"))
    client = TestClient(create_app(service=service, llm=llm))
    r = client.post("/chat", json=dict(
        sample=1, messages=[dict(role="user", content="q")]))
    assert r.status_code == 200, r.text
    result = r.json()["tool_calls"][0]["result"]
    assert "error" not in result, result


def test_tool_decision_matches_backend(service):
    from fastapi.testclient import TestClient
    llm = _scripted(_call("trust_assessment", sample=1),
                    dict(role="assistant", content="confidence 0.123456"))
    client = TestClient(create_app(service=service, llm=llm))
    body = client.post("/chat", json=dict(
        messages=[dict(role="user", content="q")])).json()
    x = client.get("/samples/0").json()["embedding"]
    direct = client.post("/predict", json=dict(embedding=x)).json()
    assert body["tool_calls"][0]["result"]["decision"] == direct["decision"]
    assert body["unverified_figures"] == ["0.123456"]


def test_chat_is_off_without_configuration(client, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("CHAT_PASSWORD", raising=False)
    r = client.post("/chat", json=dict(messages=[dict(role="user", content="q")]))
    assert r.status_code == 503


def test_chat_rejects_wrong_password(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setenv("CHAT_PASSWORD", "right")
    r = client.post("/chat", headers={"X-Chat-Password": "wrong"},
                    json=dict(messages=[dict(role="user", content="q")]))
    assert r.status_code == 401


def test_api_key_when_configured(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "k")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"X-API-Key": "k"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_image_upload_off_without_embedder(client, monkeypatch):
    monkeypatch.delenv("EMBEDDER_URL", raising=False)
    assert client.post("/predict_image", content=b"x").status_code == 503


def test_figure_guard():
    assert unverified_figures("ثقة 97.3%", [dict(c=0.9731)]) == []
    assert unverified_figures("ثقة 55%", [dict(c=0.9731)]) == ["55%"]


def test_report_search_finds_sources():
    hits = ReportIndex().search("conformal prediction coverage")
    assert hits and hits[0]["source"].endswith(".md")


def test_embedder_contract(monkeypatch):
    from fastapi.testclient import TestClient
    PIL = pytest.importorskip("PIL.Image")
    from embedder.app import create_app as embedder_app
    monkeypatch.setenv("EMBEDDER_TOKEN", "t")
    client = TestClient(embedder_app(embed=lambda im: [0.0] * 1024))
    buf = io.BytesIO()
    PIL.new("RGB", (224, 224)).save(buf, "PNG")
    ok = client.post("/embed", content=buf.getvalue(),
                     headers={"X-Embedder-Token": "t"})
    assert ok.status_code == 200 and len(ok.json()["embedding"]) == 1024
    assert client.post("/embed", content=buf.getvalue()).status_code == 401
    assert client.post("/embed", content=b"nope",
                       headers={"X-Embedder-Token": "t"}).status_code == 422


def test_neighbors_endpoint(client):
    x = client.get("/samples/0").json()["embedding"]
    r = client.post("/neighbors", json=dict(embedding=x))
    assert r.status_code == 200
    assert len(r.json()["neighbours"]) == r.json()["k"] > 0
