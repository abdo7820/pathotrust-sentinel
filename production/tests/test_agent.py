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


def test_tool_specs_hide_sample_when_case_open():
    from production.agent.tools import tool_specs
    case_tools = ("classify_case", "trust_assessment", "similar_cases",
                  "generate_report")
    open_props = {s["function"]["name"]: s["function"]["parameters"]["properties"]
                  for s in tool_specs(True)}
    for name in case_tools:
        assert "sample" not in open_props[name], name
    closed_props = {s["function"]["name"]: s["function"]["parameters"]["properties"]
                    for s in tool_specs(False)}
    for name in case_tools:
        assert "sample" in closed_props[name], name


def test_case_tools_use_open_case_despite_sample_arg(service):
    """Regression test for the live bug: the model passed sample=1 for an
    uploaded image and the staged sample's numbers were reported as the
    upload's. With an uploaded case open, a stray sample argument must
    never redirect the assessment."""
    from production.agent.tools import Toolbox
    from production.samples import load_samples
    samples = load_samples()
    x = samples["embeddings"][1].astype(float)  # DEB-DIRESWQN
    case = dict(embedding=x, image_id="upload:test.jpg", source="upload")
    box = Toolbox(service, samples, None, None, case)
    direct = service.predict_one(x, image_id="upload:test.jpg")
    for args in ({}, {"sample": 1}):
        r = box.run("trust_assessment", args)
        assert "error" not in r, r
        assert r["image_id"] == "upload:test.jpg", r
        assert r["decision"] == direct["decision"], r
        assert r["predicted_class"] == direct["predicted_class"], r
    # Without an open case the staged-sample path still works.
    box2 = Toolbox(service, samples, None, None, None)
    r2 = box2.run("trust_assessment", {"sample": 1})
    assert r2["image_id"] == samples["image_ids"][0], r2


def test_chat_about_open_case_uses_upload_not_sample(service):
    """End-to-end through /chat: the model calls trust_assessment with a
    sample number while an upload is open; the answer must be about the
    upload. Needs langgraph (present in CI, absent in the local venv)."""
    from fastapi.testclient import TestClient
    llm = _scripted(_call("trust_assessment", sample=1),
                    dict(role="assistant", content="done"))
    client = TestClient(create_app(service=service, llm=llm))
    x = client.get("/samples/0").json()["embedding"]
    body = client.post("/chat", json=dict(
        messages=[dict(role="user",
                       content="why was this sent to review?")],
        embedding=x, image_id="upload:test.jpg")).json()
    result = body["tool_calls"][0]["result"]
    assert result["image_id"] == "upload:test.jpg", result
    direct = client.post("/predict", json=dict(embedding=x)).json()
    assert result["decision"] == direct["decision"], result
