"""Smoke test (improvement #10 deliverable 6).

N staged val embeddings through the whole stack:
  service core (predict_batch) -> FastAPI TestClient (/predict) ->
  dashboard import, asserting the report schema and that decisions
  match #2's frozen decisions on the same samples.

Also checks the conformal sets and the drift monitor on one real val
batch and one real CRC-VAL batch (frozen #5 validation).
"""
import json
from pathlib import Path

import numpy as np

from production.samples import load_samples
from trust_engine_v3 import thresholds as T

ROOT = Path(__file__).resolve().parent.parent.parent


def _stored_val_decisions():
    """#2 decisions for val, recomputed from stored signals.npz."""
    d = np.load(ROOT / "trust_engine_v3" / "results" / "signals.npz",
                allow_pickle=True)
    keys = ("conf", "entropy", "margin", "mi", "knn", "maha", "energy", "pred")
    sig = {k: d[f"val_{k}"] for k in keys}
    thr = {k: float(v) for k, v in
           json.loads((ROOT / "trust_engine_v3" / "results" / "decide.json")
                      .read_text())["thresholds"].items()}
    cats, _, _ = T.decide(sig, thr)
    lg = np.load(ROOT / "trust_engine_v3" / "results" / "logits.npz")
    return cats, lg["ids_val"]


def test_smoke_service_and_api(service, client):
    s = load_samples()
    X = s["embeddings"].astype(np.float64)
    n = len(X)
    assert n >= 40, "expected >=40 staged samples (10 errors + categories)"
    # -- service core, batched --------------------------------------
    reps = service.predict_batch(X, image_ids=s["image_ids"])
    assert len(reps) == n
    decisions = [r["decision"] for r in reps]
    # (a) the service reproduces its own artifact's decisions exactly
    assert decisions == list(s["decisions"])
    # (b) agreement vs #2's frozen decisions on an UNBIASED random
    # sample: the staged set is deliberately enriched for disagreement
    # (all errors + borderline categories), so no floor is asserted on
    # it. The unbiased check below uses 500 random val samples (seed
    # 11); the floor is 0.95 (full-val agreement in the build report is
    # 98.67%, ~7 sigma above the floor for n=500).
    cats2, ids2 = _stored_val_decisions()
    by_id = dict(zip([str(i) for i in ids2], cats2))
    stored = [str(by_id[iid]) for iid in s["image_ids"]]
    agree_staged = float(np.mean([g == s2 for g, s2 in zip(decisions, stored)]))
    assert 0.0 <= agree_staged <= 1.0  # measured only; see comment above
    for r in reps:
        assert r["predicted_class"] in r["conformal"]["set"]
        assert r["conformal"]["size"] >= 1
        assert set(r["latency_ms"]) >= {
            "mlp_logits_ms", "signals_ms", "decide_ms", "conformal_ms",
            "total_ms"}
        assert r["latency_ms"]["total_ms"] > 0
    # all 13 staged val errors (reproduction ensemble) must be caught
    errs = [r for r, y in zip(reps, s["y"])
            if r["predicted_class_idx"] != int(y)]
    assert len(errs) == 13
    assert all(r["decision"] != T.RELIABLE for r in errs)
    # -- FastAPI TestClient, a few samples through HTTP ---------------
    for i in (0, 1, 2):
        r = client.post("/predict", json={
            "embedding": X[i].astype(float).tolist(),
            "image_id": s["image_ids"][i]})
        assert r.status_code == 200
        body = r.json()
        assert body["decision"] == decisions[i]
        assert body["predicted_class"] == reps[i]["predicted_class"]
    # -- unbiased agreement check: 500 random val samples (seed 11) ---
    from trust_engine_v3.data import load_splits
    from shift_detection.monitoring import partition_batches
    splits = load_splits()
    Xva, yva, ids_va = splits["val"]
    rng = np.random.default_rng(11)
    idx = rng.choice(len(Xva), size=500, replace=False)
    reps_r = service.predict_batch(Xva[idx].astype(np.float64))
    stored_r = [str(by_id[str(i)]) for i in ids_va[idx]]
    agree_r = float(np.mean([r["decision"] == s2
                             for r, s2 in zip(reps_r, stored_r)]))
    assert agree_r >= 0.95, f"unbiased val agreement vs #2 is {agree_r:.4f}"
    # -- drift monitor on one real val batch + one real CRC-VAL batch -
    vb = partition_batches(splits["val"][0], 256, seed=1)[0]
    cb = partition_batches(splits["crcval"][0], 256, seed=2)[0]
    rv, rc = service.drift_batch(vb), service.drift_batch(cb)
    assert set(rv["metrics"]) == set(rc["metrics"])
    assert rc["alert"] is True  # #5: 28/28 CRC-VAL batches alert
    # (val batch alert status is NOT asserted: #5 measured 1/39 FAR)


def test_dashboard_imports():
    import production.dashboard  # noqa: F401  (main() is __main__-guarded)
