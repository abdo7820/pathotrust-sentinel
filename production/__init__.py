"""PathoTrust v3 — Production & Monitoring (improvement #10).

Embedding-mode production service: the runnable interface on this VM
takes a 1024-d Phikon-v2 embedding (no raw images / no backbone here)
and returns the full v3 trust report. Image-upload inference with the
real backbone is BLOCKED here and specified in the report, not faked.

Layout:
  build_artifact.py  retrain REPRODUCTION heads + fit all fitted
                     components (temperature, thresholds, conformal
                     qhat, drift monitor, class/review monitors) and
                     write the versioned artifact + config.
  service.py         ProductionService: artifact load + predict with
                     per-stage latency breakdown.
  monitoring.py      append-only JSONL log, in-memory aggregates,
                     class-distribution + review-rate monitors, drift
                     wrapper, rollup().
  app.py             FastAPI v3 app (/predict, /predict_batch, /health,
                     /metrics, /monitor, /drift_batch, /version).
  dashboard.py       Streamlit v3 dashboard (embedding-mode demo).
  config.py          versioned config loader (fails loudly on mismatch).
"""
