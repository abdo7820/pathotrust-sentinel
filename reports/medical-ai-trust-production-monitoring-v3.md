# Medical AI Trust v3 — #10 Production & Monitoring

**Status: DONE 2026-12-07 ~23:30 EET. Model: `pathotrust-v3-production-1.0.0`. Tests: 31/31 pass. Live server + dashboard verified running on this VM.**

## 0. What this step is

#2–#9 built and validated the V3 trust machinery on stored logits and
embeddings. #10 turns it into something deployable: a versioned service
that takes an embedding and returns the full V3 report, an HTTP API, a
monitoring store with alert rules, a dashboard, and a config that pins
everything. What cannot run on this VM is specified, not faked.

**Val-optimism caveat (#1, carried on every val-based number below):**
no material leakage was found, but slide-level disjointness cannot be
proven (100K tiles from 86 slides, image-level split), so val metrics
are optimistic. Only CRC-VAL is a clean generalisation estimate.

## 1. The honest headline: a fresh fit, not a clone

The task asked to retrain the REPRODUCTION heads with the documented
recipe (MLP (512,), alpha 1e-3, early stopping, balanced, 5 seeds).
That retraining **does not reproduce #2's heads bit-for-bit**, and this
was measured, not assumed:

| check | #2 stored | #10 retrained |
|---|---|---|
| seed n_iter | 31 / 24 / 21 / 23 / 22 | 20 / 24 / 13 / 23 / 23 |
| max \|logit diff\| on val | — | **26.7** (driven by saturated log-probs) |
| ensemble val errors | 10 | 14 by mean-prob argmax / **13 by mean-logit argmax** (service definition; see note below) |
| temperature (calib) | 1.3098 | **1.2180** |
| thresholds | — | max diff 0.0164 (knn & maha identical — head-independent) |
| APS α=0.05 qhat | 0.950404 | 0.950255 (diff 1.5e-04) |
| drift thresholds | — | **identical, diff 0.0** (embedding-only) |

Same recipe, same seeds, same data order, same sklearn 1.9.1 — yet the
MLP trajectories diverge (BLAS-threading nondeterminism in the Adam
updates; #2's heads were never saved, only their logits, so
bit-reproduction is impossible in principle). The correct deliverable
is therefore a **fresh, self-consistent fit of the same recipe**: every
downstream component (temperature, thresholds, conformal qhat) was
refit on calib for the new heads, and the artifact is verified on its
own safety properties rather than on identity with #2. The build
records this explicitly: identity checks FAILED (expected), safety
checks PASSED (see §5).

Decision agreement vs #2 (measured, not claimed): **val 98.67%**
(133/10,002 flips, only 5 prediction flips — the rest is OOD↔Review
category churn on borderline samples); **CRC-VAL 93.54%** (464/7,180
flips, 90 prediction flips). The staged-sample agreement in the smoke
test is lower (~0.81) because the staged set is deliberately enriched
for disagreement (all errors + borderline categories); the unbiased
check is 500 random val samples, agreement ≥ 0.95 required, measured
in the test run.

**Prediction-definition note (measured, affects the flip counts).**
#2's stored `pred` is the argmax of the *mean probabilities*
(`softmax(logits).mean(0)`), while the production service reports the
argmax of the *mean logits* — the same distribution its confidence,
entropy and margin are read from, so `predicted_class` is always the
argmax of the reported probabilities. For these heads the two
definitions disagree on 1 val sample and 21 CRC-VAL samples. Using
#2's definition would give 14 val errors (vs 13) and 400 CRC-VAL
errors (vs 403), with 6/79 pred flips instead of 5/90 — a 3-error
difference on CRC-VAL, within noise. The service keeps the coherent
definition; the shipped operating-point numbers (§3) use it.

## 2. What is runnable now

All of this runs on this VM (CPU-only), tested:

- **Service core** `production/service.py` — `ProductionService`:
  input a 1024-d Phikon-v2 embedding → full V3 report (§3). Loads
  only the versioned reproduction artifact (joblib heads + refs.npz +
  manifest), validated through the config loader. Never touches any
  frozen v2 `.pkl`.
- **FastAPI app** `production/app.py` — verified live on
  127.0.0.1:8000 (`/health` ok, `/predict` 200, `/metrics`,
  `/monitor`, `/version`, `/drift_batch` all exercised with curl).
- **Streamlit dashboard** `production/dashboard.py` — verified
  serving HTTP 200 on port 8501 with a clean log. (Page rendering
  itself was not clicked through — no live browser in this session;
  every function the page calls is covered by tests.)
- **Monitoring store** `production/monitoring.py` — JSONL log,
  aggregates, rollup, three batch monitors (§4).
- **Tests** `production/tests/` — **31/31 pass** (config, service,
  monitoring, API via TestClient, smoke).

### How to run the demo

From `workspace/medtrust-v3/` (venv `medtrust-v3/venv`):

```bash
# API server (uvicorn, port 8000)
venv/bin/python -m production.app
# or: venv/bin/uvicorn production.app:create_app --factory --host 127.0.0.1 --port 8000

# Dashboard (port 8501)
venv/bin/streamlit run production/dashboard.py

# Tests
venv/bin/python -m pytest production/tests/ -q
```

Example request (embedding-mode — a 1024-d float vector):

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"embedding": [...1024 floats...], "image_id": "MUS-TCGA-..."}'
```

## 3. Service core and report schema

`ProductionService` (`production/service.py`) loads the artifact once
(~1.4–1.8 s) and exposes `predict_one(embedding)` /
`predict_batch(embeddings)` (batch ≤ 1024). Computation uses #9's fast
exact path throughout: fused logits signals + `ExactMatmulKNN` +
BLAS Mahalanobis. NN mode is config-pinned (`exact` default;
`hnsw` opt-in with ef=128 — #9 measured 2/1,000 CRC-VAL decision flips
at ef=128, and the mode is stamped on every report so a flip can never
be silent).

One report contains:

| field | content |
|---|---|
| `predicted_class` / `predicted_class_idx` | argmax of calibrated ensemble-mean probs |
| `calibrated_confidence` | max calibrated probability (T = 1.2180, calib) |
| `probabilities` | full 9-class calibrated distribution |
| `signals` | all 7: conf, entropy, margin, mi, knn, maha, energy |
| `signal_flags` + `signal_thresholds` | per-signal flag vs its calib-fitted threshold |
| `n_uncertainty_signals` / `n_ood_signals` | trigger counts |
| `decision` / `human_review` | V3 4-way rule (Reliable / Uncertain / OOD / Human Review Required) |
| `conformal` | randomised APS set, α=0.05, qhat=0.950255 (corrected #3 construction: exact score inversion + argmax guard; set always contains the argmax) |
| `nn_search_mode` | `exact` (or `hnsw` if configured) |
| `latency_ms` | per-stage breakdown (mlp_logits / signals / decide / conformal / total) |
| `notes`, `disclaimer` | human-readable reason + research-prototype disclaimer |

Conformal sets are randomised per the APS construction (a fresh
`u ~ U(0,1)` per call from a seeded stream), so an individual set is
not reproducible call-by-call — coverage holds marginally. Live check
through the service: 256 random val samples, coverage **1.0000**,
mean size **1.0078** (frozen #3: 0.9993 / 1.002).

### Latency (measured on this VM, ~1.5 shared CPUs)

| path | measurement |
|---|---|
| artifact load | 1.4–1.8 s |
| single report, p50 | **12.4 ms** (n=59; stage medians: MLP 2.7, signals 9.7, decide 0.1, conformal 0.2) |
| single report, mean | 34 ms — skewed by occasional ~76 ms spikes; the live-server log is bimodal (12 ms / ~76 ms), attributed to shared-CPU throttling, not code |
| batch B=256 | **2.30 ms/sample** (service-reported 2.04) |
| vs #2's engine | 0.66 s/report → ~0.012 s/report (p50), ~55×; vs v2's 0.4 s/report, ~33× |

### The production operating point (fitted on calib, frozen)

Thresholds (config-pinned): conf 0.5017, entropy 0.01740, margin
0.99564, mi 0.002815, knn 0.28788, maha 2475.46, energy 0.000690.
Chosen q=99.0; calib review 2.81%, calib reliable error 0.0 (risk
constraint ≤ 0.01 met).

| set | acc | errors | review | caught | reliable err |
|---|---|---|---|---|---|
| val (10,002) | 0.9987 | 13 | 3.01% | **13/13** | **0.0000** |
| CRC-VAL frozen (7,180) | 0.9439 | 403 | 36.64% | **402/403 (99.75%)** | **0.0002** |

For comparison, #2's frozen numbers were val 0.9990 / 10 errors /
3.35% / 10/10, CRC-VAL 0.9471 / 380 / 40.17% / 380/380. The
reproduction is a slightly different model (403 vs 380 CRC-VAL
errors), with a slightly lower review rate — and **one CRC-VAL error
escapes to Reliable**, so the "0% error among reliable" headline does
NOT transfer exactly. The miss is fully identified (§5).

## 4. API surface

| endpoint | method | what it does |
|---|---|---|
| `/health` | GET | liveness, model id, load seconds, NN mode, uptime |
| `/version` | GET | full artifact manifest (recipe, versions, thresholds, monitors, hashes) |
| `/predict` | POST | `{embedding[1024], image_id?}` → full report; logs + updates monitors |
| `/predict_batch` | POST | up to 256 embeddings → `{n, reports}` |
| `/metrics` | GET | running rates (§4.1), per-decision counts, latency p50/p95, drift status, class histogram |
| `/monitor` | GET | monitor status + recent batch history + class baseline |
| `/drift_batch` | POST | run the #5 drift monitor on a supplied batch (≥32 embeddings) |

Every prediction is appended to `logs/predictions.jsonl` and feeds the
aggregates and the batch monitors. Aggregates are rebuilt from the log
on startup (`rollup()`), so a restart loses nothing. Invalid input
(wrong length, non-finite, non-numeric) returns 422. (NaN cannot be
sent as JSON at all — httpx refuses it client-side — so the NaN check
lives at the service level, tested there.)

### 4.1 Monitoring rules and alert thresholds

All thresholds are fitted on calib/val at build time and pinned in
`config.yaml` + the manifest. **Nothing is fitted on CRC-VAL**; the
CRC-VAL numbers below are frozen reporting only.

**Batch drift monitor (#5, B=256).** Per-sample thresholds are the
95th pct of calib (knn_density 0.2846, maha 1872.94). Batch thresholds
are the 99th pct over 200 calib bootstrap batches: mean_knn_density
0.1648, mean_maha 1107.12, mmd 0.0624, diag_frechet 0.5916,
frac_flagged 0.1133. **Alert rule:** ≥2 batch metrics above their
thresholds, OR frac_flagged ≥ 0.20. Realised false-alarm rate on val
batches: **1/39 = 2.6%**; CRC-VAL batches alert **28/28 = 100%**.
Refit in the build reproduces #5's thresholds exactly (diff 0.0).
Per-sample drift flags are also computed for every prediction (fast
path with the reference normalised once — verified identical to
`DriftMonitor.sample_scores` in tests).

**Class-distribution monitor (new in #10).** Metric: total-variation
distance between the batch's predicted-class histogram and the train
label baseline (B=256). Threshold = **0.0979** (99th pct over 39 val
batches). Realised val FAR **1/39 = 2.6%**; CRC-VAL batches alert
**28/28 = 100%** (median TV 0.189 vs val median 0.070 — the shifted
distribution's class mix is far from baseline, as expected from the
DEB 4.7% vs 11.5% shift). Baseline (train labels): ADI 0.104, BACK
0.106, DEB 0.115, LYM 0.116, MUC 0.089, MUS 0.135, NORM 0.088, STR
0.104, TUM 0.143.

**Review-rate monitor (new in #10).** Metric: human-review rate per
batch of 256. Threshold = **0.0527** (99th pct over val batches;
val median 0.031). Realised val FAR **1/39 = 2.6%**; CRC-VAL batches
alert **28/28 = 100%** (median review rate 0.365).

**Running aggregates (`/metrics`).** Totals, per-decision counts,
human-review rate, accepted-prediction (Reliable) rate, latency p50/p95
(last 2,000), predicted-class histogram, per-sample drift-flagged rate,
conformal size counts. Caveat: the rates are only meaningful once real
traffic accumulates — the log's first entries are the staged/test
predictions (enriched for review cases), so early rates are not
representative.

## 5. Safety verification and the one missed error

Build verdict: **PASS (safety)**. Safety checks (the gating ones):
calib constraint met (reliable error 0.0 ≤ 0.01); val 13/13 errors
caught with 0.0 reliable error; CRC-VAL catch fraction 0.9975 ≥ 0.99;
CRC-VAL reliable error 0.0002 ≤ 0.01. Identity checks vs #2 failed as
documented in §1 (expected; not gating).

**The one missed CRC-VAL error** — `MUS-TCGA-PTLDRTSS`, true MUS →
pred STR, conf 0.9987. In #2 it was caught by entropy alone
(0.01291 > thr 0.01245). In the reproduction the same sample's entropy
is 0.0118 while the reproduction's entropy threshold is looser
(0.01740) — the retrained ensemble is slightly more confident on this
MUS→STR case (the known #8 failure mode: confidently-wrong
stroma/muscle swaps) and every other signal is also just inside its
threshold (knn 0.2716 < 0.2879, maha 1634.7 < 2475.5, MI 0.0002 <
0.0028, margin 0.9982 > 0.9956). One signal, one sample, one miss.
The risk constraint still holds (0.02% ≪ 1%), but any deployment must
carry this: the production model's reliable set is not proven
error-free on shifted data, only error-bounded.

**Smoke test** (`tests/test_smoke.py`, part of the 31): all 42 staged
val samples (13 errors + up to 8 per decision category) through the
service core + 3 through the TestClient; schema asserted; service
reproduces its own artifact's decisions exactly; all 13 staged errors
caught; 500 random val samples agree with #2 at ≥0.95 (measured in
run); conformal sets contain the argmax; drift monitor alerts on the
real CRC-VAL batch and returns full metrics on the val batch;
dashboard module imports cleanly.

## 6. Versioning scheme

- **Model id:** `pathotrust-v3-production-1.0.0`. Bump the patch on a
  refit of the same recipe, the minor on a recipe/threshold change, the
  major on a backbone or decision-rule change.
- **Single config:** `production/config.yaml` pins model id, artifact
  paths + sha256, temperature, all thresholds, conformal
  (method/alpha/qhat/seed), NN mode, all monitor thresholds, log path.
- **Manifest:** `production/artifacts/manifest.json` records the same
  values plus recipe, seeds, training-data reference, library versions
  (python 3.12.3, numpy 2.5.5, scipy 1.18.1, sklearn 1.9.1, torch
  2.15.0+cpu for data loading only), fitted values, equivalence
  summaries, and the artifact sha256s
  (heads `9b77e7eb…`, refs `6d91fab0…`).
- **Loader fails loudly:** `config.load_config` raises
  `ProductionConfigError` (startup must abort) on a missing/unparsable
  config, a missing key, `config_version != 1`, a model-id mismatch
  with the manifest, a missing artifact, a sha256 mismatch, or any
  pinned numeric disagreeing with the manifest. Tested with tampered
  copies (threshold, hash, model id, version, missing key).
- **Artifact contents:** `artifacts/heads.joblib` (5 fitted
  `medtrust.classifier.Classifier` MLP objects, 31.9 MB — the only
  loadable models, freshly trained here); `artifacts/refs.npz`
  (345 MB: train embeddings for exact KNN, train labels,
  Mahalanobis mu/precision, drift reference indices + gamma + global
  mu/precision + train mean/var, class baseline);
  `artifacts/samples_val.npz` (42 staged val demo samples);
  `artifacts/manifest.json`. Rebuild: `venv/bin/python -m
  production.build_artifact [--skip-train]`.
- **Reproducibility note:** a rebuild retrains the heads, so it
  produces a *different* fresh fit with the same recipe (see §1), not
  the same artifact. `--skip-train` reuses `heads.joblib` and refits
  the deterministic downstream components.

## 7. Dashboard panels

`production/dashboard.py` (`streamlit run`, port 8501), clearly
labelled **embedding-mode demo** throughout:

1. **Single-sample trust report** — pick a staged val sample (all 13
   errors + per-category examples, with true label shown) or upload a
   `.npy` / `.npz` / `.json` embedding; shows prediction, confidence,
   decision badge, conformal set, the 7-signal table with flags vs
   thresholds, top-3 probabilities, per-stage latency.
2. **Monitoring (from the JSONL log)** — predictions logged,
   human-review rate, accepted rate, latency p95, per-decision counts,
   class histogram, conformal sizes, drift-flagged rate.
3. **Class-distribution monitor** — TV of the last 256 logged
   predictions vs the 0.0979 threshold, baseline bars, frozen val/CRC-VAL
   alert rates.
4. **Drift panel** — fitted #5 thresholds + a button that runs the
   monitor live on one real val batch and one real CRC-VAL batch.
5. **Latency** — running p50/p95 + the #9 breakdown, NN-mode note.

## 8. Blocked parts + deployment specs (not faked)

**BLOCKED on this VM (stated, not worked around):**

1. **Image-upload inference with the real Phikon-v2 backbone.** No raw
   histology tiles are reachable here (only embeddings + manifest; the
   Drive raw data is split archive parts) and no backbone weights are
   on this VM. The service therefore takes embeddings, and the
   dashboard offers no image upload. No dummy backbone is used
   anywhere (v2's `DummyBackbone` random projection is explicitly not
   reused — it would produce meaningless trust reports).
2. **End-to-end serving of the frozen v2 bundle.** `bundle-v2.pkl` /
   `final_head.pkl` / `trust_engine_v2.pkl` / checkpoints are never
   plain-pickle-loaded anywhere in this step (the build, service and
   tests were written to load only the fresh joblib/npz artifact).
   The v2 numbers in this report are quoted from the frozen record for
   comparison only.

**Deployment spec — image path (Colab/GPU or HF Space, later):**

- *Backbone service (new, small):* load Phikon-v2 from
  `owkin/phikon-v2` (transformers `AutoImageProcessor` + `AutoModel`,
  CLS token, as in v2 `medtrust.serving.HFBackbone`); accept a
  224×224 RGB H&E patch; validate size/mode; return a 1024-d float32
  embedding. Runs on CPU (slow, ~seconds) or GPU (fast). This is the
  only new component needed — everything downstream already exists.
- *Wiring:* backbone service → POST the embedding to this API's
  `/predict` (same host or internal network). The API, monitors,
  dashboard and config are unchanged. The dashboard gains an image
  uploader that calls the backbone service first and then shows the
  same trust breakdown.
- *HF Space:* the existing Space scaffold (`workspace/space-build/`,
  Docker, downloads the model repo at startup) needs a PRO
  subscription for Gradio/Docker hosting (established 2026-12-07);
  when that exists, ship this production package + a backbone service
  in the same image. The model repo
  `abdo7800/pathotrust-phikon2-mlp-v2` holds the *v2* bundle — the v3
  production artifact (`heads.joblib` + `refs.npz`, ~377 MB) would
  need its own repo or release asset; do not mix it into the v2 repo.
- *What the deployment must provision:* ~400 MB artifact disk, ~1 GB
  RAM for the API (refs.npz 345 MB + heads; build peak was 4.98 GB
  but serving needs far less), the JSONL log volume, and a log
  retention/rotation policy (currently unbounded append — rotate or
  ship to object storage in production; `rollup()` rebuilds state
  from the log after a restart).
- *Pre-deployment checklist:* re-run the full pytest suite on the
  deployment image; confirm `/health` + one `/predict` against a
  known embedding; confirm the config hashes match the shipped
  artifact; set the drift/class/review monitors' alert routing
  (currently they only record — no email/webhook is wired, by design:
  no notification channel was approved).

## 9. Limitations

- **Retraining nondeterminism (§1):** the production model is a fresh
  fit, not #2. Its CRC-VAL accuracy (0.9439) and error count (403)
  are slightly worse than #2's (0.9471 / 380), its review rate lower
  (36.6% vs 40.2%), and one error escapes to Reliable. All within the
  risk constraint, but the v3 headline numbers (380/380, 0% reliable
  error) belong to #2's heads, not to the shipped artifact.
- **Val optimism (#1):** every val-based number (thresholds' operating
  characteristics, monitor FARs, conformal coverage) is optimistic;
  CRC-VAL is the only clean estimate, and it is shifted, so
  in-distribution performance is bracketed, not known exactly.
- **Embedding-mode only here:** end-to-end behaviour with real images
  (preprocessing, stain variation, tile size) is untested in this
  step; the backbone service spec in §8 is unexecuted.
- **Monitors are detectors, not mitigations:** an alert records that
  the input distribution moved; no automatic rollback, threshold
  adaptation, or retraining is wired. Thresholds are frozen; adapting
  them on live data would need a labelled feedback loop that does not
  exist yet.
- **Single-process, in-memory state:** aggregates and batch-monitor
  buffers live in the API process; a crash loses only the current
  partial batch (the log is the source of truth and is re-read on
  startup). No auth, rate limiting, or multi-worker support — this is
  a research-prototype service, not a hardened deployment.
- **Conformal coverage is marginal, not conditional:** APS guarantees
  coverage on average over the calibration distribution; per-class
  coverage on CRC-VAL varies (see #3 — STR is the weak class) and the
  guarantee does not survive the shift (CRC-VAL coverage 0.9649 at
  α=0.05 for #2's heads; the production heads' conformal behaviour was
  checked on val only: 1.0000 coverage, size 1.008 on 256 samples).
- **Compute:** fresh head training 776 s (~13 min for 5 seeds);
  full rebuild with `--skip-train` 6.6 min (drift-monitor refit is
  ~300 s of it); build peak RSS 4.98 GB on a 6 GB VM (near the limit —
  the Ledoit-Wolf drift fit on full train is the peak); serving needs
  ~1 GB. Single-sample latency is bimodal under shared-CPU throttling
  (§3).

## 10. Files

- Code + tests: `workspace/medtrust-v3/production/` (`service.py`,
  `app.py`, `dashboard.py`, `monitoring.py`, `config.py`,
  `build_artifact.py`, `samples.py`, `tests/` — 31 tests).
- Artifact + config: `production/artifacts/{heads.joblib, refs.npz,
  manifest.json, samples_val.npz}`, `production/config.yaml`.
- Build record: `production/results/build_report.json`
  (+ `build.log`, `build2.log`, `build3.log`).
- Runtime log: `production/logs/predictions.jsonl` (41 entries at
  delivery: test + live verification predictions; it grows with use —
  the count in this line is a snapshot, not a pinned value).
- This report: `workspace/your_files/medical-ai-trust-production-monitoring-v3.md`.

## 11. What remains (outside #10)

- Backbone service + image upload (§8) — needs GPU/Colab or the HF
  Space PRO subscription.
- Alert routing (email/webhook) for drift/class/review alerts — no
  channel approved yet.
- Log rotation/retention policy.
- Dashboard page-render check in a real browser session (HTTP 200 +
  clean log verified here; visual check pending).
