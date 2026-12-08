# PathoTrust v3 — Trust, Validation & Production for Medical AI

Research prototype (not a medical device). This repo holds the v3 code,
reports, small results files and the staged val demo samples
(`production/artifacts/samples_val.npz`). The v3 production model
(`heads.joblib`, `refs.npz`, `manifest.json`) and the `medtrust` package are
**not** committed here: they live in
[abdo7800/pathotrust-v3](https://huggingface.co/abdo7800/pathotrust-v3) and the
`Dockerfile` downloads them at build time. The frozen v2 model lives in the
[model repo](https://huggingface.co/abdo7800/pathotrust-phikon2-mlp-v2).

The service checks the model files against the sha256 hashes pinned in
`production/config.yaml`. Set `PATHOTRUST_ARTIFACTS_DIR` to use a local
artifacts directory instead.

## Web interface

The API serves its own web interface at `/` (English / Arabic): single-case
trust report, batch review of the staged samples, and monitoring.

## Medical AI Chatbot

A LangGraph agent on Groq with read-only tools: classification, trust
assessment, similar training cases, case report, analytics and search over
`reports/`. Decisions and figures come from the backend; the interface shows
the raw tool results and warns about figures it cannot trace (best effort).

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY`, `CHAT_PASSWORD` | both required, otherwise the chat is off |
| `GROQ_MODEL` | optional, default `openai/gpt-oss-120b` |
| `API_KEY` | optional; protects the prediction and monitoring endpoints (`X-API-Key`) |
| `EMBEDDER_URL`, `EMBEDDER_TOKEN` | optional image upload |

Questions are logged to `production/logs/chat.jsonl` and sent to Groq. Do not
enter patient data.

**Image upload** needs a second service built from `embedder/Dockerfile`
(on Railway: variable `RAILWAY_DOCKERFILE_PATH=embedder/Dockerfile`), about
3 GB of RAM, and the same `EMBEDDER_TOKEN` on both services. Phikon-v2 is under
Owkin's non-commercial licence. Its embeddings have not yet been compared with
the training embeddings, so treat image results as unverified until they are.

Not included: RAPS serving (it needs a calibration set for the production
heads) and similar-case images (none are stored).

## Deploying on Railway

- **API:** deploy this repo; Railway builds the `Dockerfile`, which listens on
  `$PORT`. Health check path: `/health`.
- **Dashboard (optional):** a second service from the same repo with the start
  command
  `sh -c "streamlit run production/dashboard.py --server.port $PORT --server.address 0.0.0.0"`
- **Memory:** each service loads the model itself. Plan for about 1 GB per
  service; a 0.5 GB limit is too small.

## What this is

PathoTrust asks when *not* to trust a medical AI classifier: calibration,
uncertainty, out-of-distribution detection, explanation faithfulness, and
human-review triage — on histopathology (NCT-CRC-HE-100K, 100,000 tiles;
CRC-VAL-HE-7K, 7,180 locked external-test tiles; 9 classes: ADI BACK DEB LYM
MUC MUS NORM STR TUM), with a Phikon-v2 backbone and an MLP head.

v2 (frozen) already showed: accuracy 0.9447 / macro F1 0.924 on CRC-VAL,
calibration collapses under shift (ECE 0.04141 vs 0.00094 on val), and triage
still holds (review 54.01%, 397/397 errors caught, 0% error among reliable
cases).

The v3 program (10 steps, run 2026-12-07 in order, gated on a data-integrity
check) improves the *trust system around the same model*: less human review at
the same safety, shift monitoring, honest statistics, and a deployable
service.

## Headline results

- **Review rate (the real win):** the V3 trust engine cuts CRC-VAL review
  from 54.01% to 40.17% (994 fewer cases) and val review from 9.35% to
  3.35%, still catching 380/380 CRC-VAL errors with 0% error among reliable
  cases. Accuracy is unchanged (0.9471 vs 0.9447 — within noise).
- **Speed:** single report 349 ms to 7.2 ms (46.8x); batched 7.37x exact,
  21.3x with verified-approximate HNSW.
- **Shift is detectable:** KNN(k=10) separates CRC-VAL from val at AUROC
  0.886; a batch monitor alerts on 28/28 CRC-VAL batches at 2.6% false
  alarms.
- **Statistics, honestly:** MI's val lead is not significant; only KNN is
  indispensable; isotonic calibration actively harms under shift; no
  patient-level confidence interval is claimable (no patient/slide IDs
  exist).
- **Production:** a versioned FastAPI + Streamlit service, 35 tests,
  monitors wired to the shift-detection thresholds.

## Per-step results

| # | Step | Verdict | Key numbers |
|---|---|---|---|
| 1 | Data integrity & leakage | DONE — no material leakage | 0 exact dupes, 0 shared image IDs, 0 near-dup pairs (cosine > 0.99), 0 CRC-VAL x 100K pairs >= 0.98; grey zone 20 cross-split pairs (0.037%). Slide disjointness cannot be determined — val stays optimistic. |
| 2 | Advanced Trust Engine V3 | DONE — beats v2 | Val review 3.35% (v2 9.35%), 10/10 caught; CRC-VAL review 40.17% (v2 54.01%), 380/380 caught, 0% reliable error; 7 signals, 4-way decision. |
| 3 | Conformal prediction | DONE — audit-corrected | Randomised APS alpha=0.05 recommended. Corrected alpha=0.1: val coverage 0.9990 / size 1.001; CRC-VAL 0.9579 / 1.034. Split conformal fails (val 0.8914, CRC-VAL 0.633). An independent audit found a real bug in set construction (prefix-until-reaching instead of exact score inversion) and fixed code, results and report. |
| 4 | Risk-coverage optimisation | DONE | MI wins val AURC (4.36e-06) but the lead is one error's rank and unresolvable; ranking does not hold under shift (entropy/conf top on CRC-VAL). The V3 count rule beats every single-score ranking — do not replace it. |
| 5 | Distribution shift detection | DONE | KNN(k=10) AUROC 0.886; Frechet 31.5 vs 0.43, MMD 0.182 vs 0.018; batch monitor 28/28 CRC-VAL batches, 1/39 val false alarms (2.6%). Energy is useless as a shift detector (0.483). Image-corruption experiment blocked (no raw images). |
| 6 | Explainability | DONE — histology blocked | No raw tiles reachable, so no histology explanation numbers exist. Delivered: Integrated Gradients, patch occlusion, ViT attention (Grad-CAM correctly refuses ViT — no Conv2d), validated on mocks (19/19 tests), plus a frozen runnable protocol. |
| 7 | Statistical evaluation | DONE | MI's val AURC lead does not survive CIs; entropy/conf/margin tied on CRC-VAL and all significantly better than MI. Ablations: only KNN is indispensable (removing it loses 12/380 CRC-VAL errors); energy is redundant (+2.65 review points, zero unique catches); confidence contributes nothing. Isotonic fitted on calib is actively harmful (CRC-VAL NLL 0.728 vs temperature 0.246). KNN decisively best shift detector (0.886 vs Mahalanobis 0.779, DeLong z=49.9). STR F1 0.620 [0.578, 0.659] — excludes v2's 0.6853. |
| 8 | Class-specific error analysis | DONE | STR-MUS swaps are 249/380 CRC-VAL errors (65.5%). STR->MUS is confidently wrong (top-10 errors at confidence 1.0000, entropy 0; KNN flags 100/100); MUS->STR is uncertain (entropy flags 98.3%). The whole STR class is shifted. Nearest-centroid beats the head on MUS recall (0.939 vs 0.791). Calibration collapses only for STR (ECE 0.241) and MUS (0.228). |
| 9 | Inference performance | DONE | KNN was 321 ms of a 349 ms report. Exact fast path: single 349 to 7.2 ms (46.8x), batched 2.48 ms/sample at B=1024 (7.37x), 0 decision flips on val 2000. HNSW(ef=128): 0.86 ms/sample (21.3x), 2/1,000 CRC-VAL flips. A real faiss-metric bug (L2 default, 973/1,000 flips) was caught by the flip check and fixed to inner product. |
| 10 | Production & monitoring | DONE | Embedding-mode service (FastAPI + Streamlit) verified live; 35 tests; versioned artifact `pathotrust-v3-production-1.0.0`. Single report p50 12.4 ms, batch 2.30 ms/sample. Monitors reproduce #5 thresholds exactly. |

Plus the parallel **Statistical Validation & Robustness Audit**
(independent re-computation): every reported number reproduces exactly (max
abs diff 0.00, including the corrected conformal values); one small
discrepancy — prob-averaging vs logit-averaging ensemble rules disagree on
19 CRC-VAL samples (accuracy 0.94708 vs 0.94624); CRC-VAL accuracy 0.94708
[0.94150, 0.95209]; APS alpha=0.05 coverage 0.9649 [0.9606, 0.9691]; "0%
error among reliable" has an exact Clopper-Pearson upper bound of 0.086%
(n=4,296).

## Caveats — read before quoting any number

- **REPRODUCTION heads, not the frozen v2 head.** All v3 numbers come from
  MLP heads retrained from embeddings with the documented recipe. They are
  labelled REPRODUCTION throughout.
- **The production artifact is a fresh fit, not a clone of #2's heads.**
  Retraining the identical recipe/seeds does not reproduce #2's heads
  bit-for-bit (max |logit diff| 26.7; temperature 1.2180 vs 1.3098). Its
  frozen safety gate catches **402/403** CRC-VAL errors (one miss:
  MUS-TCGA-PTLDRTSS), reliable error 0.0002 — within the 1% constraint, but
  the "0% reliable error" headline does **not** transfer to it. #2's V3
  numbers and #10's production numbers are different heads and must never be
  quoted interchangeably.
- **Val is optimistic.** The 100K split is image-level, not
  slide/patient-level; the tiles come from only 86 slides and no
  slide/patient key exists, so same-slide tiles almost certainly mix across
  train/val/calib. Only CRC-VAL (a disjoint 25-patient cohort) is a clean
  generalisation estimate — and even there, tiles are clustered within 25
  patients.
- **No patient-level confidence interval is claimable.** `patient_id` is
  "unknown" for all 107,180 manifest rows. Every interval here is tile-level
  and exploratory (95% percentile bootstrap, B=2000).
- **CRC-VAL was used for frozen reporting only** — never for tuning
  thresholds or selecting methods.
- **Image-dependent work was blocked.** No raw tiles were reachable, so the
  image-corruption experiment (#5), the histology explainability comparison
  (#6), backbone/GPU profiling (#9) and image-upload serving (#10) have
  protocols/specs but no real-image numbers. Nothing was faked.
- **The public demo needs a paid tier.** A Hugging Face Space demo is blocked
  on the free plan (Gradio/Docker Spaces need PRO); the Space files are
  specified in #10. The service in `production/` runs on embedding input.

## Repo layout

- `reports/` — the 12 step reports (markdown: one per step, plus the
  conformal audit and the statistical validation audit).
- `PROGRESS.md` — the program tracker (all 10 steps DONE).
- `integrity/`, `trust_engine_v3/`, `conformal/`, `risk_coverage/`,
  `shift_detection/`, `explainability/`, `statistical_evaluation/`,
  `statistical_validation/`, `class_analysis/`, `inference_perf/`,
  `production/` — code (.py, including pytest suites) and small results
  JSONs per step.
- `results/` — the two integrity reports (JSON).
- `production/artifacts/` — the staged val demo samples (`samples_val.npz`).

Not in this repo: the model files, the `medtrust` package, embeddings and
stored logits, and the dataset manifest.

## Reproducing

Each step ships its pytest suite next to its code. Suites that need the
Phikon-v2 embeddings or stored logits will not run from this repo alone —
the data is not included here.
