<div align="center">

![PathoTrust Sentinel system architecture](assets/pathotrust-architecture.png)

# PathoTrust Sentinel

### Trust, Reliability & Human-in-the-Loop Triage for Medical AI

**Building Medical AI that knows when not to trust its own predictions.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)]()
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20Site-0B0D0F?logo=railway&logoColor=white)](https://pathotrust-sentinel-production.up.railway.app/)
[![Model](https://img.shields.io/badge/Model-Hugging%20Face-FFD21F?logo=huggingface&logoColor=black)](https://huggingface.co/abdo7800/pathotrust-v3/tree/main)

</div>

---

## Overview

High-performing medical image classifiers can still make confident mistakes when they encounter uncertain samples or data from a different distribution. In clinical-facing workflows, a prediction should therefore be accompanied by evidence about its reliability—and the system should know when to defer to a human reviewer.

**PathoTrust Sentinel** is a trust and reliability layer for histopathology AI. It evaluates model predictions using calibration, uncertainty, out-of-distribution (OOD) detection, class-specific risk signals, and human-review triage. It also provides a versioned inference service, monitoring interfaces, and a read-only AI assistant for exploring backend-generated results.

The project is evaluated on the **NCT-CRC-HE-100K** training dataset and the locked **CRC-VAL-HE-7K** external test cohort, covering nine tissue classes.

> **Research prototype — not a medical device.** It is not intended for diagnosis or to replace qualified medical professionals.

## System Architecture

![PathoTrust Sentinel system architecture](assets/pathotrust-architecture.png)

The architecture separates the predictive model from the trust layer:

1. **Input and representation:** histopathology tile embeddings are supplied to the inference pipeline. Image upload is verified live: an uploaded tile returns the same trust report as the local run, and the known JPEG-vs-TIFF encoding shift is correctly flagged by the KNN/Mahalanobis OOD signals.
2. **Classification:** an MLP head produces nine-class probabilities from Phikon-v2 embeddings.
3. **Trust assessment:** the trust engine combines multiple reliability signals and applies a four-way decision policy.
4. **Decision support:** the system returns a prediction and trust report, and routes uncertain or shifted cases for human review.
5. **Serving and monitoring:** FastAPI exposes the service; the web interface and optional Streamlit dashboard support review and monitoring. A read-only LangGraph chatbot calls backend tools.
6. **Validation:** versioned artifacts are checked against pinned SHA-256 hashes; automated tests and batch monitoring support operational checks.

*Conformal prediction is included in the research/evaluation code. RAPS is not currently served by the production API.*

## Key Results

### Trust and triage

| Metric | Result |
|---|---:|
| CRC-VAL review rate, V2 baseline | 54.01% |
| CRC-VAL review rate, V3 trust engine | **40.17%** |
| Reduction in cases sent for review | **994 fewer cases** |
| CRC-VAL errors caught by the V3 research evaluation | **380 / 380** |
| Observed error among cases marked reliable in that evaluation | **0%** |
| Validation-set review rate | 3.35% (V2: 9.35%) |

### Detection and inference

| Metric | Result |
|---|---:|
| KNN OOD / distribution-shift AUROC | **0.886** |
| Single-report latency, research benchmark | 349 ms → 7.2 ms |
| Single-report speed-up, research benchmark | **46.8×** |
| Batched exact-path speed-up | 7.37× |
| Batched verified-approximate HNSW speed-up | 21.3× |

These figures refer to specific experiments and artifacts described in the repository reports. They are not interchangeable across the research reproduction heads and the separately built production artifact.

## What the System Includes

- **Trust Engine V3:** multi-signal reliability assessment and four-way triage.
- **Calibration and uncertainty:** temperature calibration and uncertainty-based signals.
- **OOD and shift detection:** KNN-based detection, statistical comparisons, and batch monitoring.
- **Conformal prediction research:** APS and split-conformal evaluation, including an independently audited correction.
- **Risk–coverage analysis:** evaluation of selective prediction and human-review trade-offs.
- **Class-specific error analysis:** investigation of confusion patterns and class-dependent calibration failures.
- **Explainability utilities:** Integrated Gradients, patch occlusion, and ViT attention tooling, with documented limitations where raw tiles are unavailable.
- **Inference optimization:** exact and approximate nearest-neighbour paths with decision-flip checks.
- **Production service:** versioned FastAPI service, health endpoint, optional API-key protection, and monitoring.
- **Web experience:** bilingual English/Arabic interface for single-case trust reports, staged batch review, and monitoring.
- **Medical AI chatbot:** read-only LangGraph agent using Groq-backed language generation and backend tools for classification, trust assessment, similar training cases, reports, analytics, and report search.

## Dataset and Model

| Component | Description |
|---|---|
| Training data | NCT-CRC-HE-100K |
| External evaluation | CRC-VAL-HE-7K |
| Classes | ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM |
| Feature backbone | Phikon-v2 |
| Classifier | MLP classification head |
| External cohort | 7,180 locked CRC-VAL tiles |

The repository contains research code, reports, small result files, and staged validation demo samples. The production model artifacts, `medtrust` package, embeddings, stored logits, and dataset manifest are hosted separately and are not committed to this repository. The Docker build retrieves the required production artifacts and verifies their SHA-256 hashes against `production/config.yaml`.

## Repository Structure

```text
pathotrust-sentinel/
├── class_analysis/          # Class-specific error analysis
├── conformal/               # Conformal prediction experiments
├── embedder/                # Separate image-embedding service
├── explainability/          # Explainability methods and tests
├── frontend/                # Web interface assets
├── inference_perf/          # Inference optimization benchmarks
├── integrity/               # Data integrity and leakage checks
├── production/              # FastAPI service, dashboard, config and tests
├── reports/                 # Research reports and independent audits
├── results/                 # Compact experiment outputs
├── risk_coverage/            # Selective prediction analysis
├── shift_detection/         # OOD and distribution-shift detection
├── statistical_evaluation/  # Statistical comparisons and ablations
├── statistical_validation/  # Independent reproduction and validation
├── trust_engine_v3/         # V3 trust engine
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── PROGRESS.md
```

## Running the Production API

The production service is designed to run from the repository's Docker configuration. The Docker build downloads the separately hosted production artifacts; ensure the configured artifact repository is accessible.

```bash
git clone https://github.com/abdo7820/pathotrust-sentinel.git
cd pathotrust-sentinel

docker build -t pathotrust-sentinel .
docker run --rm -p 8000:8000 \
  -e PORT=8000 \
  pathotrust-sentinel
```

Then open:

- `http://localhost:8000/` — bilingual web interface
- `http://localhost:8000/health` — health check

The service listens on the `PORT` environment variable. If you use Docker Compose, review `docker-compose.yml` and `production/config.yaml` before starting.

### Optional environment variables

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Enables the chatbot's Groq connection |
| `CHAT_PASSWORD` | Optional; chat works with `GROQ_API_KEY` alone and a password is enforced only when one is set |
| `GROQ_MODEL` | Optional chat model; defaults to `openai/gpt-oss-120b` |
| `API_KEY` | Optional protection for prediction and monitoring endpoints via `X-API-Key` |
| `EMBEDDER_URL` | Optional URL for the separate image-embedding service |
| `EMBEDDER_TOKEN` | Shared authentication token for the embedding service |

The chatbot is enabled when `GROQ_API_KEY` is configured; a password is enforced only when `CHAT_PASSWORD` is set. Do not submit patient-identifiable information: chat questions are logged to `production/logs/chat.jsonl` and sent to the configured model provider.

### Optional image-upload service

Image upload requires a separate service built from `embedder/Dockerfile`. It requires approximately 3 GB RAM and the same `EMBEDDER_TOKEN` on both services. Phikon-v2 is distributed under Owkin's non-commercial license. Image upload is verified live: uploaded tiles return the same trust reports as local runs (for example, a DEB tile returned KNN 0.4238, Mahalanobis 3775, OOD Detection — identical to the local run). Fresh JPEG embeddings are systematically shifted from the stored TIFF training distribution (cosine 0.54–0.61 to the stored twin), and the trust engine correctly routes such cases to human review via the KNN/Mahalanobis OOD signals.

## Deployment on Railway

The repository supports a Railway deployment layout:

- **API service:** deploy this repository using the root `Dockerfile`; configure the health check path as `/health`.
- **Optional dashboard service:** deploy a second service from the same repository with the start command:

```bash
sh -c "streamlit run production/dashboard.py --server.port $PORT --server.address 0.0.0.0"
```

Each service loads its own model artifacts. Plan for approximately 1 GB RAM per service; a 0.5 GB memory limit is insufficient.

## Evaluation Notes and Limitations

Please read these caveats before interpreting or quoting results:

- **Research reproduction vs production artifact:** V3 research results use reproduction heads retrained from embeddings. The production artifact is a separate fresh fit. Their metrics must not be mixed or presented as if they came from the same model.
- **External-test discipline:** CRC-VAL was used for frozen reporting, not for tuning thresholds or selecting methods.
- **Tile-level split limitation:** the 100K split is image-level, not slide- or patient-level. Slide/patient identifiers are unavailable for the training manifest, so validation results may be optimistic.
- **Patient-level uncertainty:** confidence intervals are tile-level and exploratory; patient-level confidence intervals cannot be claimed from the available identifiers.
- **Production safety gate:** the production artifact has a separately reported result of 402/403 CRC-VAL errors caught, with one miss. The research headline of 380/380 caught errors does not transfer to this artifact.
- **Raw-image limitations:** raw tiles were not available for several image-dependent experiments. Image-corruption experiments, real-image explainability comparisons, backbone/GPU profiling, and verified image-upload serving therefore do not have real-image performance results.
- **Conformal serving:** conformal methods are evaluated in the research code; RAPS serving is not included in the production API.
- **Clinical use:** this project is a research prototype and must not be used to make clinical decisions.

## Reproducibility and Tests

Each research step includes its own code and pytest suite. Some suites require Phikon-v2 embeddings or stored logits that are not included in this public repository.

Run the relevant tests from the repository root after installing the required dependencies:

```bash
pip install -r requirements.txt
pytest
```

If a test requires an external artifact, dataset, or optional service, configure that dependency first. See the corresponding report and test module for the exact scope.

## Research Reports

The `reports/` directory contains detailed reports for the ten-step V3 program, plus the conformal audit and statistical validation audit. `PROGRESS.md` tracks the implementation status.

For a reproducible interpretation of any headline metric, consult the corresponding report and distinguish the research reproduction results from production-artifact results.

## License

This project is licensed under the [Apache License 2.0](LICENSE).

---

<div align="center">

**PathoTrust Sentinel**  
*Trust the prediction only when the evidence supports it.*

</div>
