# Distribution Shift Detection — PathoTrust v3, Improvement #5

**Date:** 2026-12-07 · **Status:** DONE (embedding-level work complete; image-level experiment BLOCKED)
**Code:** `workspace/medtrust-v3/shift_detection/` (28 pytest tests passing)
**Results:** `workspace/medtrust-v3/shift_detection/results/shift_detection.json`
**Runner log:** `workspace/medtrust-v3/shift_detection/results/run.log`

## Headline verdict

**Yes — the real CRC-VAL shift is detectable at embedding level, and cheaply.** The best single per-sample detector is the v2 KNN(k=10) cosine distance: AUROC **0.886** for shifted-vs-in-dist, and at a threshold fitted on val alone (95th percentile, i.e. 5% false alarms on in-dist by construction) it flags **49.8%** of CRC-VAL. Distribution-level metrics are far stronger: Fréchet distance train→CRC-VAL is **31.5 vs 0.43** train→val (~74× the in-dist level), and MMD(RBF) is **0.182 vs 0.018** (~10×), with the no-shift controls sitting exactly at the in-dist level. The batch monitor built on these metrics alerts on **28/28 CRC-VAL batches (100%)** at a measured **1/39 (2.6%)** false-alarm rate on val batches.

**Can corruption be distinguished from semantic OOD at embedding level? Partly, by response pattern — not by any single score.** Semantic OOD (leave-one-class-out) moves KNN and Mahalanobis together (AUROC ~0.94 both). Synthetic embedding corruptions do not: KNN-density is *blind* to norm scaling (AUROC 0.500 — cosine is norm-invariant) and Mahalanobis is *inverted* by norm shrinking (AUROC 0.043 — shrunk embeddings look more in-dist, not less). Mahalanobis is the most sensitive single corruption detector (AUROC 1.000 at Gaussian noise 0.5σ and dim-dropout 25%), KNN the least. No per-sample score covers all shift types; distribution-level MMD/Fréchet catch every corruption tested, but only at batch level. The monitoring spec therefore combines all three layers (see §6).

**Energy is useless as a shift detector here:** AUROC 0.483 (chance) for CRC-VAL vs val, and adding it to a combined rank score *hurts* (combined 0.807 vs KNN alone 0.886). Do not use energy for drift monitoring.

## Caveats (read first)

- **Val-optimism (#1):** val metrics are optimistic — same-slide tiles almost certainly mix across train/val/calib (100K tiles from 86 slides, image-level split, no slide key). Only CRC-VAL is a clean generalisation estimate. Every val-based number below carries this caveat.
- **CRC-VAL role:** used here ONLY as the shifted evaluation distribution. No threshold was fitted on it; all alert thresholds are fitted on calib (per-sample) and calib bootstrap batches (batch-level).
- **Image corruption: BLOCKED** (§7). No raw images are reachable; the pipeline is implemented and unit-tested on synthetic arrays, but no image-corruption numbers exist in this step.
- **Synthetic corruptions are a labelled proxy** (§5), not image corruption: they perturb embeddings directly and must never be quoted as image-corruption results.

## 1. Motivation and setup

v2 established that calibration collapses under shift (ECE 0.04141 on CRC-VAL vs 0.00094 on val) and that the triage rule still catches all errors — but nothing in v2 *monitors* for shift at serving time. This step answers: which metrics actually separate shifted from in-dist data, at what false-alarm cost, and what should production log and alert on (#10 wires it up).

**Data.** Phikon2 embeddings (1024-d), train 79,994 / val 10,002 / calib 10,004 / CRC-VAL 7,180. Per-sample signals reused from #2 (`signals.npz`): conf, entropy, margin, MI, KNN(k=10), Mahalanobis, energy. Reference distribution throughout is **train**; in-dist evaluation is **val** (calib for threshold fitting).

**Methods implemented** (`shift_detection/drift.py`, `detection.py`, `loco.py`, `synthetic_corruption.py`, `monitoring.py`):
- Per-dimension mean shift (standardised by train std) and std ratios.
- Fréchet distance between fitted Gaussians (full covariance; diagonal variant for small batches).
- MMD with RBF kernel, median-heuristic bandwidth, subsampled to n=2000 with a fixed seed; stability checked at n=5000 (0.178 vs 0.182 — stable). Split-half train-vs-train control reported alongside every number.
- Per-class drift: cosine distance and standardised Euclidean distance between class means.
- KNN-density: mean cosine distance to the 10 nearest train embeddings (10k fixed-seed reference subsample — justified: neighbourhoods are dense at this sample size; the v2 KNN score, distance to the 10th neighbour on the full train set, is reused from `signals.npz` for comparison).
- Score-distribution shift: two-sample KS statistic and 1-Wasserstein distance.
- Detection metrics: AUROC, FPR at 95% TPR, and false-alarm rate at the 95th percentile of val (FAR@val95).

## 2. Drift: train → val (control) vs train → CRC-VAL (shifted)

| Metric | train→val (in-dist) | train→CRC-VAL (shifted) | No-shift control |
|---|---|---|---|
| Mean \|per-dim shift\| (in train σ) | 0.0077 | **0.225** | — |
| Max \|per-dim shift\| | 0.034 | **0.987** | — |
| Dims with shift > 0.5σ | 0% | **8.0%** | — |
| Median per-dim std ratio | 0.999 | **0.923** | — |
| Fréchet distance | 0.43 | **31.51** | 0.74 (train half vs half) |
| MMD (RBF, n=2000) | 0.0179 | **0.1815** | 0.0192 (train half vs half) |
| KNN-density mean (10k ref) | 0.154 | **0.273** (+77%) | calib 0.154 |
| KNN-density p95 | 0.284 | **0.490** | calib 0.285 |

The shift is a broad mean shift (a quarter of a standard deviation per dimension on average, one dimension shifted by a full σ) plus a slight contraction (per-dim std 8% lower). Every metric separates shifted from in-dist by an order of magnitude, while the controls sit exactly at the in-dist level — the metrics are not just measuring sampling noise.

**Per-class drift** (cosine distance between train and test class means; val control in brackets):

| Class | cos dist (CRC-VAL) | std-Euclid/dim | Class | cos dist | std-Euclid/dim |
|---|---|---|---|---|---|
| DEB | 0.307 (0.0006) | 0.560 | NORM | 0.171 (0.0006) | 0.513 |
| LYM | 0.292 (0.0007) | 0.654 | ADI | 0.161 (0.0003) | 0.496 |
| STR | 0.272 (0.0022) | 0.460 | TUM | 0.152 (0.0005) | 0.455 |
| MUC | 0.214 (0.0008) | 0.565 | MUS | 0.111 (0.0004) | 0.338 |
| BACK | 0.068 (0.0005) | 0.350 | | | |

All val controls are ≤0.0022 (cos) / ≤0.038 (Euclid) — the CRC-VAL drift is 30–500× the in-dist level per class. DEB, LYM and STR drift most; BACK least. STR is both heavily drifted *and* the weakest class on CRC-VAL (v2 F1 0.6853) — consistent with the v2 finding that its failure is texture confusion, not stain.

**Score-distribution shift** (val vs CRC-VAL; val-vs-calib control in brackets), KS statistic:

| Signal | KS | Median shift | Control KS |
|---|---|---|---|
| KNN | **0.596** | +0.116 | 0.012 |
| Mahalanobis | 0.401 | +489 | 0.007 |
| MI | 0.407 | ~0.000 | 0.010 |
| Entropy | 0.365 | +0.0001 | 0.012 |
| Energy | 0.223 | ~0.000 | 0.010 |

KNN's distribution shifts most. Note on the Wasserstein/IQR column in the JSON: it is meaningless for energy/MI/entropy because their in-dist IQR is ~0 (near-degenerate distributions in-dist), so only KS and median shift are reported here.

## 3. Detection sensitivity / false-alarm rates (val vs CRC-VAL, per sample)

| Score | AUROC | FPR@TPR95 | FAR@val95 (shifted flagged at val-95th-pct thr) |
|---|---|---|---|
| **KNN (v2, k=10)** | **0.886** | 0.435 | **0.498** |
| KNN-density (new, mean of 10) | 0.840 | 0.513 | 0.382 |
| Combined rank (KNN+Maha+Energy) | 0.807 | 0.586 | 0.299 |
| Mahalanobis | 0.779 | 0.582 | 0.269 |
| MI | 0.762 | 0.835 | 0.302 |
| Margin | 0.746 | 0.734 | 0.245 |
| Confidence | 0.745 | 0.735 | 0.243 |
| Entropy | 0.745 | 0.736 | 0.244 |
| Energy | 0.483 | 0.988 | 0.253 |

Reading: at a threshold that flags 5% of in-dist val, KNN flags half of all CRC-VAL samples; the next-best single score flags only ~27–38%. To catch 95% of shifted samples with KNN you pay a 43% false-alarm rate on in-dist — per-sample shift detection is a *weak* detector at the single-sample level, which is why the batch monitor (§6) is the real deliverable, not a per-sample flag. (For contrast, v2's error-detection AUROCs — 0.937 entropy / 0.830 OOD — are a different task: errors vs correct *within* CRC-VAL, not shifted vs in-dist.)

Two negative results worth recording: (a) the new KNN-density (mean of 10 neighbours) is *worse* than v2's k-th-neighbour distance (0.840 vs 0.886) — averaging over neighbours smooths away the signal; keep v2's KNN. (b) The combined rank score is worse than KNN alone because energy contributes noise (AUROC 0.483); a KNN+Maha-only combination was not pursued once KNN alone dominated — do not combine energy into any shift score.

## 4. Semantic OOD: leave-one-class-out (LOCO)

Protocol (v2 design): fit KNN(k=10) + class-conditional Mahalanobis on train-minus-one-class, score the held-out class's train samples vs val in-dist samples.

| Held-out class | KNN AUROC | KNN FPR95 | Maha AUROC | Maha FPR95 |
|---|---|---|---|---|
| MUC (n_held 7,116) | 0.948 | 0.120 | 0.945 | 0.144 |
| STR (n_held 8,356) | 0.936 | 0.143 | 0.927 | 0.200 |

Both detectors separate a never-seen class from in-dist data well, and — unlike on the real shift — they agree with each other here (KNN ≈ Maha). **Discrepancy note:** v2 reported LOCO KNN AUROC 0.9931 (MUC) / 0.9938 (STR) from the original Colab workflow. My numbers are lower (0.948/0.936). The v2 LOCO code is not in this workspace so the protocol difference cannot be verified directly; the two plausible causes are (1) v2's in-dist set may have been drawn from the fit set itself (train samples score ~0 distance to a reference that contains them or their same-slide neighbours, inflating AUROC), and/or (2) v2 fitted KNN on the full 80k reference vs my 10k subsample. My protocol (in-dist = val, disjoint from the reference) is the conservative one; treat 0.94, not 0.99, as the honest LOCO figure. Either way the ranking conclusion is unchanged: semantic OOD is *easier* to detect than the real CRC-VAL shift (LOCO 0.94–0.95 vs CRC-VAL 0.89 KNN), and LOCO remains an optimistic proxy for real shift — consistent with v2's LOCO-0.99 vs real-shift-0.83 gap for error detection.

## 5. Synthetic embedding-level corruption (PROXY — not image corruption)

Corruptions applied to a random 2000-row val subsample (seed 0); detection AUROC is corrupted-vs-clean-val per-sample; Fréchet/MMD are vs a 2000-row train subsample. Clean control: Fréchet **3.82**, MMD **0.017**, mean KNN-density 0.156, mean Maha 1038. (Fréchet at n=2000 carries a ~3.8 small-sample bias vs 0.43 at full sample — read config values relative to the 3.82 control, not against §2.)

| Corruption | Strength | Fréchet | MMD | AUROC KNN-density | AUROC Maha |
|---|---|---|---|---|---|
| Gaussian noise | 0.10σ | 3.93 | 0.017 | 0.516 | 0.591 |
| Gaussian noise | 0.25σ | 4.79 | 0.021 | 0.595 | 0.897 |
| Gaussian noise | 0.50σ | 9.45 | 0.045 | 0.795 | **1.000** |
| Norm scale | ×0.5 | 21.02 | 0.288 | 0.500 | **0.043** |
| Norm scale | ×2.0 | 83.90 | 0.286 | 0.500 | 0.999 |
| Mean shift | 0.5 | 3.84 | 0.019 | 0.500 | 0.503 |
| Mean shift | 1.0 | 3.89 | 0.025 | 0.501 | 0.510 |
| Dim dropout | 10% | 10.73 | 0.105 | 0.693 | 0.964 |
| Dim dropout | 25% | 19.95 | 0.155 | 0.870 | 0.999 |

(σ = per-dim train std. Fréchet/MMD read vs clean control 3.82 / 0.017.)

Findings:

- **Dose-response is clean** for noise and dim-dropout: Mahalanobis detects noise at 0.25σ (0.897) before KNN does (0.595), and both saturate by 0.5σ / 25% dropout. MMD detects every corruption at distribution level (0.045–0.29 vs 0.017 control) even when per-sample scores cannot.
- **KNN-density is blind to norm scaling (AUROC 0.500 both directions)** — expected, cosine is norm-invariant — while MMD/Fréchet catch it easily (MMD 0.29, Fréchet 21/84). This is the sharpest single demonstration that one per-sample score cannot cover all shift types.
- **Mahalanobis is inverted by norm shrinking (AUROC 0.043):** ×0.5-norm embeddings sit *closer* to the train mean than clean val, so they score as *more* in-dist. A one-sided high threshold would never flag them; a two-sided (low *or* high) Mahalanobis check would. Any production rule using Mahalanobis must be two-sided or it has a blind spot for "too typical" inputs.
- **Mean shift is undetectable at these strengths** (AUROC ~0.50 everywhere, MMD 0.019–0.025 ≈ control). Calibration note: the shift's Euclidean size is only ~strength × 0.27 (per-dim std along a unit direction), i.e. ~0.27 norm on ~8.7-norm embeddings — a very small rigid translation. This is a weak probe, not evidence that drift metrics cannot detect mean shifts: §2 shows a real mean shift of 0.225σ per dimension *is* detected (Fréchet 31.5, MMD 0.18). A larger synthetic translation would be needed to probe the per-sample floor; not pursued, since the real shift already answers the question.
- **Correction made during this step:** the first run used `X_val[:2000]`, which is ADI+BACK only (shard order is class-grouped), contaminating every train-vs-subsample metric in §5 (Fréchet ~50, MMD ~0.27 for all configs including the control). Caught by inspection, fixed to a seeded random subsample, section recomputed (`shift_detection/recompute_section_d.py`), clean control added. The per-sample AUROCs from the first run were unaffected (same-slice comparison) and are unchanged; only the Fréchet/MMD columns were wrong and are now corrected. The runner file is fixed so a rerun is correct.

**Semantic OOD vs corruption — the comparison.** Semantic OOD moves KNN and Maha *together* (both ~0.94). Corruption does not: noise moves Maha first, KNN later; norm scaling moves Maha only (one direction inverted) and is invisible to KNN; dim-dropout moves both but Maha far more. Real shift (CRC-VAL) looks like a *broad* version of the noise/dropout pattern — KNN strongest (0.886), Maha second (0.779), energy blind — not like a pure norm or translation effect. So at embedding level the three shift families are distinguishable by *which detectors fire*, but only as a pattern across detectors, never from one score. That is the design basis for §6: log all of them, alert on the combination.

## 6. Monitoring spec (thresholds fitted on calib; production wiring is #10)

**Per-sample scores** (log per sample): KNN-density (mean cosine distance to 10 nearest train embeddings) and global Mahalanobis distance (single Gaussian on train, Ledoit-Wolf). Thresholds = 95th percentile of calib:

| Score | Alert threshold (calib 95th pct) | Implied in-dist flag rate | Measured val flag rate | Measured CRC-VAL flag rate |
|---|---|---|---|---|
| KNN-density | 0.2846 | 5% each | — | — |
| Mahalanobis (global) | 1872.9 | 5% each | — | — |
| Either (union) | — | ~9.75% if independent | **6.9%** | **38.9%** |

(The union flags 6.9% of val rather than 9.75% because the two scores are correlated — the honest measured number, not the independence calculation.)

**Per-batch metrics** (batch size 256; log per batch): mean KNN-density, mean Mahalanobis, MMD(RBF) vs a fixed 512-row train subsample, diagonal-Fréchet vs train, fraction of the batch flagged by the per-sample thresholds. Batch alert thresholds = 99th percentile over 200 bootstrap batches drawn from calib:

| Batch metric | Alert threshold (99th pct of calib-batch null) |
|---|---|
| Mean KNN-density | 0.1648 |
| Mean Mahalanobis | 1107.1 |
| MMD | 0.0624 |
| Diagonal-Fréchet | 0.5916 |
| Fraction flagged | 0.1133 |

**Alert rule:** alert if **≥2 batch metrics** exceed their 99th-pct null threshold, **OR** the flagged fraction ≥ **0.20** (2× the ~9.75% no-shift union expectation).

**Measured performance** (thresholds fitted on calib only; val = in-dist check, CRC-VAL = shifted check):

| Evaluation set | Batches (n=256) | Batch alert rate |
|---|---|---|
| Val (in-dist) | 39 | **1/39 = 2.6%** (false alarms) |
| CRC-VAL (shifted) | 28 | **28/28 = 100%** |
| Synthetic proxy, Gaussian noise 0.5σ (val) | 39 | 39/39 = 100% |
| Synthetic proxy, norm ×2.0 (val) | 39 | 39/39 = 100% |

The 2.6% val batch false-alarm rate (1 batch out of 39) is consistent with the design target (~1% per metric at the 99th pct, combined over 5 metrics with a ≥2-vote rule). At 256 samples per batch the real shift is unmissable; the open question for #10 is the smallest batch that still alerts reliably (not tested here — batch size 256 was the design point, not a sensitivity study).

**What to log per batch (spec for #10):** the 5 batch metrics above + the 2 per-sample threshold counts + batch size, timestamp, and data source id. Alert payload: which rules fired. Suggested runbook: on alert, quarantine the batch for review (do not auto-block inference — the v3 triage rule already routes uncertain cases to humans), compare the batch's per-class drift profile against §2, and check upstream for scanner/stain/site changes before assuming model failure.

## 7. Image-corruption experiment — BLOCKED

No raw histology images are reachable anywhere:

- **Local workspace:** only embeddings + `manifest.csv` are staged. The manifest paths (`data/raw/NCT_CRC_HE_100K/...`) do not exist locally.
- **Google Drive (read-only check 2026-12-07):** the raw dataset exists only as split archive parts (`NCT-CRC-HE-100K.part08` … `.part27+`), not as extracted images. Extracting it means downloading ~15 GB and unpacking 100k TIFFs, which this task explicitly forbids.

**What is delivered instead:** the full corruption pipeline as code + unit tests (`shift_detection/image_corruption.py`): brightness (0.7/1.3), contrast (0.7/1.3), saturation (0.5/1.5), Gaussian noise (σ=10/25), Gaussian blur (σ=1/2 px), real JPEG round-trip (quality 75/30). All six transforms verified on synthetic arrays (shape/dtype preserved, brightness raises the mean, contrast flattens std, blur reduces high-frequency energy, JPEG changes pixels). `run_image_corruption_experiment()` returns the BLOCKED status rather than fabricating numbers.

**What is needed to unblock:** extracted raw tiles locally (or a representative sample, e.g. 2,000 val tiles) plus a phikon2 embedding extractor. Then: for each corruption × severity, re-embed the corrupted val tiles, recompute the §2 drift metrics against the clean train reference, and report AUROC/FPR95 exactly as §5 does — at which point the synthetic-proxy numbers can be replaced by real ones. The function signatures are written so the runner needs only an extractor plugged in.

## 8. Limitations

- **Val optimism (#1)** applies to every val-based number: in-dist false-alarm rates (2.6% batch, 6.9% per-sample) are measured on val, which shares slides with train; a truly disjoint in-dist set would likely show slightly higher false-alarm rates. The CRC-VAL detection numbers are clean.
- **MMD/Fréchet are batch-level only.** They are the most sensitive metrics here but cannot score a single sample; per-sample monitoring still relies on KNN/Mahalanobis, which have the blind spots documented in §5.
- **LOCO is a proxy for semantic OOD, not a guarantee:** holding out one of nine known classes is not the same as an unseen tissue type or artefact class in production.
- **The synthetic proxy is not image corruption.** Embedding-space noise/dropout/norm-scaling do not simulate stain, scanner, or compression changes. The ordering "which detector fires first" may not transfer to real image corruptions — §7 is the experiment that would settle it.
- **Batch size 256 was assumed, not optimised.** Smaller batches (e.g. 32–64, a realistic serving batch) will have noisier MMD/Fréchet and higher false-alarm rates; #10 should re-derive the batch thresholds at the deployed batch size.
- **Single backbone (Phikon2).** All drift is measured in Phikon2 embedding space; a different encoder would give different absolute numbers (relative patterns should hold).
- **Energy excluded deliberately** (AUROC 0.483); if a future head changes the logit scale, re-check energy before using it for drift.

## 9. Compute used

- VM: ~1.5 shared CPUs, ~6 GB RAM, no GPU. Peak RSS ≈ 1.6 GB (train 80k×1024 float32 ≈ 320 MB plus float64 copies for covariance/Mahalanobis).
- Full runner: ~22 min wall (LOCO Mahalanobis scoring dominates, ~4–5 min per class). Section-D recompute: ~2.3 min.
- Subsampling justifications: MMD n=2000 (checked stable at n=5000: 0.178 vs 0.182); KNN references subsampled to 10k (dense neighbourhoods; the full-train v2 KNN score is reused where it exists); Fréchet at n=2000 carries a ~3.8 small-sample bias, reported against a same-n control.

## Files

- `workspace/medtrust-v3/shift_detection/drift.py` — per-dim shift, Fréchet, MMD, per-class drift, KNN-density, score-distribution shift.
- `workspace/medtrust-v3/shift_detection/detection.py` — AUROC / FPR95 / FAR@val95, combined rank score.
- `workspace/medtrust-v3/shift_detection/loco.py` — leave-one-class-out semantic OOD (reuses v2 `ood.KNN`/`ood.Mahalanobis`, unmodified).
- `workspace/medtrust-v3/shift_detection/synthetic_corruption.py` — labelled SYNTHETIC EMBEDDING-LEVEL PROXY corruptions.
- `workspace/medtrust-v3/shift_detection/image_corruption.py` — image-corruption pipeline (code + tests; experiment BLOCKED).
- `workspace/medtrust-v3/shift_detection/monitoring.py` — `DriftMonitor`: calib-fitted thresholds, batch metrics, alert rule.
- `workspace/medtrust-v3/shift_detection/run_shift_detection.py` — runner; `workspace/medtrust-v3/shift_detection/recompute_section_d.py` — section-D recompute after the slice fix.
- `workspace/medtrust-v3/shift_detection/tests/test_shift_detection.py` — 28 tests, all passing (`venv/bin/python -m pytest shift_detection/tests/ -q`).
- `workspace/medtrust-v3/shift_detection/results/shift_detection.json` — all numbers in this report.
