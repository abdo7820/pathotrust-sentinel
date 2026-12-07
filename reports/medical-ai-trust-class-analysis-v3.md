# Medical AI Trust — Class-Specific Error Analysis (v3, #8)

**Date:** 2026-12-07. **Model:** 5-seed REPRODUCTION MLP ensemble on Phikon-v2 embeddings (heads retrained in #2; this step retrains nothing, fits nothing on CRC-VAL). **Splits:** calib 10,004 / val 10,002 / CRC-VAL 7,180 (locked test). **Code + results:** `workspace/medtrust-v3/class_analysis/` (`load.py`, `confusion.py`, `embeddings.py`, `hard_examples.py`, `uncertainty.py`, `run_class_analysis.py`, `tests/`, `results/class_analysis_results.json`, `results/tsne_crcval_subsample.npz`, `figures/*.png`). **Tests:** 13/13 pass (`venv/bin/python -m pytest class_analysis/tests -q`).

> **Val caveat (#1, carried on every val number below):** val metrics are optimistic — the image-level split almost certainly mixes same-slide tiles across train/val/calib (100K tiles from only 86 slides, no slide key exists). Only CRC-VAL is a clean generalisation estimate. Val is reported here for contrast, never as evidence on its own.

> **Two probability rules, kept apart (audit METHOD.md):** headline accuracy / F1 / predictions / V3 decisions use **prob-averaging** (stored `pred`; recomputation from stored logits matches stored `pred` exactly, 0 mismatches on val and CRC-VAL). Confidence / entropy / margin / ECE / reliability use **logit-averaging** — softmax of mean logits divided by the ensemble temperature T = 1.3098 (fitted on calib in #2).

## Headline verdict

**STR and MUS fail as a pair, not as two separate classes.** On CRC-VAL, 249 of 380 errors (65.5%) are STR↔MUS swaps: STR→MUS 129 (30.6% of all true STR) and MUS→STR 120 (20.3% of all true MUS). A third pair, ADI→MUS (58 — *all* ADI errors), makes MUS the sink for 190 false positives. The failure is **texture confusion between two embedding-space neighbours whose CRC-VAL clouds have drifted into each other** — STR is the train-space nearest neighbour of MUS (centroid distance 0.913) and vice versa, and on CRC-VAL 138 of 421 true-STR samples sit nearer the MUS train centroid than their own.

The two directions fail **differently**, and that asymmetry is the most actionable finding:

- **STR→MUS is confidently wrong and only OOD-detectable.** Median confidence 0.958; 51/129 have confidence ≥ 0.99, and the 10 highest-confidence errors in the whole test set are all STR→MUS at confidence 1.0000 with entropy 0.0000 — the model is *certain* and wrong. Entropy flags only 70.5% of them. **KNN flags 100% (129/129)** — every single STR→MUS error sits far from the train manifold. Within-class error detection for STR is the worst of any class (entropy AUROC 0.760, KNN 0.683): no single signal ranks STR errors well, because **the whole STR class is shifted, not just its errors** — 84.4% of *correctly classified* CRC-VAL STR samples also exceed the KNN OOD threshold (median KNN 0.364 vs 0.153 on val).
- **MUS→STR is uncertain and entropy-detectable.** Median confidence 0.863, entropy 0.428 (vs 0.000003 for correct MUS), MI 0.185 (vs 9e-9); entropy flags 98.3%, MI 95.8%. Within-class entropy AUROC 0.920. These are honest "I don't know" errors, not confident ones.

**Are their errors detectable? Yes — by the V3 union rule, 100%.** All 380 CRC-VAL errors are caught (380/380, as in #2), and all 47 hardest CRC-VAL examples across the five hard-example lists are caught. No single signal does it alone: confidence flags only 7.1% of CRC-VAL errors; KNN alone flags 89.5% overall but only 85.4% of MUS errors; entropy alone flags 87.6% but only 78.1% of STR errors. The union is what covers both failure modes.

**Calibration collapses only for STR and MUS.** Predicted-class ECE on CRC-VAL: STR 0.241, MUS 0.228, every other class ≤ 0.058 (global ECE 0.036). Mean confidence on predicted STR is 0.909 against 0.669 accuracy (+0.239 gap); predicted MUS 0.939 vs 0.711 (+0.228). On val both are ~0.001. Notably, *true-class* calibration is fine (mean p(true) ≈ recall for every class, gaps ≤ 0.013): the probabilities honestly spread mass over the true class, but the argmax is overconfident — the model knows STR/MUS are ambiguous in aggregate yet commits to one of them with ~0.95 confidence.

**What it is NOT:** not stain (v2's diagnostic stands — no new embedding evidence contradicts it; the failure tracks embedding-space neighbourhood, not a stain axis), not a rare-class problem (STR n=421 and MUS n=592 are mid-size; BACK n=847 is perfect), not label noise in the bulk (the confused samples sit *inside* the partner class's embedding cloud, not at random), and not a head-capacity problem specific to the MLP — a parameter-free nearest-train-centroid classifier gets MUS *better* than the head (93.9% vs 79.1% recall) while doing worse on STR (43.7% vs 57.7%), i.e. the embedding geometry itself already separates MUS, and the head's boundary in that region is worse than the geometry.

## 1. Confusion matrices

Rows = true, columns = predicted. Order: ADI BACK DEB LYM MUC MUS NORM STR TUM.

### CRC-VAL (7,180; reproduction-ensemble accuracy 0.9471, 380 errors)

| true \ pred | ADI | BACK | DEB | LYM | MUC | MUS | NORM | STR | TUM |
|---|---|---|---|---|---|---|---|---|---|
| ADI (1,338) | **1,280** | 0 | 0 | 0 | 0 | 58 | 0 | 0 | 0 |
| BACK (847) | 0 | **847** | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DEB (339) | 0 | 0 | **339** | 0 | 0 | 0 | 0 | 0 | 0 |
| LYM (634) | 0 | 0 | 0 | **633** | 0 | 0 | 1 | 0 | 0 |
| MUC (1,035) | 0 | 0 | 0 | 0 | **1,027** | 0 | 1 | 0 | 7 |
| MUS (592) | 0 | 0 | 0 | 0 | 0 | **468** | 0 | 120 | 4 |
| NORM (741) | 0 | 0 | 0 | 0 | 0 | 2 | **738** | 0 | 1 |
| STR (421) | 0 | 0 | 26 | 3 | 1 | 129 | 2 | **243** | 17 |
| TUM (1,233) | 0 | 0 | 4 | 0 | 0 | 1 | 3 | 0 | **1,225** |

Per-class CRC-VAL (reproduction ensemble; v2 frozen F1 in brackets where it differs): STR recall 0.577 / precision 0.669 / F1 0.620 [v2 0.6853 — the audit's bootstrap CI 0.578–0.659 excludes v2's number, so the reproduction is genuinely worse on STR, not noise]; MUS recall 0.791 / precision 0.711 / F1 0.749 [v2 0.7241]; ADI recall 0.957 / precision 1.000 / F1 0.978; BACK 1.000/1.000/1.000; DEB 1.000/0.919/0.958; LYM 0.998/0.995/0.997; MUC 0.992/0.999/0.996; NORM 0.996/0.991/0.993; TUM 0.994/0.977/0.985. Only three classes have >8 errors: STR (178), MUS (124), ADI (58). Everything else is essentially solved.

### Val (10,002; accuracy 0.9990, 10 errors — optimistic, see caveat)

| true \ pred | ADI | BACK | DEB | LYM | MUC | MUS | NORM | STR | TUM |
|---|---|---|---|---|---|---|---|---|---|
| ADI (1,041) | **1,041** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| BACK (1,057) | 0 | **1,057** | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DEB (1,151) | 0 | 0 | **1,150** | 0 | 0 | 0 | 0 | 1 | 0 |
| LYM (1,156) | 0 | 0 | 0 | **1,153** | 0 | 0 | 2 | 0 | 1 |
| MUC (890) | 0 | 0 | 0 | 0 | **888** | 0 | 1 | 0 | 1 |
| MUS (1,354) | 0 | 0 | 0 | 0 | 0 | **1,354** | 0 | 0 | 0 |
| NORM (876) | 0 | 0 | 0 | 0 | 0 | 1 | **875** | 0 | 0 |
| STR (1,045) | 0 | 0 | 0 | 0 | 1 | 1 | 0 | **1,043** | 0 |
| TUM (1,432) | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | **1,431** |

Val shows nothing about STR/MUS: 2 STR errors, 0 MUS errors. Every val-based claim in this report is therefore a contrast, not evidence — the failure is invisible in-distribution and only appears under shift. (Note the v2 single head's known DEB→STR val error is present here too: the single DEB error is DEB→STR.)

### Ranked confused pairs, CRC-VAL

| rank | pair | count | % of true class | % of all errors |
|---|---|---|---|---|
| 1 | STR→MUS | 129 | 30.6% | 33.9% |
| 2 | MUS→STR | 120 | 20.3% | 31.6% |
| 3 | ADI→MUS | 58 | 4.3% | 15.3% |
| 4 | STR→DEB | 26 | 6.2% | 6.8% |
| 5 | STR→TUM | 17 | 4.0% | 4.5% |
| 6 | MUC→TUM | 7 | 0.7% | 1.8% |
| 7 | MUS→TUM | 4 | 0.7% | 1.1% |
| 8 | TUM→DEB | 4 | 0.3% | 1.1% |
| — | rest (≤3 each) | 15 | — | 3.9% |

The top 3 pairs are 80.8% of all errors; the top 5 are 92.1%. **A correction to the v2 story:** v2's known failure was DEB→STR. In the reproduction ensemble DEB has *zero* CRC-VAL errors and the direction is reversed — STR→DEB (26). The DEB↔STR confusion is real but its direction is head/seed-dependent; the stable, dominant failure is STR↔MUS in both directions plus ADI→MUS. Do not cite "DEB→STR" as the failure mode without this qualification.

## 2. Signal profiles of the confused pairs (CRC-VAL)

Medians [IQR] for confused samples vs correctly classified samples of the same true class. Flag fractions use the frozen #2 thresholds (conf 0.518, entropy 0.0125, margin 0.997, MI 0.00101, KNN 0.288, Mahalanobis 2475, energy 3.04e-05).

| pair (n) | conf confused / correct | entropy confused / correct | MI confused / correct | KNN confused / correct | flagged: entropy / MI / KNN / any-V3 |
|---|---|---|---|---|---|
| STR→MUS (129) | 0.958 / 0.999 | 0.214 / 0.006 | 0.046 / 0.0002 | 0.444 / 0.364 | 70.5% / 70.5% / **100%** / 100% |
| MUS→STR (120) | 0.863 / 1.000 | 0.428 / 0.000003 | 0.185 / 0.00000001 | 0.313 / 0.269 | 98.3% / 95.8% / 85.0% / 100% |
| ADI→MUS (58) | 0.951 / 1.000 | 0.198 / 0.0002 | 0.173 / 0.00003 | 0.308 / 0.203 | 91.4% / 96.6% / 67.2% / 100% |
| STR→DEB (26) | 0.700 / 0.999 | 0.686 / 0.006 | 0.220 / 0.0002 | 0.372 / 0.364 | 100% / 100% / 100% / 100% |
| STR→TUM (17) | 0.864 / 0.999 | 0.481 / 0.006 | — | 0.430 / 0.364 | 94.1% / 94.1% / 100% / 100% |

Reading:

- **STR→MUS is the only pair where the model's probability signals mostly fail** (entropy/MI flag only ~70%) while the embedding signal never fails (KNN 100%). Median confidence 0.958 with IQR [0.755, 0.999] — a quarter of these errors are above 0.999 confidence. This is the confidently-wrong mode the V3 rule exists for, and KNN is the safety net (#7's ablation: removing KNN loses 12/380 CRC-VAL errors — these are disproportionately the STR→MUS kind).
- **MUS→STR and ADI→MUS are uncertainty-visible**: entropy/MI medians are 3–5 orders of magnitude above the correct-sample medians. Any uncertainty threshold catches them.
- **STR→DEB is the most uncertain pair** (median entropy 0.686, confidence 0.700) and the easiest to catch — everything flags 100% of it.
- **Confidence is the weakest flag everywhere**: 6.2% of STR→MUS, 7.5% of MUS→STR, 0% of ADI→MUS. Consistent with #7 (confidence contributes literally nothing to the V3 rule).
- Baseline shift: even *correct* STR samples on CRC-VAL have median KNN 0.364 (vs 0.153 on val) and median entropy 0.0064 (vs 0.00007 on val). Correct MUS: KNN 0.269 (val 0.104). The STR/MUS clouds moved, not just their errors.

## 3. Embedding visualisation

### Centroids (train reference, L2-normalised embeddings)

Nearest train-centroid neighbours per class (Euclidean distance on normalised embeddings; 0 = identical, 1.414 = orthogonal):

| class | 1st neighbour | 2nd | 3rd |
|---|---|---|---|
| STR | DEB 0.841 | TUM 0.863 | MUC 0.888 |
| MUS | STR 0.913 | TUM 0.923 | ADI 0.973 |
| DEB | STR 0.841 | MUC 0.940 | TUM 0.940 |
| ADI | STR 0.946 | MUS 0.973 | MUC 1.017 |
| MUC | STR 0.888 | DEB 0.940 | ADI 1.017 |
| NORM | TUM 0.858 | STR 0.945 | MUC 1.019 |
| TUM | NORM 0.858 | STR 0.863 | MUS 0.923 |
| LYM | NORM 1.034 | TUM 1.040 | STR 1.096 |
| BACK | ADI 1.172 | DEB 1.239 | MUC 1.286 |

STR and MUS are mutual nearest neighbours in the head's confusion graph, and STR is the nearest neighbour of *four* classes (DEB, MUC, ADI, MUS) — STR sits at the centre of the embedding space, which is why it both attracts false positives (120 MUS→STR + 26 STR→DEB is the reverse) and leaks its own samples outward. BACK is the most isolated class (nearest 1.172) and is perfect on CRC-VAL; isolation predicts robustness here.

### Centroid drift train → CRC-VAL vs train → val

| class | drift to CRC-VAL | drift to val |
|---|---|---|
| DEB | 0.774 | 0.035 |
| LYM | 0.770 | 0.035 |
| STR | 0.739 | 0.069 |
| MUC | 0.651 | 0.040 |
| NORM | 0.586 | 0.034 |
| ADI | 0.566 | 0.024 |
| TUM | 0.546 | 0.031 |
| MUS | 0.465 | 0.028 |
| BACK | 0.369 | 0.032 |

Drift alone does not explain failure: DEB (0.774) and LYM (0.770) drift *more* than STR yet score 1.000 and 0.998 recall. What matters is drift *direction*: STR's centroid moves toward MUS/TUM/DEB (its nearest neighbours), while DEB/LYM drift into empty space. STR's val drift (0.069) is also the largest, hinting STR was already the least stable class in-distribution.

### Nearest-train-centroid classifier (diagnostic, no head involved)

| class | centroid acc CRC-VAL | head recall CRC-VAL | centroid acc val | head recall val |
|---|---|---|---|---|
| STR | 0.437 | 0.577 | 0.892 | 0.998 |
| MUS | **0.939** | 0.791 | 0.964 | 1.000 |
| LYM | 0.639 | 0.998 | 0.961 | 0.997 |
| ADI | 0.984 | 0.957 | 0.987 | 1.000 |
| overall | 0.921 | 0.947 | 0.946 | 0.999 |

Two diagnostic facts: (i) the head beats pure geometry overall (0.947 vs 0.921) and on STR, but **loses to pure geometry on MUS by 15 points** — the Phikon-v2 embeddings already separate MUS well, and the MLP head's boundary in the MUS region is worse than the geometry it sits on; (ii) LYM's centroid accuracy collapses on CRC-VAL (0.639) while the head stays at 0.998 — the head has learned structure beyond the centroid that rescues LYM, so a centroid classifier is not a fix, only a probe. Where true-STR CRC-VAL samples' nearest train centroids point: STR 184, MUS 138, TUM 92, LYM 6, DEB 1 (vs val: STR 932, MUS 69, TUM 21) — a third of STR's mass has moved into MUS's neighbourhood. True-MUS: MUS 556, STR 36 (val: MUS 1305, STR 41) — MUS's own neighbourhood is comparatively intact, which is why the centroid rule does well on it and the head's MUS errors are uncertainty-visible rather than geometry-driven.

### PCA and t-SNE figures

- `class_analysis/figures/pca_crcval_by_class.png` — CRC-VAL PCA (fit on 20k stratified train subsample; PC1 13.1%, PC2 8.4% of variance — PCA captures little, as expected for 1024-d embeddings; it is shown for orientation only, not as evidence of separability).
- `class_analysis/figures/pca_crcval_errors.png` — errors sit inside/at the edge of other classes' clouds, not in empty space: STR errors (grey) scattered through the centre, MUS errors (brown) clustered bottom-right, ADI errors (blue) at right. Consistent with "confused samples look like the partner class", not "confused samples look like nothing".
- `class_analysis/figures/tsne_crcval_by_class.png` and `tsne_crcval_errors.png` — t-SNE (n=2000 subsample: all 380 CRC-VAL errors + all STR 421 + all MUS 592 + stratified rest; perplexity 30, seed 0, 14 s on CPU; coordinates in `results/tsne_crcval_subsample.npz`). **STR is fragmented into many small clusters scattered across the map**, intermingled with MUS clusters — there is no single STR region to defend. MUS forms several tight clusters. The other seven classes form compact, well-separated islands. This is the visual counterpart of the centroid table: STR has no coherent territory under shift.
- `class_analysis/figures/centroid_distances_train.png` — heatmap of the centroid distance table above.
- `class_analysis/figures/calibration_gap_by_class.png`, `entropy_correct_vs_error_crcval.png` — §5/§6 in picture form.

UMAP was not run: umap-learn is not installed, and t-SNE completed in 14 s on CPU, so installing it was unnecessary. PCA alone would have been insufficient (13% + 8% variance) — t-SNE is the visualisation that carries the claim, and its subsample is documented above.

## 4. Hard-example mining

Five orderings, top 10 each, on val and CRC-VAL; union 47 distinct CRC-VAL errors (the 5 lists overlap heavily — hard is hard by every measure). **V3 catch rate: 10/10 on every list, both splits.** Val has only 10 errors, so all five val lists are the same 10 samples.

### CRC-VAL, highest-confidence errors (the dangerous set — all STR→MUS)

| image_id | true→pred | conf | entropy | KNN | MI | V3 category |
|---|---|---|---|---|---|---|
| STR-TCGA-RGWFGYVN | STR→MUS | 1.0000 | 0.0000 | 0.470 | 0.00000 | OOD Detection |
| STR-TCGA-MLASHQND | STR→MUS | 1.0000 | 0.0000 | 0.446 | 0.00000 | OOD Detection |
| STR-TCGA-WNPQTRAR | STR→MUS | 1.0000 | 0.0000 | 0.461 | 0.00000 | OOD Detection |
| STR-TCGA-LNPMLACA | STR→MUS | 1.0000 | 0.0000 | 0.439 | 0.00000 | OOD Detection |
| STR-TCGA-VMVVPKQD | STR→MUS | 1.0000 | 0.0000 | 0.473 | 0.00000 | OOD Detection |
| STR-TCGA-WTVIFSWV | STR→MUS | 1.0000 | 0.0000 | 0.476 | 0.00000 | OOD Detection |
| STR-TCGA-TASRRHSP | STR→MUS | 1.0000 | 0.0000 | 0.455 | 0.00000 | OOD Detection |
| STR-TCGA-ELYIMDVD | STR→MUS | 1.0000 | 0.0000 | 0.441 | 0.00000 | OOD Detection |
| STR-TCGA-TNGIPEPS | STR→MUS | 1.0000 | 0.0001 | 0.490 | 0.00000 | OOD Detection |
| STR-TCGA-HVADNNVE | STR→MUS | 1.0000 | 0.0001 | 0.453 | 0.00000 | OOD Detection |

All ten are TCGA-slide STR tiles, all predicted MUS at confidence 1.0 with zero entropy and zero ensemble disagreement — and all caught *only* by KNN (0.44–0.49 vs threshold 0.288). 55/178 STR errors have confidence ≥ 0.99; 51/129 STR→MUS. This is the single most important row set in the report: **probability-based trust is blind to the dominant failure mode; embedding-distance trust is not.**

### CRC-VAL, other lists (top 5 each)

Lowest margin (all ~0.50 confidence, i.e. true coin-flips between two classes):

| image_id | true→pred | conf | entropy | margin | MI | KNN | V3 |
|---|---|---|---|---|---|---|---|
| MUS-TCGA-PFPNMCWF | MUS→STR | 0.497 | 0.734 | 0.001 | 0.371 | 0.304 | Human Review Required |
| STR-TCGA-MQQEVMDV | STR→DEB | 0.502 | 0.706 | 0.006 | 0.278 | 0.297 | Human Review Required |
| MUS-TCGA-GLSKRYRQ | MUS→STR | 0.502 | 0.728 | 0.008 | 0.344 | 0.281 | Human Review Required |
| MUS-TCGA-IRSHWVEG | MUS→STR | 0.508 | 0.709 | 0.018 | 0.338 | 0.297 | Human Review Required |
| MUS-TCGA-RFKPPCHT | MUS→STR | 0.503 | 0.764 | 0.019 | 0.195 | 0.284 | Human Review Required |

Highest KNN (all MUS→STR; the most shifted samples in the test set, KNN 0.69–0.71, Mahalanobis 7,200–8,200):

| image_id | true→pred | conf | entropy | KNN | Mahalanobis | V3 |
|---|---|---|---|---|---|---|
| MUS-TCGA-TIQNPTQD | MUS→STR | 0.777 | 0.789 | 0.710 | 7,772 | Human Review Required |
| MUS-TCGA-HWTNPISD | MUS→STR | 0.715 | 0.724 | 0.702 | 8,179 | Human Review Required |
| MUS-TCGA-CLSQHIHV | MUS→STR | 0.904 | 0.377 | 0.692 | 7,815 | Human Review Required |
| MUS-TCGA-VLYEKDMM | MUS→STR | 0.797 | 0.577 | 0.692 | 8,053 | Human Review Required |
| MUS-TCGA-STQEACCP | MUS→STR | 0.881 | 0.380 | 0.688 | 7,223 | Human Review Required |

Highest MI (top 5: 3 STR, 2 MUS; MI 0.45–0.48, entropy 0.88–1.31 — ensemble members genuinely disagree):

| image_id | true→pred | conf | entropy | MI | KNN | V3 |
|---|---|---|---|---|---|---|
| STR-TCGA-NFAESQKY | STR→MUS | 0.444 | 1.306 | 0.485 | 0.534 | Human Review Required |
| MUS-TCGA-PPSWMHQS | MUS→STR | 0.500 | 0.881 | 0.475 | 0.322 | Human Review Required |
| STR-TCGA-NCAGKDKL | STR→NORM | 0.595 | 1.130 | 0.469 | 0.533 | Human Review Required |
| STR-TCGA-SYDVCYEG | STR→MUS | 0.483 | 1.126 | 0.457 | 0.508 | Human Review Required |
| STR-TCGA-MTWCSPKP | STR→MUS | 0.523 | 1.019 | 0.449 | 0.446 | Human Review Required |

Highest entropy (top 5): MUS-TCGA-TPMMNNQG (MUS→STR, ent 1.573, KNN 0.607), MUS-TCGA-QRIFSMLR (MUS→TUM, 1.554, 0.629), STR-TCGA-ATCAQPKQ (STR→MUS, 1.538, 0.479), STR-TCGA-MITDQYIK (STR→DEB, 1.400, 0.517), STR-TCGA-VAHSYYDD (STR→LYM, 1.397, 0.496) — all Human Review Required.

**Do hard examples cluster by class? Yes, and by list.** Highest-confidence errors: 10/10 STR. Highest-KNN: 10/10 MUS. Lowest-margin: 7/10 MUS, 2/10 STR. Highest-entropy: 7/10 STR. The "hardest" set is not one population: there is a confident-STR population (KNN's job), a shifted-MUS population (KNN + entropy's job) and an uncertain coin-flip population (entropy/MI's job). Full lists (10 per ordering per split, all 7 signals) are in `results/class_analysis_results.json` under `hard_examples`.

### Val hard examples (all 10 errors; highest-confidence first)

LYM-IDQTMGWS LYM→NORM conf 0.9999 KNN 0.214 OOD Detection; LYM-MLPRDCFM LYM→NORM 0.993/0.389 Human Review; DEB-KLFAERYT DEB→STR 0.987/0.280 Human Review (the v2-known DEB→STR case, caught by uncertainty not OOD); NORM-LDRSSAYM NORM→MUS 0.964/0.420; TUM-KWRWWKLA TUM→NORM 0.934/0.210; LYM-INVAHPYT LYM→TUM 0.856/0.400; MUC-ADDEFSDH MUC→TUM 0.820/0.276; MUC-DCELDNEQ MUC→NORM 0.724/0.194; STR-QNQTAPLP STR→MUC 0.679/0.160; STR-WQLVIAKL STR→MUS 0.553/0.223. All 10 caught. Val's hardest errors are LYM/NORM/MUC — classes that are *solved* on CRC-VAL — which is one more reason val hard examples must not drive remediation.

## 5. Per-class uncertainty analysis

### Median entropy / MI / KNN, correct vs error (CRC-VAL)

| true class | entropy correct | entropy error | MI correct | MI error | KNN correct | KNN error |
|---|---|---|---|---|---|---|
| ADI | 0.0002 | 0.198 | 0.00003 | 0.173* | 0.203 | 0.308 |
| BACK | 0.00001 | — (0 errors) | — | — | 0.156 | — |
| DEB | 0.0001 | — (0 errors) | — | — | 0.319 | — |
| LYM | 0.00006 | 0.724 (n=1) | — | — | 0.211 | 0.254 |
| MUC | 0.0002 | 0.206 | — | — | 0.197 | 0.372 |
| MUS | 0.000003 | 0.437 | 0.00000001 | 0.185 | 0.269 | 0.313 |
| NORM | 0.00002 | 1.093 (n=3) | — | — | 0.225 | 0.422 |
| STR | 0.0064 | 0.371 | 0.0002 | 0.046 | 0.364 | 0.441 |
| TUM | 0.00002 | 0.177 | — | — | 0.304 | 0.405 |

\* MI medians for ADI/MUS/STR errors are in `results/class_analysis_results.json`; the pattern is the same as entropy (3–5 orders of magnitude above correct).

Two structural facts: (i) correct-sample entropy is ~0 for every class *except* STR (0.0064 — 30–300× the others): even STR's correct predictions are uncertain, i.e. the head is never comfortable with STR under shift; (ii) correct-sample KNN is elevated for STR (0.364) and DEB (0.319) — the whole classes sit far from train, errors or not.

### Within-class error-detection AUROC (correct vs error of the same true class, CRC-VAL)

| true class | n errors | entropy | MI | KNN | conf | margin |
|---|---|---|---|---|---|---|
| STR | 178 | 0.760 | 0.756 | 0.683 | 0.762 | 0.764 |
| MUS | 124 | 0.920 | 0.928 | 0.768 | 0.923 | 0.923 |
| ADI | 58 | 0.912 | 0.820 | 0.891 | 0.911 | 0.911 |
| MUC | 8 | 0.977 | 0.963 | 0.896 | 0.976 | 0.976 |
| TUM | 8 | 0.974 | 0.977 | 0.804 | 0.974 | 0.975 |
| LYM / NORM | 1 / 3 | — (too few) | — | — | — | — |

**Which classes' errors are detectable by uncertainty vs only by OOD?** MUS, ADI, MUC, TUM errors are uncertainty-detectable (entropy AUROC 0.91–0.98). **STR errors are detectable by neither alone** (best single signal 0.764) — yet the V3 *threshold* rule still catches 100% of them, because thresholding is not ranking: at the frozen thresholds, KNN flags 100% of STR errors even though its AUROC is only 0.683 (the errors sit above the threshold even though they interleave with correct samples in rank order — correct STR is *also* shifted, so rank order within STR is poor while absolute distance still separates errors from the threshold). This is the same lesson as #4 (ranking fails under shift; the count rule wins) at class level, and it is why no per-class ranking scheme should replace the V3 rule for STR.

## 6. Per-class calibration (T = 1.3098, logit-averaged probs)

Global ECE: val 0.0007, CRC-VAL 0.0358 (cf. #7: 0.0369 with the same temperature — tiny difference is the prob-averaging vs logit-averaging argmax; the conclusion is identical).

### By predicted class, CRC-VAL (signed gap = mean confidence − accuracy; >0 = overconfident)

| predicted | n | accuracy | mean conf | signed gap | ECE |
|---|---|---|---|---|---|
| STR | 363 | 0.669 | 0.909 | **+0.239** | 0.241 |
| MUS | 658 | 0.711 | 0.939 | **+0.228** | 0.228 |
| DEB | 369 | 0.919 | 0.977 | +0.058 | 0.058 |
| TUM | 1,254 | 0.977 | 0.992 | +0.016 | 0.016 |
| ADI | 1,280 | 1.000 | 0.982 | −0.018 | 0.018 |
| LYM | 636 | 0.995 | 0.996 | +0.001 | 0.004 |
| MUC | 1,028 | 0.999 | 0.995 | −0.004 | 0.004 |
| NORM | 745 | 0.991 | 0.997 | +0.006 | 0.006 |
| BACK | 847 | 1.000 | 1.000 | −0.000 | 0.000 |

On val every class has |gap| ≤ 0.004 and ECE ≤ 0.004. Under shift, **only STR and MUS lose calibration**, by ~0.23 each — essentially the entire global ECE (0.036) is STR+MUS. ADI is the only class that is *under*confident on CRC-VAL (−0.018: the model predicts ADI only when sure, and is always right when it does).

### By true class, CRC-VAL (mean p(true class) vs recall)

| true | recall | mean p(true) | gap |
|---|---|---|---|
| STR | 0.577 | 0.575 | −0.002 |
| MUS | 0.791 | 0.803 | +0.013 |
| ADI | 0.957 | 0.944 | −0.013 |
| all others | 0.992–1.000 | 0.989–1.000 | ≤ 0.004 |

The model is *honest about the true class in aggregate* — it assigns STR's true tiles a mean probability of 0.575, matching the 0.577 recall. The miscalibration is purely an argmax phenomenon: when the model does commit to STR/MUS it commits at ~0.91–0.94, far above the 0.67–0.71 hit rate of those commitments. A temperature fitted on calib cannot fix this (it is already applied, T=1.3098) because the problem is not a global scale — it is class-specific and shift-induced. Per-class temperature or a STR/MUS-specific confidence penalty would be the calibration-shaped intervention; see §8 (proposal, not implemented).

## 7. Pattern statements

### STR — "confidently wrong, shifted into MUS's territory, fragmented"

- **What kind of failure:** texture confusion with MUS (129), then DEB (26) and TUM (17) — all three are its nearest train-centroid neighbours (DEB 0.841, TUM 0.863, MUS 0.913). Under shift the STR cloud fragments (t-SNE: many small scattered clusters) and a third of its mass lands nearer the MUS centroid than its own. The head then commits to MUS at confidence 1.0 with zero entropy — 51/129 STR→MUS errors at conf ≥ 0.99.
- **Confident or uncertain?** Both populations exist, but the *dominant and dangerous* one is confident: median conf 0.958 for STR→MUS vs 0.700 for STR→DEB. STR is the only class whose errors are poorly ranked by every signal (best AUROC 0.764).
- **Shifted embeddings or in-distribution-looking?** Shifted — decisively. Correct STR on CRC-VAL sits at median KNN 0.364 (val 0.153); 84.4% of correct STR exceeds the OOD threshold. STR's errors are not outliers within a healthy class; the class itself moved.
- **What it is NOT:** not stain (v2 diagnostic stands; the failure tracks nearest-neighbour geometry, and DEB/LYM drift more yet score fine); not a small-class problem (n=421, mid-size); not fixable by confidence thresholding (flags 6–9% of STR errors); not visible in-distribution at all (val: 2 errors, F1 0.9986).

### MUS — "uncertain, pulled toward STR, but the geometry is on our side"

- **What kind of failure:** texture confusion with STR (120), almost exclusively. MUS→STR errors are honest: median entropy 0.428 vs 0.000003 for correct MUS, MI 0.185 vs 1e-8, conf 0.863 vs 1.000. Within-class entropy AUROC 0.920 — these errors *want* to be caught by uncertainty.
- **Confident or uncertain?** Uncertain. Only 13/124 MUS errors have conf ≥ 0.99, vs 55/178 for STR.
- **Shifted embeddings or in-distribution-looking?** Mildly shifted: correct MUS KNN 0.269 (val 0.104), 36.5% of correct MUS exceeds the OOD threshold — shifted, but far less than STR (84.4%). The MUS cloud stays coherent enough that a parameter-free nearest-centroid rule recovers 93.9% of MUS, beating the head's 79.1%.
- **What it is NOT:** not a MUS representation failure in the backbone — the embeddings separate MUS fine; the failure is in the head's boundary. Not a precision problem alone: MUS recall (0.791) and precision (0.711) are both bad because MUS is simultaneously losing 120 to STR and absorbing 129 STR + 58 ADI as false positives.

### ADI — implicated, not weak (recall 0.957, F1 0.978)

- All 58 ADI errors go to MUS, at median conf 0.951 — a second confidently-wrong stream into the MUS sink (11/58 at conf ≥ 0.99). ADI's centroid drift (0.566) is mid-range and ADI is STR's/MUS's neighbour (0.946/0.973). ADI is not a weak class, but it is the third contributor to MUS's 190 false positives and the reason MUS precision (0.711) is worse than its recall. Any MUS remediation must be evaluated on ADI→MUS too, not just STR↔MUS.

### DEB — direction corrected

- v2's DEB→STR does not reproduce in the 5-seed ensemble (DEB: 0 errors, recall 1.000, precision 0.919). The live direction is STR→DEB (26, the most uncertain pair in the test set, 100% flagged by every signal). Treat DEB↔STR as a bidirectional neighbourhood confusion whose direction depends on the head, not as a stable DEB failure.

## 8. Remediation proposals (controlled experiments only — nothing implemented)

No oversampling, augmentation, or class weighting was introduced. Each proposal below is a *frozen-protocol experiment* to be run by a later step, evaluated on CRC-VAL once, with the V3 rule's catch rate (380/380) as a guardrail that must not regress.

1. **STR/MUS pairwise head.** A binary STR-vs-MUS head (or a 3-way STR/MUS/ADI head, since ADI feeds the MUS sink) trained on train+val, evaluated on CRC-VAL once. Motivation: 65.5% of errors are one pair; a dedicated boundary in the pair's subspace may beat the 9-way head there. Guardrail: overall accuracy and V3 catch rate must not regress; report per-pair recall, not just macro F1.
2. **Centroid-augmented decision for MUS.** The nearest-centroid rule beats the head on MUS by 15 points (0.939 vs 0.791) while losing badly on LYM (0.639 vs 0.998). Experiment: a hybrid that trusts the centroid vote only when it disagrees with the head *and* the head's margin is small, or a learned stacker over [head probs, centroid distances]. Motivation: the embedding geometry already knows MUS. Guardrail: LYM/ADI must not regress.
3. **Class-specific confidence penalty / per-class temperature for STR and MUS.** Motivation: predicted-STR/MUS ECE ≈ 0.23 while true-class calibration is fine — the argmax is overconfident, not the probabilities. Fit per-class temperatures on calib, evaluate ECE + review rate on CRC-VAL once. This targets calibration, not accuracy.
4. **KNN-threshold review tier for STR-like samples.** Motivation: 84.4% of correct STR exceeds the current KNN threshold, so the threshold cannot separate STR errors from STR correct — but KNN flags 100% of STR errors. Experiment: a *class-conditional* OOD rule (different KNN threshold when the predicted class is STR/MUS) to cut the review rate without losing catches. Guardrail: STR error catch rate must stay 100%.
5. **Targeted data check on TCGA STR tiles.** All 10 highest-confidence errors are TCGA STR tiles. Experiment: audit whether CRC-VAL STR tiles from TCGA slides differ systematically (e.g. a slide-level effect — but #1 established no slide key exists, so this needs the raw TCGA slide IDs from the CRC-VAL source, currently unavailable). Do not pursue without that key.
6. **Do NOT pursue:** stain normalisation (ruled out by v2's diagnostic and nothing here contradicts it); global re-weighting / oversampling of STR/MUS (the failure is a boundary/geometry problem under shift, not a frequency problem — STR/MUS are mid-size classes and val shows no frequency effect); confidence-threshold tuning (flags ≤9% of STR errors); replacing the V3 rule with per-class ranking (STR ranking AUROC ≤0.764 — ranking is the wrong tool for this class).

## 9. Limitations

- **Val optimism (#1):** every val number in this report (10 errors total) is optimistic and shown for contrast only. All failure claims rest on CRC-VAL.
- **Reproduction ≠ v2 head:** this analysis uses the 5-seed reproduction ensemble (380 CRC-VAL errors, acc 0.9471), not the frozen v2 single head (397 errors, acc 0.9447). Per-class numbers differ from v2's (STR F1 0.620 vs 0.6853 — the audit CI excludes v2's value; MUS F1 0.749 vs 0.7241). Directional claims (STR↔MUS dominance, confident-STR vs uncertain-MUS) are robust to this difference — both heads agree STR/MUS are weakest — but exact counts are ensemble-specific.
- **No raw images:** as in #6, no histology tiles are reachable, so the "texture confusion" claim is an embedding-space claim (centroid neighbourhood + t-SNE fragmentation + KNN distances), not a visual one. A pathologist's read of STR-TCGA-RGWFGYVN et al. would be needed to confirm what the texture actually is.
- **AUROC with few errors:** within-class AUROCs for LYM (n=1) and NORM (n=3) are not reported (too few); MUC/TUM (n=8) are indicative only.
- **t-SNE is illustrative, not metric:** perplexity 30, seed 0; cluster shapes are not distances. All quantitative claims come from centroids / KNN / confusion counts, not from the plots.
- **PCA explains little:** PC1+PC2 = 21.5% of variance. PCA figures are orientation only.
- **MI ≈ 0 floor:** ensemble MI has a numerical floor near −4e-08 (float noise); "MI = 0.00000" in the tables means "no measurable disagreement", not exactly zero.
- **Slide-level confounding unresolvable:** #1 established no slide key exists. CRC-VAL STR's fragmentation could partly reflect slide effects (all top-10 confident errors are TCGA tiles); this cannot be tested with the data staged here.

## 10. Compute used

VM ~1.5 shared CPUs, ~6 GB RAM, no GPU. Full run 44 s: embedding load (100k train + 7,180 CRC-VAL, ~410 MB float32) + all analyses + PCA (fit on 20k stratified train subsample) + t-SNE (n=1,999, perplexity 30, 14 s). sklearn 1.9.1, numpy/pandas/scipy, torch 2.15.0+cpu (shard loading only, `weights_only=True`). umap-learn not installed and not needed. No model .pkl loaded; no retraining; CRC-VAL used for frozen reporting only.
