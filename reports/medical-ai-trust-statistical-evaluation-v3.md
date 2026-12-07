# Medical AI Trust — Statistical Evaluation (#7)

**Date:** 2026-12-07. **Model:** 5-seed REPRODUCTION MLP ensemble on Phikon-v2 embeddings (heads retrained in #2; this step retrains nothing). **Splits:** calib 10,004 / val 10,002 / CRC-VAL 7,180 (locked test). **Code + results:** `workspace/medtrust-v3/statistical_evaluation/` (`metrics.py`, `load.py`, `calibration.py`, `ood.py`, `ablation.py`, `figures.py`, `run_statistical_evaluation.py`, `supplement_calibration.py`, `tests/`, `results/statistical_evaluation_results.json`, `results/loco_scores.npz`, `results/figures/reliability_val.png`, `results/figures/reliability_crcval.png`). **Tests:** 14/14 pass (`venv/bin/python -m pytest statistical_evaluation/tests -q`).

> **Val-optimism caveat (#1, carried on every val number in this report):** no slide/patient key exists, the 100K tiles come from only 86 slides, and the image-level split almost certainly mixes same-slide tiles across train/val/calib — so every val interval below is optimistic and tile-level. Only CRC-VAL (disjoint 25-patient cohort) is a clean generalisation estimate, and even there the tiles are clustered within 25 patients, so tile-level intervals understate uncertainty. **All intervals in this report are 95%, tile-level, exploratory — never patient-level.**

> **CRC-VAL role:** frozen reporting only. No threshold was fitted on CRC-VAL, no method was selected on it, no isotonic map was fitted on it. Bootstrap resampling of CRC-VAL below is for interval estimation (reporting), not selection — the same stance as the audit.

## 0. Headline verdicts

1. **Reliability diagrams show calibration collapsing under shift in shape, not just in ECE.** On val the model is essentially perfectly calibrated (99.7% of samples in the top bin, accuracy 0.9995 vs confidence 0.9999). On CRC-VAL it is overconfident at *every* confidence level — all 10 lower bins have accuracy below confidence (gaps −0.13 to −0.42), and even the top bin (94.2% of samples) is overconfident by 2.2 points. Temperature scaling shrinks the gaps but does not fix the shape.
2. **Temperature scaling is the right calibration; isotonic fitted on calib is actively harmful.** On CRC-VAL, temperature beats raw on all three metrics with paired CIs excluding zero (ECE −0.0040, NLL −0.065, Brier −0.0039). Isotonic is significantly *worse* than temperature on all three (ECE +0.0059, NLL +0.48, Brier +0.0056) — because calib has only 14 samples below confidence 0.9, the fitted map is a 6-point step function that sends confidence < 0.54 to exactly 0.0, zeroes the true-class probability of 127 CRC-VAL samples, and flips 63 predictions.
3. **KNN is decisively the best shift detector; the gap to Mahalanobis is real, not noise.** CRC-VAL-as-shifted: KNN AUROC 0.886 [0.881, 0.891] vs Mahalanobis 0.779 [0.773, 0.786]; paired difference 0.106 [0.102, 0.111], DeLong z = 49.9, p < 1e-100. Energy is *worse than chance* (0.483 [0.474, 0.492]). On LOCO the KNN lead is small but significant on both held classes (MUC +0.0032, p = 0.0002; STR +0.0089, p ≈ 0).
4. **#4's open questions, resolved:** MI's val AURC lead does **not** survive CIs (paired entropy−MI CI includes 0; MI is rank-1 in only 63% of resamples and rank-4 in 36% — the lead is one error's rank). Entropy's CRC-VAL lead also does **not** survive as a solo win — entropy, confidence and margin are statistically tied at the top — but entropy/conf/margin are all *significantly better* than MI under shift. The V3 count-based rule still stands: do not replace it with any ranking.
5. **Ablations revise #2's claims.** KNN is the only indispensable V3 component: removing it loses 12/380 CRC-VAL errors (reliable error 0.24%) while saving 10.2 points of review. Energy's "catches the 10th val error" does **not** survive leave-one-out — with MI present, dropping energy still catches 10/10 on val and 380/380 on CRC-VAL; energy costs +2.65 points of CRC-VAL review for zero unique catches. Confidence contributes literally nothing (removing it changes zero decisions on either split). Mahalanobis is near-dead-weight (+0.25 points review, zero unique catches).
6. **Per-class CIs (CRC-VAL):** STR accuracy 0.577 [0.528, 0.626], F1 0.620 [0.578, 0.659]; MUS accuracy 0.791 [0.758, 0.824], F1 0.749 [0.721, 0.774]. The STR F1 interval excludes v2's frozen 0.6853 — the reproduction ensemble really is worse than the frozen head on STR.

## 1. What was reused from the audit vs what is new here

The parallel Statistical Validation & Robustness Audit (`workspace/medtrust-v3/statistical_validation/`, `METHOD.md` + `results/`) is complete on disk (its report .md is still unwritten, so this step read its JSONs directly). Everything below marked **REUSED** is cited from those files, not recomputed; everything marked **NEW** was computed by this step's code.

| Topic | Audit (REUSED) | This step (NEW) |
|---|---|---|
| Headline metrics, NLL/Brier/ECE (calibrated + raw) | `verification_metrics.json` — verified vs #2 with 0.0 diff | Cross-checked by an independent loader in tests (exact match, §7) |
| Bootstrap CIs: accuracy, macro F1, NLL, Brier, ECE, per-class recall/precision | `bootstrap_cis.json` (B=2000, seeds val=0, crcval=1) | Cited for the risk-coverage verdicts (§4) and per-class cross-checks (§6) |
| AURC CIs, paired AURC differences, rank-stability | `bootstrap_cis.json` + `verification_aurc.json` | Reused verbatim for §4; point AURCs independently cross-checked from stored signals (all 12 agree to 0.0, §4) |
| Signal correlations | `correlations.json` | Cited to explain ablation redundancy (§5) |
| Per-class STR/MUS/ADI diagnostics | `classwise.json` | Recall CIs cited as cross-checks for §6 |
| V3 reliable-set error rate (Clopper–Pearson) | `bootstrap_cis.json` | Cited in §5 |
| Reliability diagrams | — (ECE only) | **NEW §2** |
| Calibration comparison (raw vs temperature vs isotonic) | temperature vs raw points only | **NEW §3** (incl. bootstrap CIs + paired tests + isotonic failure mechanism) |
| OOD comparison with CIs + paired significance test | point AUROCs only (#5) | **NEW §4-equivalent (§3 here)**: bootstrap CIs, DeLong tests, LOCO CIs |
| Risk-coverage CIs | computed by the audit, never interpreted as verdicts | **NEW §4**: the verdicts resolving #4's open questions |
| Leave-one-signal-out ablations with CIs | — (#2 did cumulative ablations, points only) | **NEW §5** |
| Per-class F1 CIs | recall/precision CIs only | **NEW §6**: F1 bootstrap CIs |

**Ensemble-rule sensitivity (audit finding, restated — it governs every number below).** The stored artifacts mix two legitimate ensemble rules: **prob-averaging** (stored `pred` = argmax of the mean of the five members' softmax probabilities; used for headline accuracy/F1/decisions) vs **logit-averaging** (softmax of the temperature-divided mean logits; used for conf/entropy/margin/NLL/Brier/ECE/conformal). They disagree on 0 calib / 1 val / 19 CRC-VAL samples: val accuracy 0.99900 (prob-avg, 10 errors) vs 0.99890 (logit-avg, 11 errors); CRC-VAL 0.94708 (380 errors) vs 0.94624 (386 errors). This report uses the stored `pred` (prob-averaging) for headline metrics, decisions and ablations, and the logit-averaging rule for conf/entropy/margin/NLL/Brier/ECE/reliability/calibration — and says which rule is in play wherever it matters. Logit-averaging numbers are a sensitivity, never substituted silently.

**Tests used (stated once, applied throughout):** nonparametric percentile bootstrap (95%, tile-level, exploratory); paired bootstrap CIs on the *same* resamples for all method-vs-method differences; exact Clopper–Pearson binomial intervals for zero-event rates; DeLong's paired AUROC test (DeLong, DeLong & Clarke-Pearson 1988; Sun & Xu 2014 formulation) as the primary significance test for AUROC differences, with the paired bootstrap CI as a cross-check (the two agree everywhere — e.g. KNN-vs-Mahalanobis SE 0.00213 DeLong vs 0.00215 bootstrap). Multiple comparisons are not corrected: each verdict names its own comparison; nothing here selects a method on CRC-VAL.

**Bootstrap sizes (justification):** B=2000 where the statistic is cheap (calibration metrics, per-class F1 — matching the audit), B=1000 where each replicate sorts/ranks ~17k scores (OOD AUROC/FPR95) or re-applies a rule (ablations). With n=7,180–10,002, the Monte-Carlo error of a 95% percentile bound at B=1000 is an order of magnitude smaller than the interval widths reported; the audit's B=2000 results reproduced here to 0.0 on point estimates and to ~0.001–0.003 on interval bounds (different seeds), which bounds the Monte-Carlo error empirically.

## 2. Reliability diagrams: calibrated vs raw, val vs CRC-VAL

15 equal-width bins on [0, 1] of max probability (the same binning as the ECE definition, so diagrams and ECE agree exactly). Bin accuracy uses the logit-averaging argmax, consistent with the probabilities. Figures: `statistical_evaluation/results/figures/reliability_val.png`, `reliability_crcval.png`.

### Val (n=10,002) — essentially perfectly calibrated, and nearly empty below the top

| Bin | n (cal) | mean conf | accuracy | gap (acc − conf) |
|---|---|---|---|---|
| [0.47, 0.53) | 1 | 0.523 | 1.000 | +0.477 |
| [0.53, 0.60) | 5 | 0.569 | 0.800 | +0.231 |
| [0.60, 0.67) | 2 | 0.628 | 1.000 | +0.372 |
| [0.67, 0.73) | 3 | 0.701 | 0.333 | −0.367 |
| [0.73, 0.80) | 1 | 0.780 | 0.000 | −0.780 |
| [0.80, 0.87) | 6 | 0.834 | 0.667 | −0.168 |
| [0.87, 0.93) | 12 | 0.906 | 1.000 | +0.094 |
| [0.93, 1.00) | 9,972 | 0.9999 | 0.9995 | −0.0004 |

99.7% of val sits in the top bin, where the model is calibrated to 4 parts in 10,000. The other 30 samples spread over 7 bins with n=1–12; their gaps (up to ±0.78) are single-sample noise, not calibration signal. ECE (calibrated) 0.00101, 95% CI [0.00048, 0.00157] (audit); raw 0.00085, CI [0.00045, 0.00157] (this step). **On val there is nothing to calibrate** — any calibration comparison on val is comparing noise (see §3: the temperature-vs-raw ECE difference on val includes zero).

### CRC-VAL (n=7,180) — overconfident at every confidence level

| Bin | n (cal) | mean conf | accuracy | gap |
|---|---|---|---|---|
| [0.33, 0.40) | 9 | 0.373 | 0.111 | −0.262 |
| [0.40, 0.47) | 5 | 0.432 | 0.200 | −0.232 |
| [0.47, 0.53) | 31 | 0.506 | 0.258 | −0.248 |
| [0.53, 0.60) | 57 | 0.567 | 0.439 | −0.128 |
| [0.60, 0.67) | 43 | 0.634 | 0.349 | −0.285 |
| [0.67, 0.73) | 46 | 0.700 | 0.565 | −0.135 |
| [0.73, 0.80) | 50 | 0.770 | 0.500 | −0.270 |
| [0.80, 0.87) | 58 | 0.837 | 0.414 | −0.423 |
| [0.87, 0.93) | 115 | 0.901 | 0.530 | −0.370 |
| [0.93, 1.00) | 6,766 | 0.9985 | 0.9766 | −0.022 |

ECE (calibrated) 0.03692, 95% CI [0.0319, 0.0410] (audit); raw 0.04097, CI [0.0364, 0.0456] (this step). **What the diagrams show under shift:** the calibration curve does not just shift — it collapses in shape. Accuracy is below confidence in *all ten* non-empty bins, including the mid-confidence bins where accuracy is 0.35–0.57 against confidences of 0.63–0.90. The top bin holds 94.2% of samples and is overconfident by 2.2 points (raw: 2.9 points). Temperature scaling helps everywhere (every bin's gap shrinks vs raw, e.g. [0.87, 0.93) from −0.508 to −0.370) but leaves the model overconfident at every level: no single temperature fitted on clean calib can fix a curve that is wrong in shape, because the shift moves the whole accuracy–confidence relationship, not just its scale. This is the same collapse v2 reported (ECE 0.04141 on its head); the reproduction ensemble reproduces it at 0.0369.

## 3. Calibration comparison: temperature vs raw vs isotonic

Methods (all fitted on calib only, evaluated on val + frozen CRC-VAL): **raw** = softmax(mean logits, T=1.0); **temperature** = softmax(mean logits, T=1.3098, fitted on calib in #2); **isotonic** = isotonic regression mapping the temperature-scaled max-probability to correctness on calib, with the remaining mass redistributed over the other classes in proportion to their original probabilities. Isotonic accuracy is judged on the isotonic vector's *own* argmax (see the failure mechanism below — the map can flip predictions). Bootstrap CIs: B=2000, tile-level.

| Split | Method | Acc | ECE [95% CI] | NLL [95% CI] | Brier [95% CI] |
|---|---|---|---|---|---|
| Val (10,002) | raw | 0.9989 | 0.00085 [0.00045, 0.00157] | 0.00589 [0.00229, 0.01047] | 0.00197 [0.00099, 0.00310] |
| Val | temperature | 0.9989 | 0.00101 [0.00055, 0.00166] | 0.00493 [0.00213, 0.00842] | 0.00193 [0.00100, 0.00297] |
| Val | isotonic | 0.9988 | 0.00077 [0.00028, 0.00142] | 0.01648 [0.00506, 0.03188] | 0.00209 [0.00102, 0.00328] |
| CRC-VAL (7,180) | raw | 0.9462 | 0.04097 [0.03636, 0.04557] | 0.31089 [0.27253, 0.34973] | 0.09071 [0.08159, 0.09949] |
| CRC-VAL | temperature | 0.9462 | 0.03692 [0.03247, 0.04141] | 0.24614 [0.21628, 0.27583] | 0.08680 [0.07815, 0.09521] |
| CRC-VAL | isotonic | 0.9472 | 0.04255 [0.03810, 0.04734] | 0.72767 [0.61886, 0.83145] | 0.09240 [0.08326, 0.10113] |

Paired differences (same resamples; negative = first method better):

| Comparison | Split | ΔECE [95% CI] | ΔNLL [95% CI] | ΔBrier [95% CI] |
|---|---|---|---|---|
| temperature − raw | val | +0.00010 [−0.00008, +0.00030] (n.s.) | −0.00095 [−0.00210, −0.00014] ✓ | −0.00005 [−0.00015, +0.00004] (n.s.) |
| temperature − raw | CRC-VAL | −0.00404 [−0.00447, −0.00355] ✓ | −0.06487 [−0.07411, −0.05616] ✓ | −0.00392 [−0.00456, −0.00328] ✓ |
| isotonic − temperature | val | −0.00026 [−0.00059, +0.00007] (n.s.) | +0.01162 [+0.00237, +0.02473] ✗ | +0.00016 [−0.00018, +0.00062] (n.s.) |
| isotonic − temperature | CRC-VAL | +0.00588 [+0.00401, +0.00786] ✗ | +0.48237 [+0.40381, +0.56615] ✗ | +0.00563 [+0.00333, +0.00784] ✗ |

**Reading:** temperature beats raw where it matters — under shift, on all three metrics, with paired CIs excluding zero; on val the ECE/Brier differences are noise and only NLL is significant. Isotonic is a split decision on val (ECE nominally better but not significantly, NLL significantly worse) and a clean loss on CRC-VAL (significantly worse on ECE, NLL and Brier). The isotonic accuracy on CRC-VAL (0.9472 vs 0.9462) is a 6-sample net effect of prediction flips (below) — chance, not a win; its ECE is computed on its own flipped argmax, so the accuracy and ECE numbers are consistent, and both are worse than temperature where it counts (NLL/Brier).

### Why isotonic fails: the fitted map is a 6-point step function

Calib has only **14 samples below confidence 0.9 and 49 below 0.99** (5 errors total), so the isotonic fit has almost nothing to learn from. The fitted map (sklearn `IsotonicRegression`, linear interpolation between fitted points) is:

| Input confidence | 0.00–0.50 | 0.55 | 0.60–0.95 | ~1.00 |
|---|---|---|---|---|
| Mapped confidence | 0.0 | 0.23 | 0.889 | 1.0 |

Consequences, measured directly:
- Any sample with calibrated confidence ≲ 0.54 gets its predicted class mapped to **exactly 0.0**; the remaining mass is redistributed to the other classes, so the prediction **flips** to the runner-up class. Flips: **3 on val, 63 on CRC-VAL**.
- Any sample whose confidence maps to exactly 1.0 gets zero remaining mass, so its true-class probability becomes **exactly 0** and its NLL contribution hits the −log(1e-15) = 34.5-nat clip. Samples with p(true) = 0: **4 on val, 127 on CRC-VAL** (1.8% of CRC-VAL). Those 127 samples contribute ≈ 127 × 34.5 ≈ 4,386 nats — **84% of the isotonic CRC-VAL NLL total (5,224)**; on val the 4 such samples are ≈ 70% of its isotonic NLL total (165). The single largest val NLL increases are +33.9, +30.2, +27.1 and +24.9 nats — three confidently-wrong errors plus one *correct* sample (conf 0.523) whose true class was zeroed by a flip.
- The map also compresses the whole mid-confidence range to 0.889, so genuinely uncertain samples (conf 0.6–0.95) are all reported at one number regardless of their true accuracy (0.35–0.57 on CRC-VAL).

**Verdict:** do not use isotonic calibration here. It is not that isotonic is a bad method in general — it is that a calib set with 5 errors and 14 low-confidence samples cannot support a nonparametric recalibration: the fitted function is degenerate in exactly the region where recalibration would matter. Temperature scaling (one parameter, fitted on the same calib) transfers better because it cannot express the pathological step. This also confirms v2's "isotonic worst NLL" finding on the frozen head, now with a mechanism and CIs.

## 4. OOD detection comparison with uncertainty

### 4.1 CRC-VAL-as-shifted (val in-dist n=10,002; CRC-VAL shifted n=7,180; stored #2 signals)

| Detector | AUROC [95% CI] | FPR95 [95% CI] |
|---|---|---|
| **KNN** | **0.8858 [0.8811, 0.8906]** | **0.4351 [0.4157, 0.4545]** |
| Mahalanobis | 0.7794 [0.7726, 0.7864] | 0.5816 [0.5656, 0.5967] |
| MSP (1 − conf) | 0.7452 [0.7376, 0.7523] | 0.7345 [0.7190, 0.7541] |
| Energy | 0.4828 [0.4737, 0.4920] | 0.9876 [0.9842, 0.9908] |

Bootstrap: B=1000, in-dist and shifted resampled separately, same draws across detectors (paired). Point AUROCs reproduce #5's detection table **exactly** (abs. diff 0.0 for KNN/Mahalanobis/energy). **Paired significance test for KNN vs Mahalanobis (the test the task asked for): DeLong's paired AUROC test** — ΔAUROC = 0.1064, SE = 0.00213, z = 49.9, **p < 1e-100**. Paired bootstrap CI for the same difference: [0.1022, 0.1107], SE 0.00215 — the two tests agree to 1%. KNN also beats MSP (DeLong Δ = 0.1407, z = 38.6, p < 1e-100) and energy (Δ = 0.4031, z = 72.4, p < 1e-100). FPR95 tells the same story in deployment terms: at 95% shifted-detection recall, KNN falsely flags 43.5% of in-dist samples vs 58.2% (Mahalanobis) and 73.5% (MSP); energy flags 98.8% — it is unusable as a shift detector here. Note energy's AUROC CI sits entirely *below* 0.5: energy is slightly but significantly *anti*-informative for this shift (higher energy ≈ more in-dist), consistent with #5's "energy useless (0.483)".

### 4.2 LOCO semantic OOD (#5's setup, CIs added here)

KNN(k=10, cosine, 10k subsample, seed 0) and Mahalanobis (Ledoit-Wolf, v2 implementation) fitted on train-minus-held-class; held class's TRAIN tiles as OOD vs VAL as in-dist. Point AUROCs reproduce #5 exactly (abs. diff 0.0). Bootstrap B=1000; DeLong test per held class.

| Held class | Detector | AUROC [95% CI] | FPR95 [95% CI] |
|---|---|---|---|
| MUC (n_held 7,116; n_fit 72,878) | KNN | 0.9482 [0.9447, 0.9516] | 0.1196 [0.1130, 0.1268] |
| MUC | Mahalanobis | 0.9450 [0.9415, 0.9484] | 0.1440 [0.1359, 0.1519] |
| STR (n_held 8,356; n_fit 71,638) | KNN | 0.9361 [0.9323, 0.9399] | 0.1431 [0.1353, 0.1502] |
| STR | Mahalanobis | 0.9272 [0.9234, 0.9313] | 0.1998 [0.1905, 0.2107] |

Paired KNN − Mahalanobis: MUC ΔAUROC = 0.0032, DeLong z = 3.67, **p = 0.0002**, paired bootstrap CI [0.0015, 0.0050]; STR ΔAUROC = 0.0089, DeLong z = 11.0, **p ≈ 0**, paired bootstrap CI [0.0074, 0.0104]. **KNN's LOCO lead is real but small** (0.3–0.9 AUROC points) — unlike on the real shift, where it is large (10.6 points). The FPR95 gaps are wider than the AUROC gaps (MUC 12.0% vs 14.4%; STR 14.3% vs 20.0%), so KNN's practical advantage at a fixed recall is larger than the AUROC difference suggests. LOCO remains an optimistic proxy for real shift (0.94–0.95 vs 0.89 on CRC-VAL), as #5 concluded.

**Energy/MSP have no LOCO column** — they are logit-based and no train logits are stored (the reproduction heads exist only as .pkl files, which this program never plain-pickle-loads). Retraining heads on train-minus-class would change the head being evaluated. This is a stated gap, not a silent omission; the CRC-VAL-as-shifted comparison (§4.1) covers all four detectors.

## 5. Risk-coverage CIs — resolving #4's open questions

**REUSED from the audit** (`bootstrap_cis.json`, B=2000, paired differences on the same resamples; rank-stability counts). Point AURCs were independently cross-checked here from the stored signals with this step's own AURC implementation: all 12 agree with the audit and with #4 to **0.0** absolute difference.

| Split | Score | AURC | 95% CI | Rank-1 fraction |
|---|---|---|---|---|
| Val (10 errors) | MI | 4.36e-06 | [1.26e-06, 8.61e-06] | 63.1% |
| Val | entropy | 6.45e-06 | [0.94e-06, 1.73e-05] | 21.0% |
| Val | conf | 6.51e-06 | [0.96e-06, 1.73e-05] | 8.8% |
| Val | margin | 6.91e-06 | [0.98e-06, 1.87e-05] | 6.6% |
| Val | v3_trust | 1.79e-05 | [3.48e-06, 4.02e-05] | 0.6% |
| Val | knn | 6.59e-05 | [1.32e-05, 1.34e-04] | 0.1% |
| CRC-VAL (380 errors) | margin | 0.004814 | [0.003854, 0.005920] | 77.2% |
| CRC-VAL | entropy | 0.004836 | [0.003859, 0.006002] | 22.8% |
| CRC-VAL | conf | 0.004845 | [0.003869, 0.005998] | 0.0% |
| CRC-VAL | MI | 0.007413 | [0.005660, 0.009757] | 0.0% |
| CRC-VAL | v3_trust | 0.007966 | [0.006777, 0.009318] | 0.0% |
| CRC-VAL | knn | 0.009378 | [0.008113, 0.010807] | 0.0% |

Paired differences (the tests that decide the questions):
- **Val, MI vs entropy:** entropy − MI = +2.08e-06, 95% CI [−1.57e-06, +9.01e-06] — **includes zero. MI's val lead is NOT established.** MI is rank-1 in 63.1% of bootstrap resamples but rank-4 in 35.6% (rank counts [1261, 14, 4, 711, 9, 1]) — the distribution is bimodal because with 10 errors the ranking turns on where one hard error lands. #4's "MI wins val but unresolvably" is **confirmed as unresolvable**: the lead is one error's rank position and no resampling of these 10 errors can resolve it.
- **Val, conf vs entropy vs margin:** all pairwise CIs include zero (e.g. conf − entropy [−1.3e-07, +3.01e-07]). The three are tied on val; only KNN is significantly worse (conf − KNN [−1.24e-04, −9.31e-06]) and MI is significantly better than v3_trust (MI − v3_trust [−3.38e-05, −9.43e-07]).
- **CRC-VAL, entropy vs conf vs margin:** conf − entropy [−1.39e-05, +3.37e-05] and entropy − margin [−3.38e-05, +8.21e-05] both include zero — **the three are statistically tied at the top**. Margin is rank-1 in 77.2% of resamples and entropy in 22.8%, but the paired intervals say the "lead" is noise: **entropy's CRC-VAL lead does not survive as a solo win; it survives as a three-way tie.** (Note #4's table listed entropy first by 1e-05; margin is actually the smallest point estimate — the ordering among the three is arbitrary at this resolution.)
- **CRC-VAL, entropy vs MI:** entropy − MI = −0.00259, 95% CI [−0.00406, −0.00171] — **excludes zero: entropy is significantly better than MI under shift.** MI is also significantly worse than conf and margin (same pattern). **MI's val lead does not transfer — it reverses.**
- **KNN and v3_trust:** KNN is significantly worst on both splits; v3_trust is 4th on both and significantly worse than conf/entropy/margin on CRC-VAL (e.g. conf − v3_trust [−0.00390, −0.00245]).

**Verdict on #4:** the ranking does not hold under shift, and now that is a tested statement rather than a point-estimate observation. The V3 count-based rule (union of rejections) is **not** replaced by any ranking: it achieves 0 errors at 96.65% val coverage and 59.83% CRC-VAL coverage, beating every single-score ranking at its own coverage (#4 §3.5, unchanged by these CIs). For completeness, the V3 reliable-set error rate is 0 on both splits with exact Clopper–Pearson 95% intervals **[0, 0.00038] (val, n=9,667)** and **[0, 0.00086] (CRC-VAL, n=4,296)** (audit).

## 6. Trust Engine component ablations with CIs (leave-one-signal-out)

**NEW.** Each variant's thresholds were re-fit on calib under #2's exact procedure (`trust_engine_v3.thresholds.fit_thresholds`, same ≤ 0.01 accepted-set-error constraint, same q grid {90, 92.5, 95, 97.5, 99} — every variant chose q=99). Bootstrap: thresholds frozen, evaluation set resampled, B=1000; paired differences vs the full rule use the same resamples. "Errors caught" bootstrap counts reflect resample composition (each resample contains ~10 val / ~380 CRC-VAL errors on average); the paired *fractions* are the comparative quantity.

| Variant (dropped) | Val review [95% CI] | Val caught | CRC-VAL review [95% CI] | CRC-VAL caught | Paired Δ review vs full (val / CRC-VAL) |
|---|---|---|---|---|---|
| **full V3 (7 signals)** | **3.35% [3.01, 3.69]** | **10/10** | **40.17% [39.09, 41.32]** | **380/380** | — |
| minus conf | 3.35% [3.01, 3.69] | 10/10 | 40.17% [39.09, 41.32] | 380/380 | 0.0000 [0, 0] / 0.0000 [0, 0] |
| minus entropy | 3.34% [3.00, 3.68] | 10/10 | 40.13% [39.05, 41.28] | 379/380 | −0.01 pts (n.s.) / −0.04 pts (n.s.) |
| minus margin | 3.34% [3.00, 3.69] | 10/10 | 40.13% [39.05, 41.24] | 380/380 | −0.01 pts (n.s.) / −0.04 pts (n.s.) |
| minus MI | 3.31% [2.97, 3.66] | 10/10 | 40.13% [39.05, 41.27] | 380/380 | −0.04 pts [−0.08, −0.01] / −0.04 pts (n.s.) |
| minus KNN | 2.84% [2.52, 3.15] | 10/10 | 30.03% [28.98, 31.09] | 368/380 | −0.51 pts / −10.17 pts [−10.86, −9.50] |
| minus Mahalanobis | 2.93% [2.61, 3.25] | 10/10 | 39.92% [38.86, 41.03] | 380/380 | −0.42 pts / −0.25 pts [−0.38, −0.14] |
| minus energy | 2.92% [2.60, 3.27] | 10/10 | 37.52% [36.49, 38.62] | 380/380 | −0.43 pts / −2.65 pts [−3.04, −2.27] |

Paired errors-caught-fraction differences vs full: every variant is 0.000 [0, 0] on val; on CRC-VAL only minus-KNN differs (−0.031 [−0.051, −0.015]) and minus-entropy (−0.003 [−0.008, 0.000], includes zero).

**Component verdicts (unique contribution = what breaks when the signal is removed from the full rule):**
- **KNN — indispensable.** The only removal that breaks the zero-reliable-error guarantee: minus-KNN catches 368/380 on CRC-VAL, leaving 12 errors in the reliable set (reliable error 0.24%, n_reliable=5,024 — above the full rule's Clopper–Pearson upper bound of 0.086%). It saves 10.17 points of review, but that saving is bought with missed errors. On val it looks free (still 10/10, −0.51 pts) — **val cannot see KNN's value; CRC-VAL can.** This is the single most important ablation result.
- **Entropy — one unique catch.** Minus-entropy misses 1/380 CRC-VAL errors (reliable error 0.02%); the paired caught-fraction CI just includes zero, so the unique catch is suggestive, not established — but entropy is the only uncertainty signal with any unique CRC-VAL catch.
- **Energy — redundant in the full rule (revises #2).** #2's cumulative ablation showed adding energy (to a rule *without* MI) catching the 10th val error. Leave-one-out shows the other side: with MI present, dropping energy still catches 10/10 on val and 380/380 on CRC-VAL. The confidently-wrong LYM→NORM error is caught by MI *and* energy; either alone suffices. Energy costs +2.65 points of CRC-VAL review (+0.43 val) for zero unique catches. It is redundancy, not capability — keep it only if redundancy against a future MI failure is worth 2.65 points of review.
- **MI — strongest solo detector, redundant in the union.** MI alone flags 1.28% of val and catches 10/10 (entropy 9/10, margin 9/10, energy 6/10, KNN 3/10, Mahalanobis 2/10, conf 0/10 — #2's `analysis.json`, cited). In the full rule its removal costs nothing in catches and saves 0.04 points. Same pattern as energy: solo strength ≠ marginal value in a union-of-rejections rule.
- **Margin — redundant.** Same profile as MI (removal saves 0.04 points, zero catches lost). Expected from the audit's correlations: conf/entropy/margin are nearly collinear (Spearman |ρ| ≈ 0.999), so the three uncertainty signals largely re-trigger on the same samples.
- **Mahalanobis — near-dead-weight.** Removal saves 0.42 points (val) / 0.25 points (CRC-VAL) of review with zero catches lost on either split. It is the weakest OOD detector here by every other measure too (LOCO, §4; #5). Its only defence is redundancy with KNN.
- **Confidence — contributes literally nothing.** Minus-conf produces *identical* decisions on both splits (paired difference exactly 0.0000, same review, same catches). The conf threshold (0.518) never binds given the other signals: every sample it would flag is already flagged by entropy/margin/MI. It is dead code in the rule as fitted — removable with zero measured effect (though removing it also removes the v2-method conf threshold from the fit, so the "removal" is a simplification, not a risk).

**Net:** the full rule's 3.35% val / 40.17% CRC-VAL review buys its zero-reliable-error guarantee almost entirely through KNN (+10.17 points of CRC-VAL review over the no-KNN variant) plus entropy's single unique catch. The other five signals together buy redundancy: they cost ~3.0 points of CRC-VAL review (2.65 energy + 0.25 Maha + 0.04 MI + 0.04 margin + 0.0 conf; leave-one-out savings don't sum exactly because the rule is a union with overlaps) and catch zero additional errors on either split *as currently fitted*. Whether that redundancy is worth keeping is a deployment judgement for #10, not a statistical finding — but the price is now quantified with CIs.

## 7. Per-class CIs for the weakest classes (STR, MUS) on CRC-VAL

**NEW F1 CIs** (B=2000 bootstrap on the full split); recall/precision CIs cross-checked against the audit's `bootstrap_cis.json` (agreement to ~0.001–0.003, different seeds). Accuracy per class = recall. All numbers below use the stored `pred` (prob-averaging).

| Split | Class | n | Accuracy [95% CI] | F1 [95% CI] | Precision [95% CI] |
|---|---|---|---|---|---|
| CRC-VAL | **STR** | 421 | **0.577 [0.528, 0.626]** | **0.620 [0.578, 0.659]** | 0.669 [0.622, 0.716] |
| CRC-VAL | **MUS** | 592 | **0.791 [0.758, 0.824]** | **0.749 [0.721, 0.774]** | 0.711 [0.676, 0.744] |
| CRC-VAL | ADI (ref) | 1,338 | 0.957 [0.945, 0.968] | 0.978 [0.972, 0.984] | 1.000 [1.000, 1.000] |
| Val | STR | 1,045 | 0.998 [0.995, 1.000] | 0.999 [0.997, 1.000] | 0.999 [0.997, 1.000] |
| Val | MUS | 1,354 | 1.000 [1.000, 1.000] | 0.999 [0.998, 1.000] | 0.999 [0.996, 1.000] |

STR on CRC-VAL: 178/421 wrong (42.3% error rate). Its F1 interval [0.578, 0.659] **excludes v2's frozen STR F1 of 0.6853** — the reproduction ensemble is genuinely worse than the frozen head on STR (same test set, different heads; v2's number is a point estimate without its own interval, so this is a comparison of an interval against a point, not a paired test — but the gap is 0.026+ beyond the interval's upper end). MUS F1 [0.721, 0.774] contains v2's 0.7241 — no significant difference there. The val intervals show how misleading val is for these classes: STR val accuracy [0.995, 1.000] vs CRC-VAL [0.528, 0.626] — same class, same head, a ~40-point gap that is all shift (plus val optimism). Any claim about STR/MUS must quote the CRC-VAL interval, never the val one.

## 8. Limitations

1. **Val optimism (#1):** every val interval is optimistic (same-slide mixing) and every val comparison with 10 errors is underpowered. The val ablation table above is mostly a record of what val *cannot* distinguish; the CRC-VAL columns carry the weight.
2. **Tile-level intervals only.** No patient/slide IDs exist, so cluster resampling is impossible (audit `verification_metadata.json`). CRC-VAL tiles cluster within 25 patients; the effective sample size is smaller than 7,180 and the intervals understate uncertainty for new patients/hospitals. Nothing here is a patient-level interval.
3. **CRC-VAL comparisons are descriptive, not selective.** No method was selected on CRC-VAL; the "winners" named here (temperature, KNN, entropy/conf/margin tie) were not chosen by these comparisons. A future selection step would need a fresh held-out set or a multiplicity correction.
4. **Isotonic verdict is conditional on this calib set.** A larger/harder calib set with real low-confidence mass would support a non-degenerate isotonic map. The finding is "do not fit isotonic on *this* near-perfect calib set", not "isotonic never works".
5. **LOCO energy/MSP missing** (§4.2): not computable from stored artifacts without retraining heads. The CRC-VAL-as-shifted table covers all four detectors instead.
6. **Ablation CIs condition on fitted thresholds.** Thresholds are frozen at their full-calib fits inside the bootstrap; threshold uncertainty itself (calib has only 5 errors) is not propagated. The q=99 choice is weakly identified (every q in the grid satisfied the calib constraint — #2 §3.2).
7. **DeLong p-values are asymptotic.** With n_in=10,002 / n_out=7,180 (shifted) and n_out=7,116–8,356 (LOCO), the normal approximation is comfortable; the paired bootstrap CIs (no asymptotics) agree with DeLong everywhere, which is the operative check.
8. **ECE is a 15-bin summary.** The diagrams (§2) show the bin-level story ECE compresses; the top-bin dominance means ECE is mostly a top-bin statistic on val.

## 9. Compute used

- VM: ~1.5 shared CPUs, ~6 GB RAM (7.9 GB total, other agents competing), no GPU. `OMP_NUM_THREADS=4`.
- Final runner run: **54.9 s** (LOCO scores cached from the first full run); first full run ≈ 10 min, dominated by LOCO Mahalanobis scoring (~4–5 min per held class, as in #5). Two failed runs preceded it (a KeyError on #4's missing `margin` key and a cache-key bug — both fixed, no results affected; the LOCO cache added after the first failure is what made reruns cheap).
- Memory peak: loading train+val embeddings (90k × 1024 float32 ≈ 370 MB) plus float64 Mahalanobis fits; no OOM.
- Tests: 14/14 pass in ~2.3 s (synthetic-data unit tests + loader-vs-audit cross-checks). The DeLong implementation is validated three ways in tests: AUROC matches sklearn to 1e-9, identical detectors give p=1, and the DeLong SE agrees with a 200-replicate bootstrap SE within a factor of 2.

## 10. Files and reproducibility

- `statistical_evaluation/metrics.py` — accuracy/macro-F1/per-class PRF, NLL/Brier/ECE + reliability bins, AURC, Mann–Whitney AUROC/FPR95, percentile + Clopper–Pearson CIs, DeLong paired AUROC test.
- `statistical_evaluation/load.py` — read-only loaders for logits/signals/audit JSONs.
- `statistical_evaluation/calibration.py` — isotonic fit/apply (max-prob map + proportional redistribution).
- `statistical_evaluation/ood.py` — CRC-VAL-as-shifted scores + paired bootstrap; LOCO raw-score computation (v2 `medtrust.ood` classes, read-only).
- `statistical_evaluation/ablation.py` — leave-one-signal-out via #2's `fit_thresholds` (reused, not copied) + frozen-threshold bootstrap.
- `statistical_evaluation/figures.py` — reliability diagrams.
- `statistical_evaluation/run_statistical_evaluation.py` — the runner (seeds: calib-boot 100/101, OOD-boot 10, LOCO-boot 20, ablation-boot 30/31, F1-boot 40/41; paired isotonic-boot = calib-boot + 1000).
- `statistical_evaluation/supplement_calibration.py` — isotonic mechanism diagnostics + paired temperature-vs-raw (B=2000, seeds 110/111), appended to the same results JSON.
- `statistical_evaluation/results/statistical_evaluation_results.json` — all numbers in this report. `results/loco_scores.npz` — cached LOCO KNN/Mahalanobis scores (MUC/STR × in/held).
- Reproduce: `cd workspace/medtrust-v3 && venv/bin/python -m pytest statistical_evaluation/tests -q && venv/bin/python -m statistical_evaluation.run_statistical_evaluation` (≈1 min with the LOCO cache; delete `results/loco_scores.npz` to redo LOCO from scratch, ≈10 min).
