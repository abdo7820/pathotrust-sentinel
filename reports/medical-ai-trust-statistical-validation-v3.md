# Medical AI Trust — Statistical Validation & Robustness Audit (v3, standalone track)

**Date:** 2026-12-07 · **Status:** COMPLETE · **Code:**
`workspace/medtrust-v3/statistical_validation/` (15 pytest tests passing) ·
**Results:** `workspace/medtrust-v3/statistical_validation/results/` ·
**Method:** `workspace/medtrust-v3/statistical_validation/METHOD.md`

> **Scope note.** This is a standalone track, separate from master-prompt
> #5 Distribution Shift Detection (running concurrently in
> `shift_detection/`). It is an evaluation-only audit: no model was
> retrained, no embedding regenerated, no checkpoint modified, no
> decision logic changed. All numbers are for the 5-seed REPRODUCTION
> MLP ensemble (heads retrained from embeddings in step #2), labelled
> REPRODUCTION.
>
> **Val-optimism caveat (from #1, carried on every val-based number):**
> slide-level disjointness cannot be determined — no slide/patient key
> exists, and the 100K tiles come from only 86 slides, so the random
> image-level split almost certainly mixes same-slide tiles across
> train/val/calib. **Val metrics are optimistic; only CRC-VAL (disjoint
> 25-patient cohort) is a clean generalisation estimate.**

## Headline verdict

1. **Previously reported numbers verify exactly.** Accuracy, macro F1,
   per-class F1, V3 review rates and errors caught, all conformal
   coverage/size values (including randomised APS/RAPS), and all AURC
   values reproduce with max absolute difference **0.00** (per-class F1
   ≤ 1.1e-16, i.e. float noise) from independently written code.
2. **One real (small) discrepancy: two ensemble rules are mixed.**
   The stored `pred` is the argmax of the *mean of member
   probabilities*; the calibrated probs (and hence conf/entropy/margin,
   NLL/Brier/ECE, conformal sets) come from the *mean logits*. They
   disagree on 0 calib / 1 val / 19 crcval samples: accuracy val
   0.99900 vs 0.99890, crcval 0.94708 vs 0.94624. Headline numbers here
   use the stored pred; the other rule is reported as a sensitivity.
3. **No patient-level confidence interval is claimable.** `patient_id`
   is `"unknown"` for all 107,180 rows and no slide/patient key is
   recoverable. Every interval below is an **image-level (tile-level),
   exploratory** interval (B = 2000, 95% percentile bootstrap).
4. **On CRC-VAL, conf ≈ entropy ≈ margin as rankings** (all pairwise
   AURC differences include zero); each is significantly better than MI,
   KNN and the V3 rank-average score. **On val, nothing is resolvable**
   except "everything beats KNN" (10 errors).
5. **conf/entropy/margin are the same ranking** (Spearman |ρ| ≈ 1.00);
   KNN/Mahalanobis are strongly correlated with each other (0.82–0.89)
   and only moderately with classification uncertainty (complementary).
   **Energy's relationship to confidence collapses under shift**
   (ρ 0.86 on val → 0.06 on CRC-VAL): it becomes nearly orthogonal to
   every other signal.
6. **STR is the failure that ranking cannot fix.** On CRC-VAL, STR
   recall is 0.5772 [0.5283, 0.6225]; even the safest 50% of STR tiles
   are 21% wrong; APS α=0.05 covers STR at 0.6556, split conformal at
   0.0903. MUS is intermediate (recall 0.7905); ADI is clean (recall
   0.9567, precision 1.0000).
7. **"0% error among reliable" now has an honest bound:** exact
   Clopper–Pearson 95% upper bound 0.038% on val (n=9,667) and **0.086%
   on CRC-VAL (n=4,296)** — tile-level.

## 0. What is NOT claimable

- No patient-level or slide-level confidence interval, for any metric:
  no identifiers exist, so cluster bootstrap is impossible.
- No claim that tile-level intervals describe generalisation to new
  patients, slides or hospitals: CRC-VAL tiles are clustered within 25
  patients, so its effective sample size is smaller than 7,180 and
  tile-level intervals understate uncertainty.
- No method was selected on CRC-VAL: all CRC-VAL comparisons are
  descriptive reporting, not selection. The V3 count-based rule is
  unchanged.
- No ranking-stability result (Task F) is proof of generalisation.

## 1. Task A — Independent verification

### A1. Alignment and signal verification

- Shapes: L_calib (5, 10004, 9), L_val (5, 10002, 9), L_crcval
  (5, 7180, 9); all signal arrays match split sizes; ids unique per
  split; **ids match the manifest exactly** (0 ids in logits but not
  manifest, 0 in manifest but not logits, per split).
- Recomputed signals from the stored logits vs stored `signals.npz`:
  max |difference| = **2.21e-07** (MI; float32/64 noise). conf,
  entropy, margin, energy, pred-rule agree exactly.
- Stored T_ens = **1.309780**; `run_conformal.py` hardcodes **1.3098**.
  Sensitivity of the conformal results to this rounding: coverage
  difference ≤ 8.4e-04, size difference ≤ 1.1e-03 (≤ 6 crcval samples)
  — negligible, documented, not silently corrected.

### A2. Headline metrics (ensemble, calibrated probs unless noted)

| split | accuracy | macro F1 | errors | NLL | Brier | ECE (15-bin) |
|---|---|---|---|---|---|---|
| calib | 0.99950 | 0.99949 | 5 | 0.0016 | 0.0008 | 0.00051 |
| val | 0.99900 | 0.99895 | 10 | 0.0049 | 0.0019 | 0.00101 |
| crcval | 0.94708 | 0.91945 | 380 | 0.2461 | 0.0868 | 0.03692 |

- Accuracy / macro F1 / per-class F1 reproduce the claimed
  `analysis.json` values **exactly** (abs diff 0.00; per-class F1 max
  1.11e-16). NLL / Brier / ECE have no claimed counterpart in
  `analysis.json`; they are fresh here. Raw (T=1.0) ECE: val 0.00085,
  crcval 0.04097 — temperature scaling slightly *worsens* val ECE
  (+0.00016, within noise) and improves crcval ECE (−0.00405). The
  frozen v2 ECE (0.00094 val / 0.04141 crcval) is a different head and
  is not directly comparable.
- **Discrepancy 1 — two ensemble rules (see §0 of METHOD.md).**
  Stored `pred` = argmax of mean member *probabilities*;
  calibrated probs = softmax of mean *logits*. Disagreement: 0 calib /
  1 val / 19 crcval samples. Accuracy under logit-averaging: val
  0.99890 (11 errors), crcval 0.94624 (386 errors), vs headline
  0.99900 / 0.94708. The difference is 1–6 samples, but it means the
  headline accuracy and the calibrated probabilities are not the same
  ensemble rule, and this was not documented in #2. All headline
  numbers in this audit use the stored pred; logit-averaging is the
  reported sensitivity.

### A3. V3 decision recheck

Replicated 4-category rule (thresholds from `decide.json`, fitted on
calib) applied to the stored signals. Review rates and errors caught
reproduce **exactly**: val review 0.0335, 10/10 caught, reliable
9,667 with 0 errors; crcval review 0.4017, 380/380 caught, reliable
4,296 with 0 errors. Category counts and per-category errors match
`decide.json` / `crcval.json` exactly.

### A4. Conformal recheck (independent implementation)

Fresh implementation of the corrected construction (exact inversion +
argmax guard; Romano et al. 2020 Alg. 1, Angelopoulos et al. 2021
Eq. 4), with the RNG protocol replicated exactly (fresh
`default_rng(0)` per method/α; fit consumes calib draws, then predict
calib → val → crcval). **Every method × α × split reproduces exactly
(abs diff 0.00)**: split / APS / RAPS / deterministic-APS, calibrated
and raw, coverage and mean size and qhat — including the randomised
APS/RAPS sets. This independently confirms the post-audit corrected
implementation. Per-class coverage also reproduces (max diff 0.00).

### A5. AURC recheck

All AURC values reproduce `risk_coverage_results.json` with max abs
diff **0.0** (ens and seed-0, val and crcval, all five scores).

## 2. Task B — Cluster-aware uncertainty: metadata verdict

| item | result |
|---|---|
| manifest rows | 107,180 |
| `patient_id` unique values | `"unknown"` only (all 107,180 rows) |
| samples without identifiers | 107,180 (100%) |
| unique patients recoverable | 0 |
| unique slides recoverable | 0 |
| slide info in `path` | none (`data/raw/<DATASET>/<CLASS>/<id>.tif`) |
| CRC-VAL ids | `<CLASS>-TCGA-<8 chars>`; `TCGA` is a source tag, not a barcode (real barcodes look like `TCGA-AA-XXXX-01A`) |
| suffixes shared 100K × CRC-VAL | 0 |
| suffix in more than one class | 0 |
| cluster IDs per split (train/val/calib/crcval) | none usable |

**Verdict: patient-level and slide-level bootstrap are impossible.**
Task B2/B3 therefore report image-level (tile-level) bootstrap only,
labelled exploratory throughout. The 100K is known from the literature
to come from 86 slides and CRC-VAL from 25 patients, but without a
tile→patient/slide mapping no cluster-respecting resampling can be
constructed, and no IDs were inferred from filename patterns.

## 3. Task C — Confidence intervals

Protocol: nonparametric percentile bootstrap, B = 2000 replicates,
95% level, tile-level resampling (val RNG seed 0, crcval RNG seed 1),
`rng.integers(0, n, n)` per replicate in order (regenerable). All
intervals are **exploratory** (see §0). Zero-event rates use the exact
Clopper–Pearson interval instead (percentile bootstrap is degenerate
at 0 events). Conformal CIs use the frozen qhat; only the evaluation
set is resampled.

### Classification and calibration metrics

| metric | val point | val 95% CI | crcval point | crcval 95% CI |
|---|---|---|---|---|
| accuracy | 0.99900 | [0.99840, 0.99960] | 0.94708 | [0.94150, 0.95209] |
| macro F1 | 0.99895 | [0.99827, 0.99957] | 0.91945 | [0.91214, 0.92626] |
| NLL | 0.00493 | [0.00211, 0.00859] | 0.24614 | [0.21844, 0.27787] |
| Brier | 0.00193 | [0.00096, 0.00298] | 0.08680 | [0.07839, 0.09562] |
| ECE (15-bin) | 0.00101 | [0.00048, 0.00157] | 0.03692 | [0.03187, 0.04095] |

Per-class recall 95% CIs (crcval): ADI 0.9567 [0.9453, 0.9672], BACK
1.0000 [1.0000, 1.0000], DEB 1.0000 [1.0000, 1.0000], LYM 0.9984
[0.9950, 1.0000], MUC 0.9923 [0.9865, 0.9971], MUS 0.7905 [0.7569,
0.8223], NORM 0.9960 [0.9906, 1.0000], STR 0.5772 [0.5283, 0.6225],
TUM 0.9935 [0.9885, 0.9976]. (Val per-class recall CIs are all
≥ 0.994 at the lower bound; see `bootstrap_cis.json`.)

### AURC 95% CIs

| score | val AURC [95% CI] | crcval AURC [95% CI] |
|---|---|---|
| conf (MSP) | 6.51e-06 [9.61e-07, 1.73e-05] | 4.85e-03 [3.87e-03, 6.00e-03] |
| entropy | 6.45e-06 [9.42e-07, 1.73e-05] | 4.84e-03 [3.86e-03, 6.00e-03] |
| margin | 6.91e-06 [9.80e-07, 1.87e-05] | 4.81e-03 [3.85e-03, 5.92e-03] |
| MI | 4.36e-06 [1.26e-06, 8.61e-06] | 7.41e-03 [5.66e-03, 9.76e-03] |
| KNN | 6.59e-05 [1.32e-05, 1.34e-04] | 9.38e-03 [8.11e-03, 1.08e-02] |
| v3_trust | 1.79e-05 [3.48e-06, 4.02e-05] | 7.97e-03 [6.78e-03, 9.32e-03] |

On val every CI overlaps every other (10 errors); on crcval the top-3
(conf/entropy/margin) CIs overlap each other almost entirely while
separating from MI/KNN/v3_trust — but the paired differences (§4) are
the rigorous comparison, not CI overlap.

### Conformal coverage / size 95% CIs (calibrated, frozen qhat)

| method | val coverage [CI] | val size [CI] | crcval coverage [CI] | crcval size [CI] |
|---|---|---|---|---|
| split α=0.1 | 0.8914 [0.8854, 0.8974] | 0.8914 | 0.6334 [0.6223, 0.6444] | 0.6354 |
| split α=0.05 | 0.9455 [0.9411, 0.9499] | 0.9455 | 0.7435 [0.7327, 0.7540] | 0.7461 |
| APS α=0.1 | 0.9990 [0.9983, 0.9996] | 1.0011 | 0.9579 [0.9531, 0.9624] | 1.0344 |
| APS α=0.05 | 0.9993 [0.9988, 0.9998] | 1.0022 | 0.9649 [0.9606, 0.9691] | 1.0582 |
| RAPS α=0.1 | 0.9990 [0.9983, 0.9996] | 1.0011 | 0.9571 [0.9524, 0.9616] | 1.0318 |
| RAPS α=0.05 | 0.9993 [0.9988, 0.9998] | 1.0021 | 0.9627 [0.9582, 0.9669] | 1.0501 |

APS α=0.05 on CRC-VAL clears its 0.95 target across the whole
interval [0.9606, 0.9691]; split conformal is far below target on
CRC-VAL at either α, with the whole interval below 0.76.

### Selective risk

- V3 reliable-set error rate, exact Clopper–Pearson 95%: val [0,
  0.00038] (n=9,667, 0 errors); crcval **[0, 0.00086]** (n=4,296, 0
  errors). The "0% error among reliable" claim is therefore
  consistent with a true rate up to 0.086% on CRC-VAL (tile-level).
- Selective risk at 90% / 95% coverage, CRC-VAL (95% CI): conf 0.0122
  [0.0093, 0.0155] / 0.0268 [0.0223, 0.0318]; entropy 0.0119 [0.0093,
  0.0155] / 0.0268 [0.0224, 0.0318]; MI 0.0170 [0.0136, 0.0218] /
  0.0416 [0.0359, 0.0469]. Val risk at 90%/95% is 0.0000 with a
  degenerate [0, 0] interval (only 10 errors exist; see
  `bootstrap_cis.json`).

## 4. Task D — Risk-coverage and AURC (independent evaluation)

Definitions: risk = empirical error among accepted samples; safety
higher = safer; ties keep input order on the full sample; identical
samples and error definition (stored pred) for all methods; no
threshold tuned on CRC-VAL; no method selected on CRC-VAL.

### Risk at fixed coverage (CRC-VAL, point estimates)

| score | AURC | risk@50% | risk@80% | risk@90% | risk@95% | cov@risk 0 | cov@risk 0.1% |
|---|---|---|---|---|---|---|---|
| conf | 0.00485 | 0.0025 | 0.0038 | 0.0122 | 0.0268 | 0.2334 | 0.3730 |
| entropy | 0.00484 | 0.0025 | 0.0038 | 0.0119 | 0.0268 | 0.2292 | 0.3691 |
| margin | 0.00481 | 0.0025 | 0.0040 | 0.0122 | 0.0267 | 0.2482 | 0.3932 |
| MI | 0.00741 | 0.0036 | 0.0063 | 0.0170 | 0.0416 | 0.0039 | 0.2295 |
| KNN | 0.00938 | **0.0003** | 0.0223 | 0.0342 | 0.0447 | 0.2852 | **0.5642** |
| v3_trust | 0.00797 | 0.0017 | 0.0237 | 0.0246 | 0.0339 | 0.2008 | 0.4802 |

Note the KNN paradox: KNN has the **worst AURC** but the **best**
risk@50% (0.0003) and the **largest** coverage at risk 0.1%
(0.5642). Its ranking is polarised — it identifies the most
prototypical samples superbly and fails in the tail. AURC alone
hides this; the full curve matters. MI has essentially no zero-risk
prefix (cov@risk 0 = 0.0039).

### Paired AURC differences (paired bootstrap, B = 2000)

**CRC-VAL** — conf vs entropy: +9.5e-06 [−1.4e-05, 3.4e-05]
(includes 0); conf vs margin: +3.2e-05 [−6.5e-06, 7.4e-05]
(includes 0); entropy vs margin: +2.2e-05 [−3.4e-05, 8.2e-05]
(includes 0). **The top-3 are statistically indistinguishable.**
conf vs MI: −2.58e-03 [−4.07e-03, −1.70e-03] (excludes 0);
conf vs KNN: −4.55e-03 [−5.85e-03, −3.24e-03] (excludes 0);
conf vs v3_trust: −3.13e-03 [−3.90e-03, −2.45e-03] (excludes 0).
Same pattern for entropy and margin vs MI/KNN/v3_trust. MI vs KNN:
includes 0; MI vs v3_trust: includes 0; **v3_trust vs KNN:
+1.42e-03 [2.27e-04, 2.59e-03] (excludes 0)** — the rank-average
beats KNN alone as a ranking, even though it loses to conf/entropy/
margin.

**Val** — every pair includes 0 **except against KNN** (conf/entropy/
margin/MI/v3_trust all significantly better than KNN), and MI vs
v3_trust (−1.33e-05 [−3.38e-05, −9.4e-07], excludes 0 but the bound
is a hair from zero). With 10 errors, val cannot resolve any other
comparison. **Do not declare a val winner from point estimates.**

## 5. Task E — Signal correlation and redundancy (analysis only)

Spearman correlations (Pearson in `correlations.json`; Spearman is the
ranking-relevant summary — Pearson and Spearman diverge by up to 1.59
on val because the relations are monotone but strongly nonlinear).

![Spearman correlation heatmap, val and CRC-VAL](sandbox://workspace/medtrust-v3/statistical_validation/results/figures/correlation_heatmap_spearman.png)

Findings:

1. **conf / entropy / margin are the same ranking.** Spearman:
   conf–entropy −1.0000 (val) / −0.9999 (crcval); conf–margin 0.9991 /
   0.9994; entropy–margin −0.9987 / −0.9991. As *rankings* they carry
   (near-)identical information — three names for one ordering. (As
   *thresholded* signals they still differ, because #2's thresholds
   sit at different points of that ordering: e.g. on val the conf
   threshold flags 0 samples while entropy flags 129.)
2. **MI is strongly tied to entropy** (0.87 val / 0.96 crcval) — it
   adds the ensemble-disagreement component, but as a ranking it is
   mostly predictive uncertainty again.
3. **KNN and Mahalanobis are strongly correlated with each other**
   (0.82 val / 0.89 crcval) — the two OOD detectors are largely
   redundant with each other — and only moderately correlated with
   classification uncertainty (0.23–0.43): they are complementary to
   it, not to each other.
4. **Energy decouples from confidence under shift — the sharpest
   change in the table.** Val: energy–conf ρ = 0.86, energy–MI −0.70.
   CRC-VAL: energy–conf ρ = **0.06**, energy–entropy −0.06,
   energy–MI 0.10, energy–KNN −0.03, energy–Mahalanobis 0.05 — energy
   becomes nearly orthogonal to *every* other signal. Interpretation:
   under shift, energy carries genuinely independent information
   (consistent with #2's ablation, where energy catches the 10th val
   error) — but a calib-fitted energy threshold then operates in a
   joint distribution that no longer resembles calib, so its
   under-shift behaviour is the least predictable of the seven
   signals. No signal was removed and no weight was changed; this is
   analysis only.

## 6. Task F — Repeated resampling stability

AURC rank-1 frequency across the 2,000 bootstrap replicates:

| score | val rank-1 frac | crcval rank-1 frac |
|---|---|---|
| conf | 0.087 | 0.000 |
| entropy | 0.209 | 0.228 |
| margin | 0.066 | **0.772** |
| MI | **0.630** | 0.000 |
| KNN | 0.001 | 0.000 |
| v3_trust | 0.005 | 0.000 |

- Val: MI's AURC lead is **not stable** — it ranks 1st in only 63%
  of resamples (entropy 21%, conf 9%). The val ranking is one or two
  errors away from flipping.
- CRC-VAL: margin ranks 1st in 77% of resamples, entropy in 23%;
  MI/KNN/v3_trust never rank 1st. The top-3 grouping is stable, the
  margin-vs-entropy order is not fully stable.
- Risk at fixed coverage and per-class error estimates show the same
  pattern: CRC-VAL estimates are stable in their grouping, val
  estimates are dominated by the 10-error count (see the wide val
  AURC CIs in §3).
- These stabilities describe sampling variability only. They are **not**
  evidence of generalisation to unseen hospitals or patients.

## 7. Task G — Class-wise external evaluation (STR, MUS, ADI)

Primary split: CRC-VAL (external). Val shown for contrast (optimistic).
Within-class selective risk uses entropy ranking *within* the class
subset. Conformal coverage is from the independently recomputed sets
(calibrated; Clopper–Pearson 95% interval per class).

> **Truncation note.** The task text as received was truncated
> mid-sentence after "conformal coverage, if". The list was completed
> as: conformal coverage (from the corrected #3 results,
> independently recomputed here) + a brief interpretation. No other
> items were assumed.

### STR — the failure ranking cannot fix

| | CRC-VAL | val |
|---|---|---|
| n / errors | 421 / 178 | 1045 / 2 |
| recall [95% CI] | 0.5772 [0.5283, 0.6225] | 0.9981 [0.9952, 1.0000] |
| precision | 0.6694 | 0.9990 |
| error rate | 0.4228 | 0.0019 |
| entropy median, correct vs errors | 0.0064 vs 0.3710 | 0.0001 vs 0.6591 |
| MI median, correct vs errors | 0.0002 vs 0.0885 | 0.0000 vs 0.1906 |
| KNN median, correct vs errors | 0.3640 vs 0.4412 | 0.1534 vs 0.1912 |
| within-class risk (entropy) 50% / 80% / 90% | 0.2143 / 0.3294 / 0.3799 | 0.0000 / 0.0000 / 0.0000 |
| APS α=0.05 coverage [CP 95%] / size | 0.6556 [0.6080, 0.7009] / 1.38 | 0.9990 [0.9947, 1.0000] / 1.01 |
| split α=0.1 coverage [CP 95%] / size | 0.0903 [0.0647, 0.1218] / 0.12 | 0.6411 [0.6112, 0.6703] / 0.64 |

STR errors *are* more uncertain (entropy 58× higher, MI 440× higher
on the median), but the separation is not enough to rank them out:
even the safest 50% of STR tiles are 21% wrong. Split conformal
essentially never covers STR under shift (0.0903). STR is a
representation failure (stroma texture confusion, as #2/#8
diagnosed), not a ranking failure.

### MUS — intermediate

| | CRC-VAL | val |
|---|---|---|
| n / errors | 592 / 124 | 1354 / 0 |
| recall [95% CI] | 0.7905 [0.7569, 0.8223] | 1.0000 [1.0000, 1.0000] |
| precision | 0.7112 | 0.9985 |
| error rate | 0.2095 | 0.0000 |
| entropy median, correct vs errors | 0.0000 vs 0.4370 | 0.0000 vs n/a |
| MI median, correct vs errors | 0.0000 vs 0.1896 | 0.0000 vs n/a |
| KNN median, correct vs errors | 0.2688 vs 0.3133 | 0.1043 vs n/a |
| within-class risk (entropy) 50% / 80% / 90% | 0.0000 / 0.1076 / 0.1651 | 0.0000 / 0.0000 / 0.0000 |
| APS α=0.05 coverage [CP 95%] / size | 0.9122 [0.8864, 0.9337] / 1.23 | 1.0000 [0.9973, 1.0000] / 1.00 |
| split α=0.1 coverage [CP 95%] / size | 0.6216 [0.5812, 0.6608] / 0.62 | 0.9298 [0.9149, 0.9429] / 0.93 |

Unlike STR, MUS errors *can* be ranked out at the top: the safest
50% of MUS tiles are error-free. APS covers MUS at 0.9122, below the
0.95 target but far above STR.

### ADI — clean

| | CRC-VAL | val |
|---|---|---|
| n / errors | 1338 / 58 | 1041 / 0 |
| recall [95% CI] | 0.9567 [0.9453, 0.9672] | 1.0000 [1.0000, 1.0000] |
| precision | **1.0000** | 1.0000 |
| error rate | 0.0433 | 0.0000 |
| entropy median, correct vs errors | 0.0002 vs 0.1978 | 0.0000 vs n/a |
| MI median, correct vs errors | 0.0000 vs 0.1725 | 0.0000 vs n/a |
| KNN median, correct vs errors | 0.2027 vs 0.3084 | 0.1090 vs n/a |
| within-class risk (entropy) 50% / 80% / 90% | 0.0015 / 0.0047 / 0.0191 | 0.0000 / 0.0000 / 0.0000 |
| APS α=0.05 coverage [CP 95%] / size | 0.9686 [0.9578, 0.9773] / 1.05 | 1.0000 [0.9965, 1.0000] / 1.00 |
| split α=0.1 coverage [CP 95%] / size | 0.4559 [0.4290, 0.4830] / 0.46 | 0.9750 [0.9636, 0.9836] / 0.98 |

ADI precision is 1.0000 on CRC-VAL: no tile of any other class is ever
predicted ADI. APS clears its 0.95 target for ADI (whole interval
above 0.95); split conformal does not (0.4559).

## 8. Limitations and reproducibility

- All intervals are tile-level and exploratory (Task B verdict). The
  CRC-VAL effective sample size is smaller than 7,180 (25 patients);
  the val split mixes slides. Nothing here quantifies patient-level
  uncertainty.
- The 10-error val split cannot resolve any method comparison except
  against KNN; val AURC CIs span an order of magnitude.
- The two-ensemble-rules discrepancy (§1, A2) is 1–6 samples and does
  not change any headline conclusion, but any future work should pick
  one rule and use it for both accuracy and probabilities.
- Energy's under-shift decoupling (§5) is descriptive: it does not by
  itself justify reweighting or removing the signal.
- Code + tests: `workspace/medtrust-v3/statistical_validation/`
  (15 pytest tests passing). Runner:
  `venv/bin/python -m statistical_validation.run_validation` (~40 s).
  Results: `statistical_validation/results/` — `verification_*.json`,
  `bootstrap_cis.json`, `risk_coverage.json`, `stability.json`,
  `correlations.json`, `classwise.json`, `summary.json`,
  `figures/correlation_heatmap_spearman.png`. Seeds: bootstrap val 0,
  crcval 1; conformal seed 0; B = 2000; level 95%.
