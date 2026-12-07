# Medical AI Trust — Improvement #4: Risk-Coverage Optimization

**Date:** 2026-12-07 · **Status:** COMPLETE · **Code:** `workspace/medtrust-v3/risk_coverage/`
(12 pytest tests passing) · **Results:** `workspace/medtrust-v3/risk_coverage/results/`

> **Val-optimism caveat (from #1, carried on every val-based number in this report):**
> slide-level disjointness cannot be determined — no slide/patient key exists, and the
> 100K tiles come from only 86 slides, so the random image-level split almost certainly
> mixes same-slide tiles across train/val/calib. **Val metrics are optimistic; only
> CRC-VAL (disjoint 25-patient cohort) is a clean generalisation estimate.**

> **Headline verdict:** on val, **ensemble mutual information (MI) wins by AURC**
> (4.36e-06, ahead of entropy 6.45e-06 and confidence 6.51e-06) — but the gap is
> **one error's rank position and is not resolvable with 10 val errors**. Under shift
> the ranking **does not hold**: on CRC-VAL entropy/conf take the top (4.84e-03 /
> 4.85e-03, effectively tied) and **MI falls to 3rd** (7.41e-03). KNN is last on both
> splits by AURC, and the combined V3 trust score (rank-average of the 7 signals) is
> 4th on both — **do not replace the V3 count-based rule with the rank-average score**.
> The V3 rule itself beats every single-score ranking at its own coverage on both
> splits (0 errors at 96.65% coverage on val, 0 at 59.83% on CRC-VAL), because a
> union-of-rejections is a different, better mechanism than a rank compromise.

## 1. Research motivation

The V3 engine (#2) decides by counting triggered signals against calib-fitted
thresholds. That answers "is this operating point safe?" but not "how good is each
signal *as a ranking*?" — i.e. if the review budget were cut or expanded, which
score should order the queue, and how much risk does each coverage level carry?
Selective-prediction (risk–coverage) analysis answers that, and it also stress-tests
the val-chosen operating points: a threshold that is safe on val can leak errors
under shift, and the curve shows exactly where.

This step also adjudicates a real design question: is the rank-average of the 7 V3
signals a better single score than its best component? (It is not — §3.5.)

## 2. Method

### 2.1 Data

Saved REPRODUCTION logits/signals from #2 only — no retraining, no `.pkl` loads.
Ensemble (5 seeds, 10 val errors / 380 CRC-VAL errors) is primary; seed-0 single
head (16 / 611 errors) is the contrast. Saved predictions were verified to match
recomputation from the logits exactly (100% on all splits).

### 2.2 Definitions (used consistently everywhere)

- **Safety score:** higher = safer, accepted first. Confidence is used as-is;
  entropy, MI, KNN are negated.
- **Selective risk at coverage k/N:** r(k) = e_k / k, where e_k = errors among the
  k safest (accepted) samples. Selective accuracy = 1 − r(k).
- **AURC** (Geifman & El-Yaniv style, exact — evaluated at every k, no binning):
  AURC = (1/N)·Σ_{k=1..N} e_k/k.
- **Oracle AURC:** same formula with the optimal ranking (all correct first, all
  E errors last): e_k = 0 for k ≤ N−E, e_k = k−(N−E) after.
- **Excess AURC** = AURC − oracle AURC. It is 0 for a perfect ranking and isolates
  ranking quality from the base error rate (a head with fewer errors has a lower
  oracle AURC, so raw AURC alone is not comparable across heads with different
  error counts).
- **Coverage at fixed risk t:** the LARGEST coverage k/N with r(k) ≤ t (risk is
  not monotone in k, so this is a max, not a first crossing).
- **Risk at fixed coverage c:** r(k) with k = round(c·N).
- **Review to catch all errors:** (N − p + 1)/N where p = rank (safest-first) of
  the least-safe error.

### 2.3 The five ranking scores

| Score | Safety value |
|---|---|
| conf | calibrated max probability (ensemble-mean, T = 1.3098) |
| entropy | −entropy of calibrated ensemble-mean probs |
| mi | −mutual information across the 5 seeds |
| knn | −KNN(k=10) cosine distance to train |
| **v3_trust** | **−(rank-average of the 7 signals)** — each signal converted to a risk percentile rank against its **CALIB** distribution (0 = safest in calib, 1 = riskiest; conf and margin inverted), then averaged. Primary definition, chosen because it is a fixed function once CALIB is fixed (no refitting per split), uses all 7 signals without thresholds, and is scale-free. For seed-0, MI is identically 0 (no ensemble to disagree), so the seed-0 score averages the other 6 signals only. |

Note the deliberate distinction: the V3 **decision rule** (#2) is a count of
threshold crossings (a union of rejections); the V3 **trust score** here is a
rank compromise. They are different objects and §3.5 shows they behave differently.

### 2.4 Protocol

- All metrics computed on VAL (primary). CRC-VAL: **one frozen evaluation for
  reporting only**, never tuned or selected on.
- Operating points placed on the curves: V3 (val review 3.35% → coverage 96.65%;
  CRC-VAL review 40.17% → coverage 59.83%) and frozen v2 (val review 9.35% →
  coverage 90.65%; CRC-VAL review 54.01% → coverage 45.99%), plus the v2-rule
  reproduction on this ensemble (val review 19.88% → coverage 80.12%).
- Threshold transfer: the val risk-0% threshold (largest zero-error coverage on
  val) applied unchanged to CRC-VAL.
- Per-class selective risk for STR and MUS (weakest classes) on CRC-VAL, for the
  best val-AURC score (MI) plus confidence as reference.
- No bootstrap CIs here — that is #7's job. Differences too small to resolve are
  flagged as such in §5.

## 3. Results

All risk numbers below carry their raw error counts (e.g. "risk 0.010% = 1/9,902").

### 3.1 VAL ranking table — ensemble (n = 10,002, 10 errors, base error 0.100%)

| Score | AURC | Excess AURC | Oracle | cov@risk 0% | cov@risk 0.1% | cov@risk 1% | risk@90% | risk@95% | risk@99% |
|---|---|---|---|---|---|---|---|---|---|
| **mi** | **4.36e-06** | 3.81e-06 | 5.50e-07 | **98.89%** (0/9,891) | 100% | 100% | 0 (0/9,002) | 0 (0/9,502) | 0.010% (1/9,902) |
| entropy | 6.45e-06 | 5.90e-06 | 5.50e-07 | 96.04% (0/9,606) | 100% | 100% | 0 (0/9,002) | 0 (0/9,502) | 0.010% (1/9,902) |
| conf | 6.51e-06 | 5.96e-06 | 5.50e-07 | 96.01% (0/9,603) | 100% | 100% | 0 (0/9,002) | 0 (0/9,502) | 0.010% (1/9,902) |
| v3_trust | 1.79e-05 | 1.73e-05 | 5.50e-07 | 90.78% (0/9,080) | 100% | 100% | 0 (0/9,002) | 0.011% (1/9,502) | 0.040% (4/9,902) |
| knn | 6.59e-05 | 6.53e-05 | 5.50e-07 | 76.63% (0/7,665) | 100% | 100% | 0.022% (2/9,002) | 0.053% (5/9,502) | 0.071% (7/9,902) |

**The 0.1% and 1% risk targets are vacuous on val** — full-coverage risk is already
10/10,002 = 0.09998% ≤ 0.1%, so every score reaches 100% coverage at both targets.
Only coverage@risk 0% discriminates, and it is driven by the rank of the single
safest error: MI's first error sits at rank 9,892, entropy's at 9,607, conf's at
9,604. The MI-vs-entropy AURC gap (2.1e-06) is exactly one error's rank position —
**not resolvable with 10 errors** (§5). Review needed to catch all 10 errors is
tiny for every score (conf 0.02%, MI 0.04%, entropy 0.05%, v3_trust 0.05%,
knn 0.07%) — all 10 errors sit in the least-safe ~0.1% by every ranking.

### 3.2 Where the operating points sit on the val curves (ensemble)

Risk of each score at the operating point's coverage:

| Operating point (coverage) | conf | entropy | mi | knn | v3_trust |
|---|---|---|---|---|---|
| V3 val (96.65%) | 0.010% (1/9,667) | 0.010% (1/9,667) | **0 (0/9,667)** | 0.052% (5/9,667) | 0.010% (1/9,667) |
| Frozen v2 val (90.65%) | 0 (0/9,067) | 0 (0/9,067) | 0 (0/9,067) | 0.022% (2/9,067) | 0 (0/9,067) |
| v2 rule on repro. ens. (80.12%) | 0 (0/8,014) | 0 (0/8,014) | 0 (0/8,014) | 0.012% (1/8,014) | 0 (0/8,014) |

The V3 **rule** achieves 0 errors at 96.65% coverage — it ties the best single
score (MI) and beats every other ranking at the same coverage. The frozen-v2
coverage (90.65%) is inside the zero-risk region of every score except KNN: on
val, the v2 operating point was conservative relative to what the rankings allow
(MI reaches 98.89% coverage at zero risk).

### 3.3 CRC-VAL — single frozen evaluation, reporting only (n = 7,180, 380 errors, base error 5.29%)

| Score | AURC | Excess AURC | Oracle | cov@risk 0% | cov@risk 0.1% | cov@risk 1% | risk@90% | risk@95% | risk@99% |
|---|---|---|---|---|---|---|---|---|---|
| **entropy** | **4.836e-03** | 3.406e-03 | 1.430e-03 | 22.92% (0/1,646) | 36.91% | **88.58%** | **1.19% (77/6,462)** | **2.68% (183/6,821)** | **4.62% (328/7,108)** |
| conf | 4.845e-03 | 3.416e-03 | 1.430e-03 | 23.34% (0/1,676) | 37.30% | 88.57% | 1.22% (79/6,462) | 2.68% (183/6,821) | 4.69% (333/7,108) |
| mi | 7.413e-03 | 5.984e-03 | 1.430e-03 | 0.39% (0/28) | 22.95% | 85.96% | 1.70% (110/6,462) | 4.16% (284/6,821) | 5.25% (373/7,108) |
| v3_trust | 7.966e-03 | 6.537e-03 | 1.430e-03 | 20.08% (0/1,442) | 48.02% | 73.72% | 2.46% (159/6,462) | 3.39% (231/6,821) | 4.77% (339/7,108) |
| knn | 9.378e-03 | 7.948e-03 | 1.430e-03 | **28.52% (0/2,048)** | **56.42%** | 71.80% | 3.42% (221/6,462) | 4.47% (305/6,821) | 5.15% (366/7,108) |

**The val ranking does not hold under shift.** Entropy/conf (effectively tied —
AURC differs by 9e-06, risk@90% by 2 errors) take the top; **MI falls from 1st to
3rd** (AURC 7.41e-03 vs entropy 4.84e-03, a 53% relative increase); v3_trust stays
4th; KNN stays last by AURC. Two nuances behind the headline:

- MI's collapse is concentrated at the very safe end: its first CRC-VAL error sits
  at rank 29 (cov@0% = 0.39%, 0/28) — members confidently agree on some wrong
  answers under shift, so MI ≈ 0 no longer means "safe". Its curve starts with a
  risk spike (1/29 = 3.4% among the 29 safest) before settling.
- KNN is the worst ranker overall but the **best at the extreme-safe end** on
  CRC-VAL: cov@0% 28.52% (0/2,048) and cov@risk 0.1% 56.42%, both the best of
  any score. Its risk then rises fastest (risk@90% 3.42%, worst). AURC averages
  the whole curve, so it hides this: KNN is a good "first 2,000 samples" filter
  and a bad general ranker.

Risk at the operating-point coverages on CRC-VAL:

| Operating point (coverage) | conf | entropy | mi | knn | v3_trust |
|---|---|---|---|---|---|
| V3 CRC-VAL (59.83%) | 0.303% (13/4,296) | 0.303% (13/4,296) | 0.349% (15/4,296) | **0.186% (8/4,296)** | 0.279% (12/4,296) |
| Frozen v2 CRC-VAL (45.99%) | 0.212% (7/3,302) | 0.212% (7/3,302) | 0.333% (11/3,302) | **0.030% (1/3,302)** | 0.061% (2/3,302) |

The V3 **rule** achieves 0 errors at 59.83% coverage — again beating every
single-score ranking at its own coverage (best single score at that coverage is
KNN at 8/4,296). The rule's union-of-rejections earns its keep under shift; no
single ranking reproduces it.

### 3.4 Threshold transfer: val risk-0% threshold applied to CRC-VAL (ensemble)

| Score | Val threshold | Val coverage | → CRC-VAL coverage | → CRC-VAL risk |
|---|---|---|---|---|
| conf | 0.999865 | 96.01% (0/9,603) | 77.92% | 0.393% (22/5,595) |
| entropy | −0.001439 | 96.04% (0/9,606) | 77.94% | 0.393% (22/5,596) |
| mi | −0.001364 | 98.89% (0/9,891) | 84.55% | 0.857% (52/6,071) |
| knn | −0.159955 | 76.63% (0/7,665) | 17.13% | **0 (0/1,230)** |
| v3_trust | −0.749814 | 90.78% (0/9,080) | 52.13% | **0.187% (7/3,743)** |

No val zero-risk threshold transfers as zero-risk at usable coverage. MI transfers
worst (highest risk, 0.86%, at the highest coverage — its val advantage was
illusory under shift). KNN is the only zero-risk transfer, at a useless 17.13%
coverage: its distribution shifts so far that the val threshold flags 83% of
CRC-VAL. The rank-average v3_trust transfers with the lowest risk at usable
coverage (0.19% at 52.13%) — its averaging, which hurt it as a ranker, makes its
*threshold* the most shift-robust of the five. The practical reading: thresholds
must be refit under shift (or the review budget accepted as the cost); the V3
rule's 40.17% review on CRC-VAL is the honest price of zero reliable error under
this shift, and no single-score threshold beats it on the risk/coverage trade-off.

### 3.5 The combined V3 trust score vs its components

The rank-average v3_trust ranks **4th of 5 by AURC on both splits** (val 1.79e-05,
CRC-VAL 7.97e-03), worse than its best component on each split (MI on val,
entropy on CRC-VAL). Rank-averaging dilutes: KNN, Mahalanobis and energy rank
poorly as error detectors on val (KNN catches 3/10 errors at its q=99 threshold
in #2), and averaging them in pulls the good signals down. The V3 rule does not
have this problem because it is a union (any signal can reject), not an average.
**Recommendation: keep the count-based V3 rule; do not replace it with the
rank-average score.** If a single-score fallback is ever needed, entropy is the
robust choice — 2nd on val (within noise of MI) and 1st on CRC-VAL. MI is the
best val ranker and the least shift-robust.

### 3.6 Seed-0 single head (contrast)

| Split | Best AURC | Ranking by AURC |
|---|---|---|
| Val (16 errors) | conf 9.18e-06 ≈ entropy 9.20e-06 | conf ≈ entropy < v3_trust 7.20e-05 < knn 1.76e-04 (MI n/a — identically 0) |
| CRC-VAL (611 errors) | v3_trust 1.456e-02 | v3_trust < entropy 1.526e-02 ≈ conf 1.529e-02 < knn 2.572e-02 |

Ensembling improves AURC ~2× on val (best 4.36e-06 vs 9.18e-06) and ~3× on
CRC-VAL (4.84e-03 vs 1.53e-02). Two contrasts with the ensemble: (a) on val the
seed-0 cov@risk 0.1% is *not* vacuous (base error 0.16% > 0.1%): conf 99.81%,
entropy 99.80%, v3_trust 99.16%, knn 96.10%; (b) for the single head, v3_trust
*does* win on CRC-VAL by AURC — but its risk@90% (5.48%, 354/6,462) is worse
than entropy's (4.38%, 283/6,462), so the win comes from the low-coverage region
only, and it does not overturn the ensemble finding. Threshold transfer is much
worse for the single head: the seed-0 conf threshold transfers to CRC-VAL at
76.80% coverage with risk 2.21% (122/5,514) vs the ensemble's 0.39% (22/5,595).

### 3.7 Per-class selective risk — STR and MUS on CRC-VAL (ensemble)

Restricted to samples whose TRUE label is the class (STR n = 421, 178 errors,
base error 42.3%; MUS n = 592, 124 errors, base error 20.9%):

| Class | Score | AURC | Oracle | risk@90% | risk@95% | risk@99% |
|---|---|---|---|---|---|---|
| STR | mi (best val) | 0.267 | 0.106 | 39.3% (149/379) | 40.5% (162/400) | 42.0% (175/417) |
| STR | conf | 0.261 | 0.106 | 37.7% (143/379) | 40.0% (160/400) | 42.0% (175/417) |
| MUS | mi (best val) | 0.0384 | 0.0238 | 16.1% (86/533) | 18.5% (104/562) | 20.5% (120/586) |
| MUS | conf | 0.0395 | 0.0238 | 16.3% (87/533) | 18.3% (103/562) | 20.5% (120/586) |

**Within-class selective prediction is nearly useless for STR and weak for MUS.**
Even the safest 90% of true-STR samples are 38–39% wrong; the safest 90% of
MUS are still 16% wrong. These errors are confidently wrong (stroma/muscle
texture confusion, #2 §3.5), so no ranking score separates them — the curves are
almost flat against the base rate. The triage value for these classes is
*between*-class (spending review budget on STR/MUS predictions, which the V3
rule already does implicitly), not within-class ranking. This is #8's territory
(class-specific error analysis), not a ranking problem.

## 4. Figures

`workspace/medtrust-v3/risk_coverage/results/figures/` — risk-coverage curves
for ensemble and seed-0 on val and CRC-VAL (operating-point coverages marked).
Curve data: `results/curves.npz` (coverage/risk/errors per score). The val curves
are step functions with 10 jumps — the visual signature of the 10-error fragility.
The CRC-VAL curves are smooth; MI's opening spike (risk 3.4% among its 29 safest)
and KNN's flat zero-risk head (first 2,048 samples) are visible.

## 5. Limitations

1. **Val optimism (#1 caveat):** every val number above is optimistic — same-slide
   tiles are almost certainly mixed across train/val/calib. The CRC-VAL numbers are
   the clean estimates.
2. **10-error fragility (val):** with 10 ensemble errors, every val risk estimate
   at high coverage rests on 0–7 events. The entire MI-vs-entropy AURC gap is one
   error's rank position (rank 9,892 vs 9,607); conf-vs-entropy is 3 ranks. The
   val ranking (MI > entropy ≈ conf > v3_trust > knn) is a point estimate, not a
   resolved ordering — #7 (bootstrap CIs) will quantify it. The CRC-VAL ranking
   (380 errors) is the solid claim, and it disagrees with val on MI.
3. **Vacuous risk targets on val:** coverage@risk 0.1% and 1% are 100% for every
   score because val's base error rate (0.100%) is already at/below the targets.
   They are reported as specified but carry no information on val; coverage@risk
   0% is the discriminating number there.
4. **AURC averages the whole curve:** it hides region-specific behaviour — KNN is
   last by AURC on CRC-VAL yet best at the extreme-safe end (cov@0% 28.52%).
   Operating-point choices should use risk@coverage at the coverage they will
   actually run at, not AURC alone.
5. **Rank-average definition is one choice:** the V3 trust score as defined here
   (calib-referenced percentile ranks, equal weights) is not the only combination
   — a weighted rank-average or a learned combiner could rank better. But §3.5
   shows the combination direction is unpromising versus the count-based rule,
   so no combiner search was run (and CRC-VAL must not be used to select one).
6. **Threshold transfer is single-point:** only the val risk-0% threshold was
   transferred; a full transfer curve (risk vs coverage as the threshold sweeps)
   would show more, but the single point already establishes non-transfer.
7. **Seed-0 MI is degenerate:** identically 0 for a single head, so the seed-0
   comparison has 4 scores, not 5, and its v3_trust averages 6 signals.

## 6. Compute used

- VM: ~1.5 shared CPUs, ~6 GB RAM, no GPU. Runner: **6 s** end to end (logits /
  signals already computed by #2; this step is pure ranking arithmetic on
  10,002 + 7,180 samples). matplotlib 3.11.2 installed into the existing venv
  for the figures (only addition to the environment).
- No GPU, no Drive writes, no retraining, no `.pkl` loads.

## 7. Files

- Code: `workspace/medtrust-v3/risk_coverage/` — `risk_coverage.py` (curve /
  AURC / oracle / excess / coverage@risk / risk@coverage / rank-average score /
  threshold transfer / per-class curves), `run_risk_coverage.py` (runner),
  `tests/test_risk_coverage.py` (**12 tests, all passing** — hand-computed AURC,
  oracle, coverage@risk, risk@coverage, percentile ranks, trust-score
  monotonicity, threshold transfer).
- Results: `workspace/medtrust-v3/risk_coverage/results/` —
  `risk_coverage_results.json` (all metrics + operating points + threshold
  transfer + per-class), `curves.npz` (full curves per score), `figures/` (4 PNGs:
  ensemble/seed-0 × val/CRC-VAL).
- Nothing under `workspace/space-build`, `workspace/medtrust-v3/integrity`,
  `trust_engine_v3`, or `conformal` was modified. No frozen `.pkl` model was loaded.
