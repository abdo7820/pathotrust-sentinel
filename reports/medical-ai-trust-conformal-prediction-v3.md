# Medical AI Trust — Improvement #3: Conformal Prediction

**Date:** 2026-12-07 · **Status:** COMPLETE (corrected 2026-12-07, see notice below) · **Code:** `workspace/medtrust-v3/conformal/`
(18 pytest tests passing) · **Results:** `workspace/medtrust-v3/conformal/results/conformal_results.json`

> **Val-optimism caveat (from #1, carried on every val-based number in this report):**
> slide-level disjointness cannot be determined — no slide/patient key exists, and the
> 100K tiles come from only 86 slides, so the random image-level split almost certainly
> mixes same-slide tiles across train/val/calib. **Val metrics are optimistic; only
> CRC-VAL (disjoint 25-patient cohort) is a clean generalisation estimate.**

> **CORRECTION NOTICE (independent audit, 2026-12-07):** The original
> `predict_sets` for APS/RAPS used the smallest prefix whose running randomised
> score *reached* q̂ — always keeping the boundary class — instead of the
> published construction (Romano et al. 2020, Algorithm 1 / S-function;
> Angelopoulos et al. 2021, Eq. (4)), which is the exact inversion of the score
> and drops the boundary class with probability V. The original code was a valid
> conservative conformal procedure (coverage held), but it was **not APS/RAPS as
> published**: on this data it added exactly one class to (nearly) every set
> (mean size 1.91 instead of 1.00) and inflated coverage by ~10 points. All
> APS/RAPS numbers below are the **CORRECTED** ones (exact inversion + the
> standard argmax guard for empty inversions; see §2.2 and the audit report
> `medical-ai-trust-conformal-audit-v3.md`). Split-conformal and top-1 numbers
> were unaffected (bit-identical). The audit verdict on the original
> implementation was FAIL; the corrected implementation passes all 18 tests
> (14 original + 4 audit regression tests).

## 0. Headline verdict

**On val, no conformal method beats the trivial top-1 baseline — because the conformal
guarantee is vacuous here.** The REPRODUCTION ensemble's top-1 accuracy on val is
99.89%, already far above both coverage targets (90% and 95%). The corrected APS/RAPS
give 99.90% / 99.93% coverage at mean size 1.001 / 1.002 — essentially top-1 sets
(99.9% singletons) — vs top-1's 99.89% at size 1.00. The pure score inversion
(without the argmax guard for empty sets) covers 90.36% / 95.16% at mean size
0.906 / 0.955 with 9.6% / 4.8% empty sets — i.e. exactly at target, as the published
method is designed to do; the guard converts those empty inversions (which occur
exactly on the most confident, usually correct samples) into correct singletons,
which is what lifts guarded coverage to 99.9%. Split conformal undercovers
(89.14% at α = 0.1, 94.55% at α = 0.05) with 10.9% / 5.4% empty sets.
Between the three conformal methods, **APS and RAPS tie** (identical coverage and
mean size to 3 decimals on val; RAPS's regulariser has nothing to regularise when
sets are singletons). Split conformal is the loser on val: smallest sets, but it
fails its coverage target and 10.9% of its sets are empty.

**Under shift (CRC-VAL, one frozen evaluation), APS/RAPS hold their nominal targets**
— 95.79% / 96.49% at α = 0.1 / 0.05 (RAPS 95.71% / 96.27%) at mean size 1.034 /
1.058 — while split collapses (63.3% / 74.4%, 36.5% / 25.4% empty) and top-1 drops
to 94.62% (above the 90% target but *below* the 95% target at α = 0.05). No
guarantee survives the shift; the buffer is guard-driven (the pure inversion covers
only 87.08% / 92.05% on CRC-VAL, below target) and thin: +1.2 / +1.9 points over
top-1 at +0.03 / +0.06 classes. The value of conformal prediction in this pipeline
is therefore entirely in the shifted regime — and it is a thin, guard-driven buffer,
not an efficiency win on in-distribution data.

## 1. Motivation

The #2 V3 engine triages by thresholding signals fitted on calib. It gives no
probabilistic statement of the form "the true class is in this set with probability
≥ 1 − α". Conformal prediction is the standard way to get such a statement, with a
finite-sample marginal coverage guarantee under exchangeability — no distributional
assumptions about the model, and it works on top of any scoring function, so it
slots onto the existing ensemble probabilities with no retraining.

The question #3 answers is practical, not theoretical: on *this* model — an
ensemble that is already 99.9% accurate and extremely confident in-distribution —
does conformal prediction buy anything, and which of the three standard methods
(split, APS, RAPS) behaves best? The answer turns out to be mostly about the
interaction between the methods and the model's confidence saturation, and it is
not the textbook answer.

## 2. Method

### 2.1 Probability source (no retraining, no .pkl loads)

All probabilities come from the #2 artifact `trust_engine_v3/results/logits.npz`
(verified: `L_calib (5, 10004, 9)`, `L_val (5, 10002, 9)`, `L_crcval (5, 7180, 9)`,
float32 — 5-seed REPRODUCTION MLP logits). Probabilities = softmax of the
**ensemble-mean logits** divided by the calib-fitted ensemble temperature
**T = 1.3098** (primary). The raw variant (T = 1.0) is also run and reported
(§2.4). Class order: ADI BACK DEB LYM MUC MUS NORM STR TUM.

### 2.2 Score definitions

Let π₁ ≥ π₂ ≥ … ≥ π₉ be the sorted probabilities for a sample, y its true class
at rank r (1-based), and u ~ U(0,1) a fresh draw per sample (seeded RNG, seed 0,
fixed draw order — calib first, then each evaluation in a fixed order — so every
number below is exactly reproducible).

| Method | Nonconformity score s(x, y) | Prediction set C(x) |
|---|---|---|
| **Split** | 1 − p_y | {y : 1 − p_y ≤ q̂} — can be **empty** |
| **APS** (Romano et al. 2020) | Σ_{j≤r} π_j − u·π_r | exact inversion: {y : Σ_{j≤r} π_j − u·π_r ≤ q̂} — a prefix of the sorted order, possibly empty; an empty inversion is replaced by the argmax (standard guard, e.g. TorchCP), so sets are always non-empty and always contain the argmax |
| **RAPS** (Angelopoulos et al. 2021) | APS score + λ·max(r − k_reg, 0) | same inversion with the penalty added to the running score before the threshold is applied; same argmax guard |

Quantile: q̂ is the ⌈(n+1)(1−α)⌉-th smallest calibration score (n = 10,004),
the standard finite-sample correction that gives P(y ∈ C(x)) ≥ 1 − α under
exchangeability. Calibration set = calib (10,004); evaluation = val (10,002);
targets α = 0.1 (90%) and α = 0.05 (95%).

### 2.3 RAPS regularisation choice

Primary: **k_reg = 1, λ = 0.01** — the values used in the RAPS paper's experiments,
taken as-is and **not tuned on any evaluation data**. Tuning them on calib would
have been defensible (calib is the calibration set), but the sensitivity check
(§3.4) shows it would have been pointless: every (k_reg, λ) combination in
{1, 2, 5} × {0.001, 0.01, 0.1} gives *identical* calib mean set size (1.001 at
α = 0.1). The regulariser only bites on sets larger than k_reg, and on this
data sets are almost always singletons, so λ is unidentifiable here. RAPS ≈ APS
is therefore a property of the data, not of the tuning.

### 2.4 Calibrated vs raw probabilities — justification and result

**Primary = calibrated (T = 1.3098).** Justification: APS/RAPS scores are
*cumulative probability masses* — they are only interpretable as "how much
probability mass must I accumulate to cover the truth" if the probabilities
are calibrated. The split score 1 − p_y is likewise a probability statement.
Temperature scaling preserves within-sample ranking, so the *ordering* behind
APS/RAPS is unchanged; only the magnitudes (and hence the quantiles) move.

**Result: the choice barely matters here.** Raw vs calibrated differ by ≤ 0.002
in coverage and ≤ 0.002 in mean set size everywhere (split α = 0.1: val 0.8916
raw vs 0.8914 calibrated; APS α = 0.1: size 1.001 raw vs 1.001 calibrated;
APS/RAPS q̂ identical to 6 decimals, 0.903971). One diagnostic difference:
the raw split q̂ is **3.8e-07** at α = 0.1 (3.0e-06 at α = 0.05) — *not*
exactly 0.0 as previously stated (0% of raw calib split scores are exactly
0.0; 92.8% are < 1e-6, median 1.6e-09). The threshold still demands
p ≥ 0.9999996, so the diagnosis stands: split conformal is degenerate on this
model. Calibration at least keeps q̂ positive (1.5e-05). Either way, split
conformal is degenerate on this model (§3.1), and the calibrated variant is the
reportable one.

### 2.5 Deterministic APS — a secondary check that failed instructively

A non-randomised APS variant (score = plain cumulative mass including the true
class) was also run. It is **unusable on this model**: q̂ = 0.99999998 at
α = 0.1 (0.99999999 at α = 0.05) — not 1.0 exactly as previously stated — and
with the deterministic scores saturating near 1.0 in float64, the inversion
includes ranks while the cumulative sum stays ≤ q̂, which stops at an
essentially arbitrary rank determined by float64 rounding — mean size
**4.59 on val (6.36 on CRC-VAL)** at α = 0.1 (5.17 / 6.75 at α = 0.05),
100% coverage. The randomisation term u·π_r is not a nicety here, it is
load-bearing: without it, APS collapses. Only the randomised APS is compared
in the main tables.

## 3. Results — VAL (10,002; optimistic, see caveat)

### 3.1 Head-to-head at matched alpha (calibrated probabilities)

| Method | α | q̂ | Coverage (target) | Mean size | Median | Singleton | Empty | Size dist. |
|---|---|---|---|---|---|---|---|---|
| **Split** | 0.1 | 1.5e-05 | **0.8914 (0.90)** ✗ | 0.891 | 1 | 89.1% | **10.9%** | 0: 1,086 · 1: 8,916 |
| **Split** | 0.05 | 6.9e-05 | **0.9455 (0.95)** ✗ | 0.946 | 1 | 94.6% | **5.4%** | 0: 545 · 1: 9,457 |
| **APS** | 0.1 | 0.9040 | 0.9990 (0.90) | 1.001 | 1 | 99.9% | 0% | 1: 9,992 · 2: 9 · 3: 1 |
| **APS** | 0.05 | 0.9504 | 0.9993 (0.95) | 1.002 | 1 | 99.8% | 0% | 1: 9,982 · 2: 19 · 4: 1 |
| **RAPS** | 0.1 | 0.9040 | 0.9990 (0.90) | 1.001 | 1 | 99.9% | 0% | 1: 9,992 · 2: 9 · 3: 1 |
| **RAPS** | 0.05 | 0.9504 | 0.9993 (0.95) | 1.002 | 1 | 99.8% | 0% | 1: 9,982 · 2: 19 · 3: 1 |
| Top-1 baseline | — | — | 0.9989 | 1.000 | 1 | 100% | 0% | 1: 10,002 |

Reading, method by method:

- **Split conformal undercovers at both alphas** (0.8914 vs 0.90; 0.9455 vs 0.95).
  This is not just binomial noise: z = −2.87 at α = 0.1 and z = −2.06 at α = 0.05
  against the target, both in the same direction. The mechanism: q̂ is set in the
  extreme tail of a score distribution concentrated near zero (90% of calib
  scores are < 1.5e-05), so a tiny difference in score distribution between calib
  and val — different slide mix across the random split, cf. the #1 caveat —
  moves effective coverage by ~1 point. The finite-sample guarantee is
  unconditional over calibration draws; this particular calib draw is mildly
  unlucky, and the score concentration amplifies it. Split sets are only ever
  size 0 or 1: the method degenerates into "singleton or empty", and the empty
  set is doing all the (under)coverage work. Calib coverage is 0.9001 / 0.9501
  by construction, as it must be.
- **APS/RAPS cover 0.9990 / 0.9993 — but the mechanism is the argmax guard, not
  the runner-up.** The pure score inversion (no guard) covers 0.9036 / 0.9516 at
  mean size 0.906 / 0.955 with 9.6% / 4.8% empty sets — exactly at target, as
  the published method is designed to do. The guard converts those empty
  inversions — which occur exactly on the most confident samples, almost always
  correct — into singletons, lifting coverage to 0.9990 / 0.9993. Calib coverage
  is 0.9997 / 0.9998, not 0.90 / 0.95 — the guarantee is a lower bound, and this
  model sits far above it. Mean size 1.001 means 99.9% of sets are singletons;
  the 9–19 pairs are the only non-trivial sets. APS buys 0.01 points of coverage
  over top-1 (0.9990 vs 0.9989 — a 1-sample difference) for 0.001 extra
  classes — the guarantee is vacuous on val, now honestly at singleton cost.
  (The pre-correction values, 0.9998 at size 1.905, were artifacts of the
  boundary-class bug; see the correction notice.)
- **RAPS ≡ APS** on val (identical q̂, identical coverage and mean size to 3
  decimals; size distributions differ by a single sample at α = 0.05). The
  λ = 0.01 penalty never changes a set: see §2.3.
- **The top-1 baseline is statistically indistinguishable from APS/RAPS on val**:
  99.89% coverage at size 1.00 vs 99.90% / 99.93% at size 1.001 / 1.002. The
  conformal guarantee is vacuous whenever top-1 accuracy already exceeds
  1 − α; conformal's job here is not efficiency but the *guarantee itself* —
  and that guarantee only starts paying under shift (§4).

### 3.2 Class-conditional coverage on val (α = 0.1, calibrated)

Marginal conformal methods carry **no** class-conditional guarantee, and split
shows it:

| Class | n | Split cov | Split size | APS cov | APS size | Top-1 cov |
|---|---|---|---|---|---|---|
| ADI | 1,041 | 0.9750 | 0.98 | 1.0000 | 1.00 | 1.0000 |
| BACK | 1,057 | 0.9489 | 0.95 | 1.0000 | 1.00 | 1.0000 |
| DEB | 1,151 | 0.8836 | 0.88 | 0.9983 | 1.00 | 0.9983 |
| LYM | 1,156 | 0.9792 | 0.98 | 0.9974 | 1.00 | 0.9974 |
| MUC | 890 | 0.8438 | 0.84 | 0.9978 | 1.00 | 0.9978 |
| MUS | 1,354 | 0.9298 | 0.93 | 1.0000 | 1.00 | 1.0000 |
| NORM | 876 | 0.9406 | 0.94 | 0.9989 | 1.00 | 0.9989 |
| STR | 1,045 | **0.6411** | 0.64 | 0.9990 | 1.00 | 0.9981 |
| TUM | 1,432 | 0.8694 | 0.87 | 0.9993 | 1.00 | 0.9993 |

Split's per-class coverage tracks per-class *confidence*, not per-class accuracy:
STR (the least confident class in-distribution) is covered only 64% of the time,
MUC 84%, while ADI/LYM sit at ~98% — a 34-point spread around the 90% marginal
target. APS is flat at ~1.0 everywhere because its sets are (guarded) singletons
and top-1 accuracy is ≥ 0.997 for every class on val — APS per-class coverage is
top-1 coverage plus the handful of second-class inclusions (one extra STR sample
at α = 0.1). (α = 0.05: split worst class STR 0.8038, MUC 0.9247; APS per-class
0.9983–1.0000, size ~1.00.)

### 3.3 RAPS sensitivity (calib only, α = 0.1)

All nine (k_reg, λ) combinations — k_reg ∈ {1, 2, 5}, λ ∈ {0.001, 0.01, 0.1} —
give **identical** calib results: coverage 0.9997, mean size 1.001, singleton
fraction 0.999. The regulariser is unidentifiable on this data (see §2.3);
no hyperparameter selection was performed on val or CRC-VAL.

### 3.4 Coverage conditional on the #2 V3 decision (val, calibrated)

V3 categories were replicated from the stored signals + frozen thresholds
(unit-tested to reproduce `decide.json` val counts exactly: Reliable 9,667,
Uncertain 6, OOD 199, Human Review Required 130). Conformal theory gives no
guarantee inside a data-dependent subset, so this is a diagnostic, not a claim:

| Method (α) | Reliable (n=9,667) | Flagged, any (n=335) | Uncertain (n=6) | OOD (n=199) | Human Review (n=130) |
|---|---|---|---|---|---|
| Split (0.1) | 0.9152, size 0.92 | 0.206, size 0.21 | 0.000, size 0.00 | 0.347, size 0.35 | **0.000, size 0.00** |
| Split (0.05) | 0.9661, size 0.97 | 0.352, size 0.35 | 0.000, size 0.00 | 0.593, size 0.59 | **0.000, size 0.00** |
| APS (0.1) | 1.000, size 1.00 | 0.973, size 1.03 | 1.000, size 1.00 | 0.995, size 1.00 | 0.938, size 1.08 |
| APS (0.05) | 1.000, size 1.00 | 0.979, size 1.08 | 1.000, size 1.00 | 0.995, size 1.00 | 0.954, size 1.20 |
| RAPS (0.1) | 1.000, size 1.00 | 0.970, size 1.03 | 1.000, size 1.00 | 0.995, size 1.00 | 0.931, size 1.07 |

Two findings:

- **Split conformal is not valid inside the V3 subsets — and the failure is
  informative.** Inside Reliable it covers 91.5% (above the 90% target, since
  Reliable contains no errors); inside Flagged it covers only 20.6%, and inside
  Human Review Required **0% — all 130 HRR samples get empty split sets**.
  Split's empty set and V3's flag fire on the same samples: both are triggered
  by low confidence. So an empty split set is, in practice, another "send to
  review" signal — but as a prediction set it is degenerate, and it means split
  conformal cannot be used as a reliability layer *within* the flagged subset.
- **APS/RAPS sets stay high inside both subsets** (Reliable 1.000, Flagged
  0.973 / 0.979, HRR 0.938 / 0.954 at α = 0.1 / 0.05) — empirically, not by
  guarantee. The flagged-subset coverage is lower than the pre-correction 0.994
  because the runner-up is no longer automatically included; the sets are
  essentially singletons (size 1.03–1.08 flagged). The 10 val errors: 9 sit in
  HRR, and APS covers 122/130 of the HRR samples at α = 0.1 (124/130 at
  α = 0.05). APS and RAPS are interchangeable here too.

## 4. Distribution shift — CRC-VAL (7,180; ONE frozen evaluation, reporting only)

No threshold, quantile, or hyperparameter was touched after seeing CRC-VAL.
Nothing below was used for selection.

| Method | α | Coverage (target) | Mean size | Singleton | Empty |
|---|---|---|---|---|---|
| **Split** | 0.1 | **0.6334 (0.90)** | 0.635 | 63.5% | **36.5%** |
| **Split** | 0.05 | **0.7435 (0.95)** | 0.746 | 74.6% | **25.4%** |
| **APS** | 0.1 | **0.9579 (0.90)** | 1.034 | 97.1% | 0% |
| **APS** | 0.05 | **0.9649 (0.95)** | 1.058 | 95.3% | 0% |
| **RAPS** | 0.1 | **0.9571 (0.90)** | 1.032 | 97.2% | 0% |
| **RAPS** | 0.05 | **0.9627 (0.95)** | 1.050 | 95.7% | 0% |
| Top-1 baseline | — | 0.9462 | 1.000 | 100% | 0% |

- **Split collapses under shift.** Coverage falls 26–21 points below target
  and more than a third of sets are empty at α = 0.1. The q̂ fitted on calib
  (1.5e-05) demands p ≥ 0.999985; under shift the model is far less confident,
  so the threshold excludes almost everything — including the true class.
  Per-class (α = 0.1): STR **0.090** (n = 421), ADI 0.456, MUC 0.471, DEB 0.555,
  MUS 0.622, LYM 0.704, TUM 0.766, NORM 0.853, BACK 0.985. Split conformal is
  not a usable reliability layer under shift on this model.
- **APS/RAPS hold their nominal targets under shift** (0.958/0.965 vs 0.90/0.95)
  at mean size ~1.03/1.06 — essentially singletons. The mechanism is the
  argmax guard, not the runner-up: the pure inversion (no guard) covers only
  0.871/0.921 on CRC-VAL, below target; the guard converts the 8.9%/4.6%
  empty inversions — which occur on confident samples — into usually-correct
  singletons. So the shift-regime buffer is guard-driven, and it is thin:
  +1.2/+1.9 points over top-1 (0.9462) at +0.03/+0.06 classes. The one class
  APS cannot cover is STR (α = 0.1: coverage 0.6295, size 1.24; α = 0.05:
  0.6556, size 1.38) — STR's top-1 accuracy on CRC-VAL is only 0.5724 and
  its top-2 still misses ~35–37% of cases. MUS is also weak (0.8649 at
  α = 0.1, 0.9122 at α = 0.05), then ADI (0.9634/0.9686); every other class
  is ≥ 0.993 at α = 0.1. So even the best method cannot cover the classes
  the model itself cannot rank.
- **The top-1 baseline is the informative comparator under shift**: 0.9462
  clears the 90% target but *fails* the 95% target at α = 0.05. APS/RAPS are
  the only methods that clear both targets under shift — that, and not val
  efficiency, is the case for conformal prediction in this pipeline. The
  margin is thin (+1.9 points at α = 0.05) and guard-driven; see the audit
  report for the pure-inversion numbers.

## 5. Exchangeability — assumptions, stated explicitly

Conformal's marginal guarantee P(y ∈ C(x)) ≥ 1 − α holds only if calibration
and test samples are **exchangeable** (i.i.d. is sufficient). On this data:

1. **Calib vs val: exchangeable only approximately.** Both are random
   image-level splits of the same 100K pool, but #1 established that the 100K
   tiles come from only 86 slides with no slide/patient key, so same-slide
   tiles almost certainly mix across train/val/calib. Strict exchangeability
   is therefore violated in an unquantifiable way: tiles from the same slide
   are correlated, and the split does not respect that correlation. The
   empirical consequence is visible in §3.1 — split conformal undercovers val
   by ~1 point at both alphas (z ≈ −2.9, −2.1), consistent with calib/val
   score distributions differing slightly by slide mix. All val coverage
   numbers must be read with this caveat, on top of the general val-optimism
   caveat.
2. **Calib vs CRC-VAL: NOT exchangeable, and no coverage guarantee applies.**
   CRC-VAL is a different patient cohort (25 TCGA patients, different
   acquisition), with a different class distribution (e.g. DEB 4.7% vs 11.5%
   in 100K) and a different error profile (STR/MUS texture confusion). The
   §4 numbers are a *measurement of degradation*, not a guarantee — APS/RAPS
   happening to stay above target there is a property of this model and this
   shift, and must not be quoted as "conformal guarantees 98% coverage under
   shift". A different shift could break it the way it broke split.
3. **No class-conditional guarantee anywhere.** Marginal methods guarantee
   average coverage only. §3.2/§4 show per-class coverage ranging 0.64–0.98
   (split, val) and 0.09–0.99 (split, CRC-VAL). Class-conditional (Mondrian)
   conformal would be needed for per-class guarantees — a possible follow-up,
   not done here.
4. **Randomisation.** APS/RAPS results depend on seeded RNG draws (seed 0).
   A different seed moves individual sets but not the aggregate numbers
   materially (the q̂ values are stable: APS q̂ = 0.903971 identical for raw
   and calibrated probabilities). The deterministic APS variant was tested
   and rejected (§2.5). The audit (2026-12-07) corrected the APS/RAPS set
   construction from the prefix rule to the exact inversion + argmax guard;
   see the correction notice at the top and the audit report.

## 6. Limitations

1. **The guarantee is vacuous in-distribution** (§3.1): top-1 accuracy
   (99.89%) exceeds both targets, so conformal adds ~0.001 classes on val for
   ~0.01 points of coverage. Its value is the shifted-regime buffer (§4) —
   thin (+1–2 points over top-1, guard-driven) — and the formal guarantee
   itself — not val efficiency.
2. **Split conformal is degenerate on this model**: scores concentrated in a
   ~1e-5-wide region near zero, q̂ ≈ 1.5e-05, sets only ever size 0 or 1,
   undercoverage on val, collapse under shift. Not recommended for this
   pipeline.
3. **APS ≡ RAPS here**: the RAPS regulariser is unidentifiable (§2.3/§3.3)
   because sets are almost always singletons. RAPS's advantage (smaller sets
   on hard samples) cannot manifest on a model this confident; it might matter
   on a weaker or less confident head.
4. **Small-error statistics on val**: 10 val errors. APS's 0.9990 vs top-1's
   0.9989 is a 1-sample difference. The CRC-VAL numbers (380 errors) are the
   statistically solid ones.
5. **Calib is small for the tail the methods need**: the split q̂ is the
   9,005th of 10,004 scores sitting in a 1e-5-wide region — a 10× larger calib
   set would pin it down better. (Same thin-calib caveat as #2's thresholds.)
6. **V3-conditional coverage (§3.4) is diagnostic only**: conditioning on the
   V3 decision breaks exchangeability, so no guarantee is claimed there;
   APS holding up inside the flagged subset is empirical, not proven.
7. **The reported APS/RAPS coverage is guard-driven**: the pure score inversion
   covers 0.904/0.952 on val and 0.871/0.921 on CRC-VAL (α = 0.1/0.05). The
   guard (empty inversion → argmax singleton) is standard practice and
   preserves validity, but the reported coverage is the *guarded variant's*,
   not the published APS's. The audit report carries the pure-inversion
   numbers for comparison.

## 7. Compute used

- VM: ~1.5 shared CPUs, ~6 GB RAM, no GPU. The whole run took **0.9 s**
  of compute (logits already computed in #2; no retraining, no embedding
  reloads — only 5×(10k×9) float32 arrays). The dominant cost was writing
  this report.
- Venv: `workspace/medtrust-v3/venv` (numpy/scipy/scikit-learn/torch CPU).
- Nothing under `workspace/space-build`, `workspace/medtrust-v3/integrity`,
  or `workspace/medtrust-v3/trust_engine_v3` was modified. No frozen `.pkl`
  model was loaded. No Drive writes.

## 8. Files

- Code: `workspace/medtrust-v3/conformal/` — `scores.py` (ensemble
  probabilities, split/APS/RAPS scores, finite-sample quantile), `conformal.py`
  (`ConformalPredictor`, top-1 baseline), `evaluate.py` (set metrics,
  per-class coverage, V3-rule replication for conditional coverage),
  `run_conformal.py` (calib fit → val + one frozen CRC-VAL eval, calibrated
  and raw variants, deterministic-APS check, RAPS sensitivity grid),
  `tests/test_conformal.py` (**18 tests, all passing** — incl. quantile
  exactness, RAPS(λ=0) ≡ APS, empty-set behaviour, coverage on synthetic
  exchangeable data, exact replication of the #2 V3 val operating point
  from stored signals, and 4 audit regression tests pinning the exact
  inversion, the boundary class, the empty-set guard, and RAPS(λ=0) ≡ APS
  sets).
- Results: `workspace/medtrust-v3/conformal/results/conformal_results.json`
  (all methods × alphas × splits × probability variants, per-class tables,
  V3-conditional coverage, RAPS sensitivity grid).
- Audit report: `workspace/your_files/medical-ai-trust-conformal-audit-v3.md`
  (independent audit, 2026-12-07: 10 checks, method-fidelity bug found and
  fixed, results recomputed — verdict FAIL on the original implementation,
  corrected implementation verified).

## 9. Recommendation for the pipeline

- **Adopt randomised APS (α = 0.05) as the conformal layer**, on calibrated
  ensemble probabilities, fitted on calib. It is the only method that clears
  its target both in-distribution and under shift, never returns an empty set,
  and stays valid inside the V3 Reliable and flagged subsets empirically.
  RAPS adds nothing measurable on this data (identical results); keep APS for
  simplicity, and revisit RAPS if a future head is less confident. **Do not
  adopt split conformal** (undercovers on val, collapses under shift) or
  deterministic APS (degenerate, mean size 4.6 on val / 6.4 on CRC-VAL).
- Operational note: on val, APS sets are singletons 99.9% of the time — the
  honest price of a 95% coverage statement from this model is ~0.002 extra
  classes, because the guard converts empty inversions into correct
  singletons. Where a single answer is required, the V3 Reliable/flagged
  triage (§3.4) remains the decision layer; conformal sets are the
  *uncertainty display* on top of it, most useful inside the flagged subset
  (where APS covers 97.3% at α = 0.1).
- Open follow-up (not this step): Mondrian (class-conditional) conformal for
  per-class guarantees, especially STR — the one class APS cannot cover under
  shift (0.63–0.66).
