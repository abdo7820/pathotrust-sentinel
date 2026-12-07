# Medical AI Trust — Improvement #2: Advanced Trust Engine V3

**Date:** 2026-12-07 · **Status:** COMPLETE · **Code:** `workspace/medtrust-v3/trust_engine_v3/`
(10 pytest tests passing) · **Results:** `workspace/medtrust-v3/trust_engine_v3/results/`

> **Val-optimism caveat (from #1, carried on every val-based number in this report):**
> slide-level disjointness cannot be determined — no slide/patient key exists, and the
> 100K tiles come from only 86 slides, so the random image-level split almost certainly
> mixes same-slide tiles across train/val/calib. **Val metrics are optimistic; only
> CRC-VAL (disjoint 25-patient cohort) is a clean generalisation estimate.**

## 1. Research motivation

The frozen v2 TrustEngine decides on three signals — calibrated confidence, predictive
entropy, and KNN(k=10) OOD distance — with thresholds fitted on calib. Its v2 operating
point is strong (val: 12/12 errors caught, 0% error among reliable, 9.35% review;
CRC-VAL: 397/397 caught, 0% reliable error, 54.01% review), but it leaves information
on the table:

- **Margin** (top1 − top2 probability) is a sharper near-boundary signal than entropy
  alone: two samples can have identical entropy with very different margins.
- **Ensemble mutual information** (epistemic uncertainty across 5 MLP seeds) separates
  "the model is uncertain" from "the members disagree". v2's own M7 analysis found
  ensemble MI error-detection AUROC 0.9974 vs entropy 0.9971 on val — a small but real
  edge, and mean MI was 0.0006, i.e. members agree almost always, so MI fires rarely
  and specifically.
- **Mahalanobis distance** (class-conditional Gaussians, Ledoit–Wolf covariance) and
  **energy score** (−T·logsumexp of logits) are OOD detectors with different failure
  modes from KNN: KNN is local, Mahalanobis is global-Gaussian, energy is logit-space.
  v2's LOCO tuning found no single winner (KNN k=10 most robust; Mahalanobis alone
  worse; KNN+Mahalanobis combo worse than KNN10 on both held-out classes), so V3 does
  not replace KNN — it adds the other two as *additional votes* in a count-based rule,
  so a sample is only auto-flagged OOD when at least one detector fires, and escalated
  to human review when uncertainty compounds.

V3 therefore combines **7 signals** into a **4-category adaptive decision**
(Reliable / Uncertain / OOD / Human Review Required) with **no arbitrary thresholds**:
every threshold is fitted on CALIB under the v2 risk constraint (accepted-set error
≤ 0.01), and the single free parameter (a shared percentile) is chosen by grid search
on CALIB.

## 2. Method

### 2.1 REPRODUCTION heads (no frozen model loaded)

No v1/v2 `.pkl` model was loaded at any point. Five MLP heads were retrained from the
staged phikon2 embeddings with the documented recipe — `Classifier(kind="mlp",
n_classes=9, seed=s, class_weight="balanced")`, i.e. MLP (512,), alpha 1e-3,
early_stopping=True, internal StandardScaler — for seeds 0–4, on train (79,994).
Seed 0 is the primary single head used for the v2-rule comparison. All results below
are labelled **REPRODUCTION**.

### 2.2 Signals (per sample)

| Signal | Definition | Trigger |
|---|---|---|
| conf | calibrated max probability (ensemble-mean logits, temperature on calib) | < conf_thr |
| entropy | entropy of calibrated ensemble-mean probs | > ent_thr |
| margin | top1 − top2 of calibrated ensemble-mean probs | < margin_thr |
| MI | mutual information across the 5 seeds (total − expected entropy) | > mi_thr |
| knn | KNN(k=10) cosine distance to train embeddings | > knn_thr |
| maha | Mahalanobis distance, Ledoit–Wolf shared covariance (fit on stratified 36k train subsample, 4k/class) | > maha_thr |
| energy | −T·logsumexp(calibrated ensemble-mean **raw** logits) | > energy_thr |

Energy is computed on raw logits deliberately: logsumexp of log-probs is identically
~0, so an energy score built on log-probs carries no information (caught by unit
test `test_energy_varies_with_logit_scale`).

### 2.3 Decision rule

Let n_unc = # uncertainty signals triggered (conf/entropy/margin/MI) and
n_ood = # OOD signals triggered (knn/maha/energy):

- **Reliable Prediction:** n_unc = 0 and n_ood = 0 (accepted set)
- **Uncertain Prediction:** n_unc = 1 and n_ood = 0
- **OOD Detection:** n_ood ≥ 1 and n_unc < 2
- **Human Review Required:** n_unc ≥ 2 (with or without OOD signals)

Review set = everything not Reliable. The count-based rule needs no extra "watch"
threshold: escalation to human review is defined purely by compounding signals.

### 2.4 Threshold optimisation (CALIB only) + risk constraint

Constraint (v2 constraint, kept unchanged — no justification to change it: it is the
operating definition of "reliable" the whole v2 validation was built on):
**accepted-set (Reliable) error ≤ 0.01 on CALIB.**

1. `conf_thr`: the v2 method — smallest calibrated confidence such that accepting on
   confidence alone has error ≤ 0.01 on calib.
2. Every other signal gets a threshold from **one shared percentile q**: uncertainty
   signals at the q-th percentile among calib-correct samples (margin at the
   (100−q)-th), OOD signals at the q-th percentile of all calib (all in-distribution).
3. q is chosen by grid search over {90, 92.5, 95, 97.5, 99} on CALIB: the smallest
   review rate whose accepted-set error ≤ 0.01. If no q satisfies the constraint,
   the q with the smallest accepted-set error is chosen and the violation is reported.

### 2.5 Validation protocol

- Thresholds frozen on CALIB → operating point evaluated on VAL.
- v2 comparison: the **frozen v2 rule** (conf ≥ 0.5594, entropy ≤ 8.16e-05,
  KNN ≤ 0.2301) applied to the **same REPRODUCTION seed-0 head**, so the
  comparison isolates the engine, not the head. Frozen-v2-head numbers
  (val acc 0.9988, 12 errors, 9.35% review) are quoted for reference only.
- Ablation at **matched risk**: every variant's thresholds re-fit on CALIB under the
  same constraint (accepted-set error ≤ 0.01); variants compared on VAL by review
  rate, errors caught, and error among reliable.
- CRC-VAL: **one frozen evaluation, reporting only**, after thresholds were frozen
  and the operating point chosen on VAL. Never tuned or selected on.

## 3. Results

All numbers below are **REPRODUCTION** (heads retrained from the staged embeddings).
Frozen-v2-head numbers are quoted from the v2 record for reference.

### 3.1 Reproduction heads vs the frozen v2 head (VAL, 10,002)

| Head | Val acc | Val errors |
|---|---|---|
| Frozen v2 head (record) | 0.9988 | 12 |
| Reproduction seed 0 (primary) | 0.9984 | 16 |
| Reproduction seed 1 / 2 / 3 / 4 | 0.9987 / 0.9984 / 0.9982 / 0.9992 | 13 / 16 / 18 / 8 |
| **Ensemble mean (5 seeds)** | **0.9990** | **10** |

The reproduction gap is explicit and within the known seed variance (val errors
8–18 across seeds; the v2 CV sweep found the same spread). The ensemble (0.9990)
reproduces v2's own ensemble finding exactly (v2: 0.9990 vs single 0.9988).
Temperatures fitted on calib: ensemble T = 1.3098, seed-0 T = 1.2510 (frozen v2:
T = 1.172).

**Seed variance explodes under shift (CRC-VAL, frozen evaluation):** single-seed
CRC-VAL accuracy spans **0.9149 (seed 0) – 0.9556 (seed 2)** — a 4-point spread,
vs 0.1 points on val. Members agree on 99.75% of val but only 92.62% of CRC-VAL.
The frozen v2 head (0.9447) sits inside this range: one seed's draw. The ensemble
(0.9471) beats 4 of 5 single seeds (mean single-seed 0.9408) and, crucially, makes
accuracy far less of a lottery. This is also why ensemble MI is so informative
under shift (mean MI: calib 0.00046, val-correct 0.00071, val-errors 0.116,
CRC-VAL 0.0258).

### 3.2 Thresholds fitted on CALIB (10,004; ensemble makes 5 errors there)

Chosen shared percentile **q = 99** (grid {90, 92.5, 95, 97.5, 99}):

| Threshold | Value |
|---|---|
| conf | 0.5181 |
| entropy | 0.01245 |
| margin | 0.9972 |
| MI | 0.001007 |
| KNN | 0.2879 |
| Mahalanobis | 2475.5 |
| energy | 3.04e-05 |

Calib operating point: review 3.06%, 5/5 errors caught, accepted-set error 0.0 —
constraint (≤ 0.01) met. **Honest caveat:** with only 5 calib errors the constraint
barely binds — every q in the grid satisfied it, so the search degenerated to
"pick the q with the smallest review rate" (the loosest, 99). The calib fit is
therefore weak evidence on its own; the val and CRC-VAL results below are the
real test of the operating point, and they hold up.

### 3.3 VAL operating point vs v2 (10,002)

| System | Review rate | Errors caught | Error among reliable |
|---|---|---|---|
| **V3 full (7 signals, ensemble)** | **3.35%** | **10/10** | **0.0%** |
| v2 rule on reproduction seed-0 (frozen v2 thresholds) | 19.88% | 16/16 | 0.0% |
| Frozen v2 head (record) | 9.35% | 12/12 | 0.0% |

**Verdict on val: V3 beats v2.** Review 3.35% vs 9.35% frozen (−6.0 points, −64%
relative) with all 10 errors caught and 0% error among the 9,667 reliable
predictions. Val category split: Reliable 9,667 (0 errors), Uncertain 6 (0),
OOD Detection 199 (1 error), Human Review Required 130 (9 errors).

Two qualifications, stated plainly:

1. Part of the win is the **ensemble head** (10 errors to catch vs the frozen
   head's 12), not the engine alone. The engine-only comparison is the ablation
   (§3.4): same ensemble head, v2's 3 signals under the V3 rule → 2.15% review
   but 9/10 caught and 1 error left in Reliable.
2. The v2-rule reproduction review (19.88%) is much worse than the frozen v2
   head's 9.35% because **v2's thresholds do not transfer across heads**: the
   frozen entropy threshold (8.16e-05) was fitted to the frozen head's entropy
   distribution (T = 1.172); the reproduction seed-0 head (T = 1.251) has a
   shifted entropy distribution, so the same threshold flags ~20% of val. V3
   refits every threshold on calib for its own head and signals — that
   refitting, not just the extra signals, is doing work here.

### 3.4 Ablation (VAL, matched risk — every variant's thresholds re-fit on CALIB under the same ≤ 0.01 constraint)

| Variant | Calib review | Val review | Val errors caught | Val reliable error |
|---|---|---|---|---|
| v2 signals (conf+entropy+KNN) | 1.78% | 2.15% | 9/10 | 0.0102% (1/9,787) |
| + margin | 1.82% | 2.17% | 9/10 | 0.0102% |
| + Mahalanobis | 2.46% | 2.67% | 9/10 | 0.0102% |
| + energy | 3.06% | 3.31% | **10/10** | **0.0%** |
| **full V3 (+ ensemble MI)** | 3.06% | **3.35%** | **10/10** | **0.0%** |

Reading: margin adds nothing on val (same 9/10, +0.02 pts review);
Mahalanobis adds nothing either (+0.5 pts review, still 9/10) — consistent with
v2's LOCO finding that Mahalanobis is the weakest OOD detector here. **Energy is
the component that catches the 10th error** (the confidently-wrong LYM→NORM at
conf 0.9999, caught only by MI + energy). MI on its own is the strongest single
error detector on val: it flags 1.28% of val and catches **10/10** errors alone
(entropy 9/10, margin 9/10, energy 6/10, KNN 3/10, Mahalanobis 2/10, conf 0/10 —
confidence flags nothing, as in v2's diagnostic). Adding MI to the full rule
costs only +0.04 pts review (3.31% → 3.35%) for redundancy on that error.
Net: the 4 extra signals cost +1.2 pts of review (2.15% → 3.35%) and buy the
last error plus a zero-error reliable set. With only 10 val errors, the 9/10 →
10/10 difference is a single sample — the CRC-VAL result (§3.5) is the
evidence that the trade is real, not val noise.

### 3.5 CRC-VAL — single frozen evaluation, reporting only (7,180)

| System | Acc | Macro F1 | Review rate | Errors caught | Error among reliable |
|---|---|---|---|---|---|
| **V3 full (frozen thresholds)** | **0.9471** | **0.9195** | **40.17%** | **380/380** | **0.0%** |
| Frozen v2 head (record) | 0.9447 | 0.924 | 54.01% | 397/397 | 0.0% |
| v2 rule on reproduction seed-0 | 0.9149 | 0.8964 | 68.15% | 611/611 | 0.0% |

**Verdict on CRC-VAL: V3 beats v2 where it matters.** Review 40.17% vs 54.01%
(**−13.84 points, −25.6% relative — 994 fewer cases sent to review**) with all
380 errors caught and 0 errors among the 4,296 reliable predictions. The
accuracy (+0.24 pts) and macro-F1 (−0.0045) differences are inside CRC-VAL's
~0.5% resolution limit and are **not** claimed as wins. Per-class F1 (ensemble):
STR 0.62 (v2: 0.6853 — worse), MUS 0.749 (v2: 0.7241 — better), all others
0.96–1.00; the STR/MUS texture confusion is unchanged by the trust engine, as
expected — the engine triages errors, it does not fix the head.

CRC-VAL category split: Reliable 4,296 (0 errors), Uncertain 9 (1 error),
OOD Detection 1,913 (46 errors), Human Review Required 962 (333 errors). Under
shift, most errors land in Human Review (compounding uncertainty signals),
not in pure OOD — the 4-category split earns its keep here. OOD flag rates on
CRC-VAL vs calib (q=99 ⇒ 1% on calib): KNN 30.1%, Mahalanobis 13.9%,
energy 17.3% — the shift is visible in all three detectors, KNN most sensitive.

The v2-rule reproduction CRC-VAL review (68.15%) is inflated by seed 0 being
the worst seed on CRC-VAL (0.9149); the like-for-like comparison is V3 vs the
frozen v2 head above.

### 3.6 Engine smoke test

`TrustEngineV3.report()` on 3 val embeddings: correct statuses, 0.66 s/report
single-sample (v2: ~0.4 s; the extra cost is 5 members + Mahalanobis — batch
vectorisation, improvement #9's territory, not this step's). Example report in
`results/decide.json` (`engine_smoke_test`).

## 4. Limitations

1. **Val optimism (#1 caveat):** every val number above is optimistic — same-slide
   tiles are almost certainly mixed across train/val/calib. The CRC-VAL numbers
   are the clean estimates; the val numbers show the operating point behaves, not
   its true error rate.
2. **Thin calib constraint:** only 5 ensemble errors on calib, so the ≤ 0.01
   risk constraint barely binds and q = 99 was chosen by review-rate
   minimisation, not by a binding risk trade-off. A larger or harder calib set
   would pin the operating point down more firmly.
3. **Small-error statistics:** 10 val errors / 380 CRC-VAL errors. The val
   ablation differences (9/10 vs 10/10) are single samples; the CRC-VAL review
   reduction (−13.84 pts on 7,180) is the statistically solid claim.
4. **Threshold transfer:** v2's frozen thresholds failed on the reproduction head
   (19.88% val review) — thresholds are head-specific. Anyone swapping the head
   must refit on calib; V3's thresholds are tied to this 5-seed ensemble.
5. **Mahalanobis fitted on a 36k subsample** (4k/class) for memory reasons;
   KNN on the full train. No evidence this hurt (Mahalanobis added nothing on
   val either way), but it is a deviation from a full-train fit.
6. **No accuracy win claimed:** ensemble acc/macro-F1 on CRC-VAL are within
   noise of v2. The engine improves triage (review rate at zero reliable error),
   not the classifier.
7. **Single-sample latency** (0.66 s/report) is unoptimised; batch use should
   vectorise KNN/Mahalanobis scoring (see #9).

## 5. Compute used

- VM: ~1.5 shared CPUs, ~6 GB RAM (7.9 GB total, other agents competing),
  no GPU. `OMP_NUM_THREADS=4`.
- 5 MLP fits on train (79,994 × 1024): 1,555 s total (~5–7 min each,
  n_iter 21–31). Full run: **39.4 min** end to end (stages 1–4).
- Memory: 100k×1024 float32 ≈ 410 MB; float64 copies during StandardScaler /
  MLP fit and Mahalanobis fit were the peak — the 36k Mahalanobis subsample
  was chosen to keep peak under control. KNN scoring (27k queries vs 80k
  train) took ~12 min of stage 2.
- No GPU, no Drive writes, no re-downloads (shards already staged locally).

## 6. Files

- Code: `workspace/medtrust-v3/trust_engine_v3/` — `data.py` (shard loading,
  `weights_only=True`), `signals.py` (7 signals, reuses verified v2
  `medtrust` modules read-only), `thresholds.py` (calib fitting + 4-category
  rule + v2 rule), `heads.py` (REPRODUCTION ensemble), `engine.py`
  (`TrustEngineV3.report`), `run_v3.py` (checkpointed 4-stage runner),
  `tests/test_trust_engine_v3.py` (**10 tests, all passing** — incl. a
  regression test for the energy-on-log-probs bug caught during development).
- Results: `workspace/medtrust-v3/trust_engine_v3/results/` — `logits.npz`
  (member logits), `signals.npz` (all 7 signals per split), `decide.json`
  (thresholds, val + ablation), `crcval.json` (single frozen evaluation),
  `analysis.json` (per-seed CRC-VAL acc, macro F1, single-signal diagnostics),
  `run_v3.log`.
- Nothing under `workspace/space-build`, `workspace/medtrust-v3/integrity`,
  or any v1/v2 artifact was modified. No frozen `.pkl` model was loaded.

