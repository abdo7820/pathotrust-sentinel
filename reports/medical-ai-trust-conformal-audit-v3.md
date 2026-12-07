# Medical AI Trust — Improvement #3 Audit: Conformal Prediction

**Date:** 2026-12-07 · **Auditor:** independent subagent (full re-verification from code;
no prior trace assumed correct) · **Scope:** `workspace/medtrust-v3/conformal/` only
(`scores.py`, `conformal.py`, `evaluate.py`, `run_conformal.py`,
`tests/test_conformal.py`, `results/conformal_results.json`) · **Read-only elsewhere:**
`workspace/medtrust-v3/trust_engine_v3/results/logits.npz` (REPRODUCTION 5-seed logits)

> **Val-optimism caveat (from #1, carried on every val-based number in this report):**
> slide-level disjointness cannot be determined — no slide/patient key exists, and
> the 100K tiles come from only 86 slides, so the random image-level split almost
> certainly mixes same-slide tiles across train/val/calib. **Val metrics are
> optimistic; only CRC-VAL (disjoint 25-patient cohort) is a clean generalisation
> estimate.**

## Verdict: FAIL (as-found implementation) — bug confirmed, fix applied and verified

The as-found implementation contained a **method-fidelity bug** in `predict_sets`
(`conformal.py`): the APS/RAPS set construction was the smallest prefix whose
running randomised score *reached* q̂ — always keeping the boundary class — instead
of the published construction, which is the exact inversion of the score and drops
the boundary class with probability V. The implementation was a valid conservative
conformal procedure (coverage held), but it was **not APS/RAPS as published**, and
on this data the deviation added exactly **+1.000 classes/sample** to every APS/RAPS
set and inflated coverage by ~10 points, materially changing every headline
APS/RAPS conclusion in the #3 report.

The bug was confined to set construction. Scores (`aps_scores`, `raps_scores`,
`split_scores`) and the finite-sample quantile are **correct**, split conformal is
**correct**, and the top-1 baseline is unaffected. The fix is minimal (one
inclusion condition + the standard argmax guard), the 4 new regression tests fail
on the restored buggy code and pass on the fixed code, all 18 tests pass, and all
results were recomputed from the stored logits with no retraining and no CRC-VAL
tuning. The corrected #3 report carries the new numbers; the recommendation
("adopt randomised APS α = 0.05") survives, with the guard disclosed as the
mechanism that produces the reported coverage.

## 1. What the code actually did (traced, not assumed)

### 1.1 Scores — CORRECT

`scores.py`, traced line by line against the published definitions:

- `ensemble_probs`: softmax over the 5-seed mean logits, temperature division
  (T = 1.3098 fitted on calib; raw T = 1.0 variant). ✓
- `aps_scores`: sorts probabilities descending, cumulative sum, subtracts
  u·π_r at the true class's rank r, where u ~ U(0,1) is drawn from the shared
  RNG. This is exactly the Romano et al. (2020) APS score, S-function eq. (5):
  s(x,y) = Σ_{j≤r} π_j − u·π_r. ✓
- `raps_scores`: same, plus λ·max(r − k_reg, 0) with k_reg = 1, λ = 0.01
  (RAPS paper defaults, not tuned). Exactly the Angelopoulos et al. (2021)
  RAPS score, eq. (4). ✓
- `split_scores`: 1 − p_true. ✓
- `finite_sample_quantile`: sorts the calib scores, k = ceil((n+1)(1−α)),
  capped at n, returns scores[k−1] — the standard ⌈(n+1)(1−α)⌉-th smallest.
  APS q̂ = 0.903971 (α = 0.1), 0.950469 (α = 0.05); split q̂ = 1.53e-05 /
  6.92e-05. ✓

### 1.2 Set construction — THE BUG

`conformal.py::predict_sets`, as found:

- **Split:** {y : 1 − p_y ≤ q̂} — the correct inversion; can be empty. ✓
- **APS/RAPS:** the smallest prefix whose running randomised score **reached**
  q̂ (`score_cum >= qhat`), always keeping the boundary class. ✗

The published construction (Romano et al. 2020, Algorithm 1 / S-function eq. (5);
Angelopoulos et al. 2021, eq. (4); the R `conformal_aps` package: "the prediction
set is the exact inversion of that score"; TorchUncertainty `ConformalClsAPS`:
C(x) = {c : s(x,c) ≤ q̂}) is the **exact inversion**: include class y iff its
score s(x,y) ≤ q̂. The two formulations are equivalent up to one conservative
boundary class — the prefix rule is a superset of the inversion, so coverage is
≥ 1−α and the procedure is valid — but they are **not the same method**. On this
data the boundary class is almost always a real second class (q̂ ≈ 0.904 while
p_top ≈ 1), so the prefix rule adds a class to 99.9% of sets.

The fix (applied after documenting the finding): exact inversion
(`score_cum <= qhat`) plus the standard empty-set guard (empty inversion →
singleton {argmax}, as in TorchCP), so sets stay non-empty and always contain the
argmax. Fit, scores, quantile, and RNG handling are untouched. The guard is
disclosed wherever the corrected numbers appear: the reported coverage is the
*guarded variant's*, not the published APS's.

## 2. The 10 checks

### Check 1 — Score calculation traced ✓ (scores correct)

Traced `aps_scores`, `raps_scores`, `split_scores`, `finite_sample_quantile`
against Romano et al. (2020) and Angelopoulos et al. (2021). All match the
published definitions exactly (see §1.1). The bug is confined to set
construction; no score or quantile value changed in the fix (APS q̂ = 0.903971
identical before and after).

### Check 2 — Prediction-set inclusion condition traced ✓ (bug found here)

Split: inversion, correct. APS/RAPS (as found): prefix rule `score_cum >= qhat`,
always keeping the boundary class. Published: inversion `score_cum <= qhat`.
The `>=` in set construction is not automatically a bug in general — the
prefix rule is a valid conservative conformal procedure — but it is not APS/RAPS
as published, and on this data it changes every set. Confirmed by Check 3.

### Check 3 — Independent reference implementation ✓ (deviation = exactly one boundary class)

Wrote a separate reference from the Romano/Angelopoulos definitions
(`/tmp/audit_conformal/ref_check.py`; does not copy the audited code) and compared
on all 8 real evaluations (val + CRC-VAL × α = 0.1/0.05 × APS/RAPS) and on
Dirichlet synthetic data:

- Scores: identical to the audited implementation.
- Sets: the inversion (reference) is a subset of the prefix rule (audited code),
  differing **only by the boundary class**; 0 prefix-mismatches — i.e. the
  prefix rule is exactly the inversion + the boundary class, on every sample.
- Measured impact: the prefix rule adds exactly **+1.000 classes/sample** to
  every APS/RAPS set.

### Check 4 — Hand-computed toy examples ✓

| Case | Inversion (published) | Prefix rule (as found) |
|---|---|---|
| [0.6, 0.3, 0.1], u = 0.5, q̂ = 0.9 — scores 0.3 / 0.75 / 0.95 | {0, 1} | {0, 1, 2} |
| Highly confident [0.99, 0.005, 0.005], u = 0.5, q̂ = 0.9 — scores 0.495 / 0.9925 / 0.9975 | {0} | {0, 1} |
| Empty-set edge: u = 0, q̂ = 0.5, [0.6, 0.3, 0.1] — rank-1 score 0.6 > 0.5 | {} (guard → {0}) | {0} |
| Deterministic toy pinning the boundary class: calib all [0.99, 0.005, 0.005] → q̂ = 0.99; test [0.6, 0.3, 0.1] | {0, 1} | {0, 1, 2} |

All four match the reference. The last toy is now a regression test
(`test_aps_boundary_class_deterministic_toy`).

### Check 5 — Highly confident predictions ✓ (fixed behaviour correct)

With the fix, on 500 highly-confident synthetic samples: the pair rate was
44/500 (8.8%), **exactly matching the u-threshold formula** P(u < 1 − q̂/π₁);
the rest were singletons; **no set was empty** (the guard). The as-found prefix
rule would have returned a pair on essentially every such sample.

### Check 6 — RAPS(λ = 0) ≡ APS ✓

Verified in scores *and* sets, on the reference and on the fixed implementation:
λ = 0 removes the penalty exactly, so RAPS scores and sets equal APS scores and
sets. A regression test pins this (`test_raps_lambda_zero_equals_aps_sets`).

### Check 7 — Finite-sample quantile and indexing ✓

`finite_sample_quantile` verified against manual computation, including edge
cases n = 1 and the α = 0.01 cap (k capped at n). k = ceil((n+1)(1−α))-th
smallest, as published. No indexing bug.

### Check 8 — Randomisation reproducibility ✓ (no bug; stream behaviour documented)

A single shared `default_rng(0)` stream is consumed in fixed order: calib
scores first, then each evaluation in a fixed order. Re-fitting reproduces
exactly. A *second* `predict_sets` call on the same predictor differs (the
stream has advanced) — expected stream consumption, not a bug, and now
documented. The audit's reference replicated the RNG stream order to compare
sets exactly.

### Check 9 — Synthetic exchangeable coverage ✓ (corrected method is valid)

Exchangeable calibration/test splits simulated from a known distribution
(Dirichlet and sharp generators, 2 seeds each): all methods hold empirical
coverage ≈ 1 − α. APS/RAPS are slightly conservative (the guard); split is at
target. The bug was method fidelity, not validity — the as-found prefix rule
also held coverage (it is a superset of the inversion). The corrected
implementation is a valid conformal procedure.

### Check 10 — Test-the-tests: the original 14 tests could NOT detect the bug ✗

Deliberately flipping the inclusion inequality (`>=` → `<=`) in a scratch copy
of the code leaves **all 14 original tests passing**. The suite's blind spot:
its toy data has top-1 accuracy ~95%, which already clears both coverage
targets, and **no test pinned set sizes** — so a construction that adds a whole
class to every set still passes every coverage assertion. This is how the bug
shipped. The 4 new regression tests close the gap (see §4): they fail on the
restored buggy code and pass on the fixed code.

## 3. Measured impact — before vs after (recomputed from stored logits)

| Method | Val coverage | Val mean size | CRC-VAL coverage | CRC-VAL mean size |
|---|---|---|---|---|
| APS α = 0.1 | 0.9998 → **0.9990** | 1.905 → **1.001** | 0.9837 → **0.9579** | 1.939 → **1.034** |
| APS α = 0.05 | 0.9998 → **0.9993** | 1.952 → **1.002** | 0.9868 → **0.9649** | 2.012 → **1.058** |
| RAPS α = 0.1 | 0.9998 → **0.9990** | 1.905 → **1.001** | 0.9836 → **0.9571** | 1.936 → **1.032** |
| RAPS α = 0.05 | 0.9998 → **0.9993** | 1.952 → **1.002** | 0.9862 → **0.9627** | 2.004 → **1.050** |

Split-conformal and top-1 numbers are **bit-identical** before and after (split
path and scores untouched): split val 0.8914/0.9455, CRC-VAL 0.6334/0.7435;
top-1 val 0.9989, CRC-VAL 0.9462.

Headline claims that changed:

- **"APS overcovers massively" (0.9998 at size 1.91) is gone.** Corrected APS is
  essentially top-1 sets: 0.9990 at size 1.001 on val (99.9% singletons). The
  pure inversion (no guard) covers 0.9036 / 0.9516 at mean size 0.906 / 0.955
  with 9.6% / 4.8% empty sets — exactly at target, as the published method is
  designed to do. The guard converts those empty inversions (confident, usually
  correct samples) into singletons, which is what lifts guarded coverage to
  0.9990 / 0.9993.
- **"APS holds targets under shift while top-1 fails the 95% target" still holds,
  but thin and guard-driven.** Corrected APS on CRC-VAL: 0.9579 / 0.9649 vs
  top-1 0.9462, at ~1.03–1.06 classes. The pure inversion covers only
  0.8708 / 0.9205 on CRC-VAL — below target — so the shift-regime buffer is
  the guard's doing, not the conformal guarantee's.
- **Per-class CRC-VAL (APS, α = 0.1) is worse than reported:** STR 0.7435 →
  **0.6295**, MUS 0.9966 → **0.8649**, ADI 0.9963 → **0.9634**; MUC 0.9990 →
  0.9932, TUM 1.0000 → 0.9935. At α = 0.05: STR 0.7862 → 0.6556, MUS 0.9983 →
  0.9122, ADI 0.9978 → 0.9686.
- **V3-conditional (val, APS α = 0.1):** Flagged 0.994 → **0.973**, Human Review
  Required 0.985 → **0.938** (122/130), at size ~1.03–1.08 instead of ~1.9–2.0.
- **Deterministic APS:** 5.49 / 7.35 → **4.59 / 6.36** (val / CRC-VAL, α = 0.1);
  q̂ = **0.99999998**, not exactly 1.0 as previously stated.
- **RAPS sensitivity:** calib coverage 1.0000 / size 1.905 / singleton 0.096 →
  **0.9997 / 1.001 / 0.999**. Conclusion unchanged (regulariser unidentifiable).
- **Recommendation survives:** "adopt randomised APS α = 0.05" still clears
  both targets in-distribution (0.9993) and under shift (0.9649) — now with
  the guard disclosed as the mechanism.

A secondary inaccuracy in the original report, unrelated to the set-construction
bug, was also corrected: the raw split q̂ is **3.8e-07**, not exactly 0.0 (0% of
raw calib split scores are exactly 0.0; 92.8% are < 1e-6, median 1.6e-09). The
diagnosis (split conformal is degenerate on this model) stands.

## 4. What was changed

- **`conformal.py` — `predict_sets` (minimal fix):** exact inversion
  (`score_cum <= qhat`) + standard argmax guard for empty inversions. Fit,
  scores, quantile, and RNG handling untouched.
- **`tests/test_conformal.py` — 4 new regression tests (18 total, all passing):**
  exact-inversion match against an independent reference with a replicated RNG
  stream; deterministic toy pinning the boundary class (calib all
  [0.99, 0.005, 0.005] → q̂ = 0.99; test [0.6, 0.3, 0.1] → {0,1}, buggy gave
  {0,1,2}); empty-inversion guard test; RAPS(λ = 0) sets ≡ APS sets. The two
  discriminating tests were verified to **FAIL on the restored buggy code**
  and PASS on the fixed code.
- **`results/conformal_results.json` — recomputed** by re-running
  `run_conformal.py` from the stored logits (no retraining, no new logits, no
  CRC-VAL tuning; calibration protocol frozen). The old (buggy) JSON is backed
  up at `/tmp/audit_conformal/conformal_results_BUGGY.json`; audit scratch work
  lives in `/tmp/audit_conformal/` (`ref_check.py`, `recompute.py`,
  `synth_cov.py`, `flipcopy/`, `buggy/`).
- **`workspace/your_files/medical-ai-trust-conformal-prediction-v3.md` — updated:**
  correction notice at the top; §0 headline verdict; §2.2 set-construction
  description; §2.3/§2.4/§2.5 numbers (incl. the raw-split-q̂ correction);
  §3.1 head-to-head table + reading; §3.2 per-class APS columns; §3.3 RAPS
  sensitivity; §3.4 V3-conditional table + findings; §4 CRC-VAL table +
  per-class reading; §5 point 4; §6 limitations (new #7: coverage is
  guard-driven); §7 compute (0.9 s); §8 files (18 tests); §9 recommendation.
  Exchangeability limitations are preserved; no guarantee under shift is
  claimed anywhere.

**Not changed / scope respected:** no v1/v2 artifacts, no improvement #1 or #2,
no logits or checkpoints, no retraining, no Drive writes. Improvement #4 was
unaffected — it reads #2's signals/logits, not conformal outputs — and the
results JSON was rewritten atomically (temp file + rename).

## 5. Literature

- Romano, Patterson, Candès (2020), "Classification with Valid and Adaptive
  Coverage", arXiv:2006.02544 — APS, Algorithm 1 / S-function eq. (5): the
  prediction set is the exact inversion of the score.
- Angelopoulos, Bates, Jordan, Malik (2021), "Uncertainty Sets for Image
  Classifiers using Conformal Prediction", arXiv:2009.14193 — RAPS, eq. (4),
  Algorithms 2–3.
- R `conformal_aps` package: "the prediction set is the exact inversion of
  that score".
- TorchUncertainty `ConformalClsAPS`: C(x) = {c : s(x,c) ≤ q̂}, plus an
  empty-set guard.
- TorchCP: empty inversion → singleton {argmax} guard (the guard used in the fix).

## 6. Final verdict

**FAIL** — for the as-found implementation. A method-fidelity bug in
`predict_sets` made the reported APS/RAPS sets one class larger than the
published methods on (nearly) every sample, materially changing all headline
APS/RAPS conclusions (val size 1.905 → 1.001; CRC-VAL coverage 0.9837 → 0.9579;
per-class STR 0.7435 → 0.6295). Scores, quantile, split conformal, and the
top-1 baseline were correct. The original 14-test suite could not detect the
bug (Check 10). The fix is applied and verified: exact inversion + argmax guard,
18/18 tests passing (including 4 regression tests that fail on the buggy code),
results recomputed from stored logits with no retraining and no CRC-VAL tuning.
The corrected implementation is a valid conformal procedure (Check 9) and the
#3 recommendation survives with the guard disclosed as the mechanism.
