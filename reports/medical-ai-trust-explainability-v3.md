# Explainability Improvements — PathoTrust v3, Improvement #6

**Date:** 2026-12-07 · **Status: BLOCKED for histology — mock validation DONE**
**Code:** `workspace/medtrust-v3/explainability/` (19 pytest tests passing)
**Results:** `workspace/medtrust-v3/explainability/results/mock_validation.json`,
`results/histology_sample_selection.json`
**Protocol:** `workspace/medtrust-v3/explainability/PROTOCOL.md`
(runner: `run_histology_protocol.py` — exits BLOCKED today)

## Headline verdict

**The histology explainability comparison is BLOCKED: no raw histology
image is reachable, so no histology explanation number exists in this
step and none is presented.** What was delivered instead is everything
needed to run the comparison the moment images exist: Integrated
Gradients, Grad-CAM, patch-level occlusion, and ViT attention
attribution implemented against the same interfaces as v2
`explain.py`; a faithfulness + stability + sensitivity evaluation suite
(including a detector for the v2 M8 saturation failure mode); validation
of every method on mock models with known ground-truth attribution
(all numbers below labelled SYNTHETIC/MOCK); and a full, runnable
protocol with sample selection already fixed from the stored logits.

**No visually attractive heatmap is presented as proof of explanation
quality anywhere in this step.** The only quantitative histology evidence
remains the v2 M8 numbers: occlusion faithfulness **0.867** on a
moderate-confidence correct MUC sample (prob 0.8395), and **0.0015** on a
saturated TUM sample (prob 1.0) — saturation breaks occlusion.

## Caveats (read first)

- **Val-optimism (#1):** val metrics are optimistic — same-slide tiles
  almost certainly mix across train/val/calib (100K tiles from 86
  slides, image-level split, no slide key). Only CRC-VAL is a clean
  generalisation estimate. Every val-based number below carries this
  caveat.
- **All mock numbers are SYNTHETIC.** They validate that the code
  measures what it claims to measure on models whose ground truth is
  known by construction. They say nothing about what Phikon-v2 looks at
  in real histology, and must never be quoted as histology results.
- **CRC-VAL role:** sample selection uses stored reproduction logits
  only (no fitting, no threshold tuning). CRC-VAL stays locked.

## 1. Why this step exists

v2 M8 measured occlusion faithfulness on exactly two hand-picked samples
and found the method breaks when the softmax saturates. That leaves
three open questions: (a) do gradient-based methods (IG) survive
saturation where occlusion cannot? (b) does any method localise the
decision on *incorrect* predictions, not just correct ones? (c) are the
maps stable — or do they change completely under tiny input noise or a
different baseline? This step builds the machinery to answer all three
on real tiles, validates it on mocks, and writes the protocol. The
histology answers themselves are blocked on images.

## 2. Methods and where each applies

| Method | Interface | Applies to Phikon-v2 (ViT)? |
|--------|-----------|------------------------------|
| Integrated Gradients (50 steps) | torch model, float (N,3,H,W) | YES — gradient-based, architecture-agnostic |
| Patch occlusion (patch 32/16, stride 16, mean/zero fill) | `predict_fn` uint8 batches (v2 interface) | YES — model-agnostic; extends v2 `explain.occlusion_map` (verified numerically identical to v2 on the same mock) |
| Grad-CAM | torch model + Conv2d layer | **NO** — Phikon-v2 is a ViT with no Conv2d layer. `gradcam()` refuses ViT models with a `ValueError` by design |
| Last-layer CLS attention | ViT model storing attention weights | YES, as a ViT-native *attention* map — "where the CLS token looked", not gradient attribution; validated with the same faithfulness tests |

**Grad-CAM and ViT, stated plainly.** Grad-CAM weights a
*convolutional* feature map by the gradient flowing into it. A pure ViT
has no convolutional feature map: its representation is a sequence of
patch tokens. Reshaping those tokens into a grid and treating them as a
conv map produces a picture, but it is not Grad-CAM — the weights are
not gradients of a convolutional activation and the spatial structure is
imposed, not learned. So this step does not force Grad-CAM onto ViT
internals. Grad-CAM is implemented and validated on CNNs (where it
belongs), `gradcam_applicability()` encodes the check (Conv2d present
and no ViT markers ⇒ applicable; no Conv2d ⇒ refused; hybrid ⇒ manual
review), and the ViT leg of the histology comparison uses IG +
attention attribution instead. If a Grad-CAM-style ViT map is ever
wanted, it must be a *named different* method (e.g. attention-rollout
or a published Grad-CAM-for-ViT variant) with its own validation.

**Evaluation per sample** (`evaluation.py`, deletion/insertion algorithm
identical to v2 `explain.py`): deletion AUC, insertion AUC,
random-baseline AUC (n=5), faithfulness = (rand_del − del) +
(ins − rand_ins); stability under Gaussian noise (σ=0.02, 3 seeds:
Pearson + top-10% overlap); IG baseline stability (zero vs grey vs
channel-mean); sensitivity check (occluding least- vs most-important
pixels); saturation diagnosis (prob ≥ 0.99 + faithfulness < 0.10 ⇒
SATURATED — occlusion unmeasurable, use IG).

## 3. Mock validation — SYNTHETIC results

Mocks (hand-built, fixed weights, nothing trained, so ground truth is
exact): a 64×64 image with a bright square in channel 0 (the signal)
and an equally bright distractor square in channel 1 (model-blind by
construction — all channel-1/2 conv weights are exactly 0). Metric:
fraction of positive attribution mass inside the signal square
("loc GT") vs inside the distractor ("loc distr"). Full numbers in
`results/mock_validation.json`.

### 3.1 Localisation + faithfulness (moderate-confidence MockCNN, prob 0.741)

| Method (SYNTHETIC) | loc GT | loc distr | Deletion AUC | Insertion AUC | Random del / ins | Faithfulness |
|---|---:|---:|---:|---:|---:|---:|
| Integrated Gradients | 0.971 | 0.002 | 0.631 | 0.816 | 0.707 / 0.749 | 0.142 |
| Grad-CAM | 0.892 | 0.002 | 0.631 | 0.815 | 0.707 / 0.749 | 0.142 |
| Patch occlusion | 1.000 | 0.000 | 0.630 | 0.816 | 0.707 / 0.749 | 0.144 |

All three methods localise the signal and ignore the distractor
(GT mass 0.89–1.00 vs distractor ≤ 0.002), and all three beat the
random baseline on both curves. The absolute faithfulness (~0.14) is
modest, and the reason is instructive rather than alarming: the v2
deletion protocol fills occluded blocks with the *image mean*, and for
this spatial-sum mock a uniform mean fill still drives the model — the
fill is not neutral, so deletion AUC cannot fall far even for a perfect
map. Lesson carried into the protocol (PROTOCOL.md §4): run deletion /
insertion with BOTH mean-fill (v2 protocol) and zero-fill on histology
and report both; if they disagree, the explanation is fill-dependent.

### 3.2 Exactness, stability, sensitivity (SYNTHETIC)

| Check | Result |
|---|---|
| IG vs closed form on linear model | max abs error **1.6e-09** — IG is exact for linear models, as theory requires; loc GT 1.000, loc distr 0.000 |
| IG stability under noise (σ=0.02) | Pearson **0.999** (min 0.999), top-10% overlap 0.775 (min 0.660) — the map is stable, though the top-k set jitters |
| IG baseline stability (zero/grey/channel-mean) | pairwise Pearson mean **0.992**, min 0.986 — baseline choice barely matters for this mock; report the spread on histology, do not assume it |
| Sensitivity (occlude least vs most important 50%) | Δprob least **0.003** vs most **0.238**, ratio **78.8×** — the map localises the decision |

### 3.3 Saturation failure mode — reproduced and detected (SYNTHETIC)

| Mock | prob | Deletion AUC | Random deletion AUC | Faithfulness | Diagnosis |
|---|---|---:|---:|---:|---:|---|
| Moderate CNN | 0.741 | 0.630 | 0.707 | 0.144 | OK |
| Saturated CNN (same image, larger logit scale) | 1.000 | 0.991 | 1.000 | **0.009** | **SATURATED** |

This is the v2 M8 failure reproduced on demand: at prob 1.0 occlusion
drops are ~0, faithfulness collapses to 0.009 (vs 0.144 moderate), and
`diagnose_saturation` flags it explicitly instead of letting the number
pass uncommented. Note the saturated map still has loc GT 1.000 — the
*map* is right, the *measurement* is broken. That distinction is why the
protocol excludes saturated samples from the occlusion-faithfulness
aggregate and reports them as their own row.

### 3.4 ViT mock (untrained — code-path check only, SYNTHETIC)

Grad-CAM applicability: **not applicable** (no Conv2d layer) and
`gradcam()` **refuses** with `ValueError`. IG runs (loc GT 0.452) and
attention attribution runs (patch weights sum to 1.0; loc GT 0.063 ≈
the 0.0625 chance level for a 16-patch grid). The mock ViT is
untrained, so its IG/attention numbers are NOT a localisation
validation — they only prove the code paths run and Grad-CAM refuses.
Do not quote 0.452 or 0.063 as method quality.

## 4. Histology comparison — BLOCKED, protocol ready

**Blocker (verified again by running the skeleton):** `run_histology_protocol.py`
exits BLOCKED — 0 tiles found under `medtrust-v3/data/raw` (manifest
paths `data/raw/NCT_CRC_HE_100K/...` do not exist locally) and no
Phikon-v2 backbone supplied. Drive holds the raw dataset only as split
archive parts (~15 GB total); extracting them was explicitly forbidden
for this step, and the backbone was deliberately not downloaded (there
are no images to run it on).

**Unblocking requirements** (full detail in PROTOCOL.md §1): extracted
raw tiles (or at minimum the ~120 selected tiles below) + Phikon-v2
weights/extractor + the frozen head behind `predict_fn`. The minimal
unblock is a *sample* — a few hundred MB, not 15 GB.

**Sample selection is DONE and frozen** (`protocol.select_samples`,
seed 0; written to `results/histology_sample_selection.json`):
per split × stratum, from stored reproduction logits only.

| Stratum | Val available | CRC-VAL available |
|---|---:|---:|
| correct, prob ≥ 0.99 | 9,957 | 6,511 |
| correct, 0.70–0.95 (moderate) | **12** | 101 |
| correct, prob < 0.70 | 6 | 49 |
| incorrect | **11** | **386** |
| incorrect, true STR | 2 | 180 |
| incorrect, true MUS | 0 | 121 |

Two confirmations fall out of this selection: the val moderate band has
exactly the 12 samples v2 M8 reported (independent reproduction), and
the ensemble-mean reproduction makes 11 val / 386 CRC-VAL errors vs
v2's single-head 12 / 397 and the V3-rule caught count 10 / 380 — three
different counts of three different things; none is "the" error count.
Note: the 0.95–0.99 band (16 val samples) falls between strata and is
unselected — negligible, recorded here so it is not mistaken for an
oversight. Total protocol target: ~120 tiles.

**Protocol summary** (full version in PROTOCOL.md): per tile, IG
(50 steps) + patch occlusion + attention attribution; deletion /
insertion vs random AND uniform baselines, mean-fill AND zero-fill;
stability + sensitivity + saturation diagnosis on every sample;
aggregate per stratum (correct/incorrect × confidence band × split)
with bootstrap 95% CIs; saturated samples reported separately, never
averaged into the occlusion aggregate; headline question is whether
faithfulness differs between correct and incorrect predictions.
Compute estimate once unblocked: ~2–4 h wall on this VM for ~120
tiles (re-estimate after timing 5 tiles; GPU/Colab preferred for IG).

## 5. Limitations

- **No histology evidence was produced.** Everything quantitative here
  is synthetic; the v2 M8 numbers (§0) remain the only histology
  explainability evidence.
- **Mock simplicity:** one signal square, black background, no texture,
  no stain variation, no class confusion. A method that passes here can
  still fail on histology (e.g. if the model uses diffuse texture
  rather than a localised region, patch occlusion will look weak for a
  correct reason). The mocks validate the *measurement*, not the model.
- **Faithfulness is fill-dependent** (§3.1) — the protocol mitigates
  with two fills, but deletion/insertion can never be read as a
  fill-free truth.
- **Attention ≠ attribution:** CLS attention shows where the model
  looked, not what drove the logit. It is reported as its own quantity
  and held to the same faithfulness tests; attention alone is never
  presented as proof.
- **IG baseline dependence** was negligible on the mock (Pearson 0.99
  across baselines) but is a property of the mock's linearity, not a
  guarantee — the protocol reports the spread on histology.
- **Val optimism (#1)** applies to every val-based selection count.

## 6. Compute used

- VM: ~1.5 shared CPUs, ~6 GB RAM, no GPU. Mock runner: **1.7 s**
  wall. Full test suite (19 tests): **~3.5 s**. No downloads, no
  backbone, no dataset extraction.

## Files

- `workspace/medtrust-v3/explainability/methods.py` — IG, Grad-CAM +
  applicability check, ViT attention attribution, patch attribution.
- `workspace/medtrust-v3/explainability/evaluation.py` — deletion /
  insertion + random baseline + faithfulness (v2 algorithm, verified
  numerically identical to v2), localisation, stability, sensitivity,
  saturation diagnosis.
- `workspace/medtrust-v3/explainability/mocks.py` — MockLinear /
  MockCNN / MockViT with exact ground truth.
- `workspace/medtrust-v3/explainability/protocol.py` — blocked-gate
  check + sample selection from stored logits.
- `workspace/medtrust-v3/explainability/run_mock_validation.py` —
  runner; `run_histology_protocol.py` — histology skeleton (BLOCKED).
- `workspace/medtrust-v3/explainability/PROTOCOL.md` — full protocol.
- `workspace/medtrust-v3/explainability/tests/test_explainability.py` —
  19 tests, all passing.
- `workspace/medtrust-v3/explainability/results/mock_validation.json`,
  `results/histology_sample_selection.json`.
