# Medical AI Trust — Data Integrity & Leakage Prevention (v3, improvement #1)

**Date:** 2026-12-07 (analysis run 16:56 UTC, sensitivity run 17:14 UTC)
**Scope:** improvement #1 of the master prompt only. No model was retrained,
no v1/v2 artifact was modified. All work is read-only with respect to Drive
and to existing artifacts.
**Code:** `workspace/medtrust-v3/integrity/` (module + 17 passing pytest tests +
runner + `METHOD.md`). Reproduce with:
`cd workspace/medtrust-v3 && venv/bin/python -m integrity.run_integrity --manifest data/manifest.csv --embeddings data/embeddings/phikon2 --out results/integrity_report`
**Data:** `manifest.csv` (Drive `PathoTrust/manifests/manifest.csv`, file
`1KENr6hB_tefqfqXDMm8358NqotBVwjYS`, 13,633,023 bytes) and Phikon-v2
embeddings (`PathoTrust/embeddings_phikon2/`, 49 train + 4 crcval shards).
CRC-VAL was used ONLY for separation/leakage checks, never for tuning.

## Verdict

- **Leakage: none detected by any check the available data supports.**
  0 exact-duplicate files, 0 duplicated image_ids, 0 image_ids shared
  across splits, **0 near-duplicate pairs (cosine > 0.99) anywhere** —
  not within a split, not across splits, not between the 100K and CRC-VAL.
- **Slide-level disjointness: CANNOT be determined.** The identifiers carry
  no slide or patient key at all (proven below), so no key-based check is
  possible. This is the one gap this improvement could not close — it is a
  property of the public dataset release, not of our pipeline.
- **Residual risk is small and bounded.** The 100K tiles come from only
  86 slides (Kather et al. 2019), ~1,163 tiles per slide, so a random
  image-level split necessarily mixes tiles from the same slide across
  train/val/calib — val metrics stay optimistic for that reason. But the
  embedding search shows that no two tiles anywhere in the data are
  near-identical across splits, and even in the grey zone just below the
  threshold (cosine 0.98–0.99) only 20 cross-split pairs exist, involving
  37 of 100,000 images (0.037%). Even if every one of them were a true
  same-slide leak, it could affect at most 11 val images (0.11% of val).

## 1. Identifiers — is a slide/patient key recoverable?

Formats observed in all 107,180 manifest rows:

| dataset | format | n | suffix |
|---|---|---|---|
| NCT-CRC-HE-100K | `<CLASS>-<8 chars>`, e.g. `ADI-AAAMHQMK` | 100,000 | 8 chars, 20-letter alphabet `ACDEFGHIKLMNPQRSTVWY` |
| CRC-VAL-HE-7K | `<CLASS>-TCGA-<8 chars>`, e.g. `ADI-TCGA-AAICEQFN` | 7,180 | same 8-char alphabet after the tag |

- The `TCGA` token in CRC-VAL ids is a **source tag only, not a TCGA
  barcode** (real barcodes look like `TCGA-AA-XXXX-01A`). No patient code
  can be extracted from it.
- Suffixes are unique everywhere: 100,000 unique in the 100K, 7,180 unique
  in CRC-VAL, **0 suffixes shared between the datasets, 0 suffixes
  appearing in more than one tissue class**.
- `patient_id` in the manifest is `"unknown"` for all 107,180 rows.
- **Conclusion: no slide/patient key is recoverable from the identifiers.
  No key was invented.** A key-based slide-disjointness check is impossible
  with the data on hand.

Supporting context (Kather et al., PLoS Med 2019, PMID 30677016): the 100K
tiles were hand-delineated from **86 CRC slides** (NCT Heidelberg) and the
7,180 CRC-VAL tiles from **25 CRC patients** (TCGA cohort) — disjoint
patient cohorts by construction, which agrees with the zero identifier
overlap and zero embedding pairs found here.

## 2. Manifest — split independence

| check | result |
|---|---|
| rows | 107,180 |
| unique image_ids | 107,180 (0 duplicated) |
| md5 duplicates | **0** (M1 baseline: 0 — confirmed) |
| image_ids in >1 split | **0** |
| split counts | train 79,994 / val 10,002 / calib 10,004 / crcval 7,180 |
| patient_id | `"unknown"` × 107,180 |

Class proportions per split (stratified split preserved the 100K mix;
CRC-VAL differs by design):

| class | train | val | calib | crcval |
|---|---|---|---|---|
| ADI | 0.104 | 0.104 | 0.104 | 0.186 |
| BACK | 0.106 | 0.106 | 0.106 | 0.118 |
| DEB | 0.115 | 0.115 | 0.115 | 0.047 |
| LYM | 0.116 | 0.116 | 0.116 | 0.088 |
| MUC | 0.089 | 0.089 | 0.089 | 0.144 |
| MUS | 0.135 | 0.135 | 0.135 | 0.083 |
| NORM | 0.088 | 0.088 | 0.088 | 0.103 |
| STR | 0.104 | 0.104 | 0.104 | 0.059 |
| TUM | 0.143 | 0.143 | 0.143 | 0.172 |

## 3. Near-duplicates on Phikon-v2 embeddings

Method: all 107,180 embeddings (1024-d, loaded from the 53 shards with
`torch.load(weights_only=True)`, model `phikon2`, prep `v1`), L2-normalised,
**exact** block-wise dense cosine search (block 2,048 rows — no approximate
index, no sampling, so no pair above threshold can be missed). Coverage vs
manifest: 0 missing, 0 extra ids; all embeddings finite.

Distribution of each image's nearest-neighbour cosine (nearest *other* image):

| percentile | p50 | p90 | p95 | p99 | p99.9 | max |
|---|---|---|---|---|---|---|
| cosine | 0.9219 | 0.9561 | 0.9623 | 0.9717 | 0.9806 | **0.9867** |

Note the embedding space is concentrated: even the median image's nearest
neighbour sits at 0.92 (same-class histology tiles look alike to Phikon-v2).
That is why the near-duplicate threshold is set at **0.99**, well above the
bulk of the distribution — identical content gives 1.0, and the observed
maximum over all ~5.7 billion pairs is 0.9867.

Pairs above the threshold ladder:

| cosine | pairs |
|---|---|
| > 0.99 | **0** |
| > 0.995 | **0** |
| > 0.999 | **0** |
| > 0.9999 (exact duplicate in embedding space) | **0** |

Cross-check vs M1: 0 exact-duplicate embeddings agrees with 0 md5
exact-duplicate files.

### Grey-zone sensitivity run (threshold 0.98)

Because the observed maximum (0.9867) sits close to 0.99, the search was
repeated at 0.98 to expose what lives just below the threshold:

- **77 pairs** in [0.98, 0.99). All are same-class pairs (top: `DEB-MFACKAFR
  × DEB-PNKWWETR`, 0.9867; then several `MUC × MUC` pairs) — homogeneous
  tissue (mucus, debris) that looks alike, not confirmed same-slide tiles.
- By split: train×train 54, train×val 11, calib×train 9, val×val 2,
  crcval×crcval 1. **Cross-split: 20 pairs, 37 images.**
- **Zero pairs between CRC-VAL and the 100K at any threshold ≥ 0.98** —
  the external test set is separated from the training data with margin.
- The 20 cross-split grey-zone pairs cannot be confirmed as same-slide
  leakage without a slide mapping; they are reported, not hidden. Their
  scale (0.037% of the 100K) bounds the worst-case impact.

## 4. Comparison vs M1 baseline (2026-12-07)

| check | M1 | v3 (this report) |
|---|---|---|
| exact-duplicate files (md5) | 0 | 0 |
| cross-split exact duplicates (100K vs CRC-VAL) | 0 | 0 |
| image_ids shared across splits | not checked | 0 |
| slide/patient-level leakage | not checked | cannot be determined from identifiers (no key exists) |
| near-duplicate pairs (cosine > 0.99) | not checked | 0 total, 0 cross-split |
| grey-zone pairs (cosine 0.98–0.99) | not checked | 77 total, 20 cross-split, 0 involving CRC-VAL × 100K |

## 5. Limitations & residual risk

1. **Slide-level disjointness cannot be proven.** The public 100K release
   ships no tile→slide mapping, and the split was random at image level.
   With ~1,163 tiles per slide over 86 slides, tiles from the same slide
   almost certainly sit in different splits. Val accuracy (0.9988) and the
   v2 review rate therefore remain optimistic; only CRC-VAL (disjoint
   cohort, 25 patients) is a clean generalisation estimate.
2. **The embedding search detects near-identical content only.** Tiles from
   the same slide showing different tissue regions are not detected and
   would still leak. The grey-zone count (20 cross-split pairs at
   0.98–0.99) is the visible tip of that unmeasurable risk.
3. **Threshold sensitivity.** The 0.99 verdict is one threshold away from
   the observed maximum (0.9867). The 0.98 sensitivity run is included
   precisely so the verdict does not depend on hiding that fact.
4. **What would close the gap:** a tile→slide mapping from the dataset
   source (Zenodo record / Kather lab) would allow a true patient-level
   re-split and a re-fit of the head on the same embeddings — no
   re-extraction needed. Without it, no further check can prove
   slide disjointness.

## 6. Reproducibility

- Code + tests: `workspace/medtrust-v3/integrity/` (17 pytest tests, all passing).
- Runner: `venv/bin/python -m integrity.run_integrity --manifest data/manifest.csv --embeddings data/embeddings/phikon2 --out results/integrity_report`
  (add `--threshold 0.98 --out results/integrity_report_t098` for the
  sensitivity run). Deterministic exact search; seed 0 recorded (the seed
  of the original split in `audit.py`).
- Environment: Python 3.12.3, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1,
  scipy 1.18.1, torch 2.15.0+cpu, pytest 9.2.0 (venv at
  `workspace/medtrust-v3/venv`).
- Outputs: `workspace/medtrust-v3/results/integrity_report.{json,md}`,
  `integrity_report_t098.{json,md}`,
  `integrity_report_t098_max_sim.npy` (per-image nearest-neighbour cosine).
- Data provenance: manifest Drive file `1KENr6hB_tefqfqXDMm8358NqotBVwjYS`;
  shards from Drive `PathoTrust/embeddings_phikon2/` (train 49, crcval 4;
  file IDs in `workspace/medtrust-v3/data/shard_ids.json`).
