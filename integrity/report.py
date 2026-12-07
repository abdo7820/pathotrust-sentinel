"""Assemble the integrity report (JSON + Markdown) and derive the verdict.

Verdict rules (fixed, computed from the checks -- not hand-written):
- exact duplicates (md5) == 0 and image_ids unique and no image_id in
  >1 split and cross-split near-duplicate pairs == 0
    -> "no_leakage_detected"
  plus, independently:
- slide_key_recoverable == False
    -> slide-level disjointness is "cannot_be_determined" (residual risk),
       because the identifiers carry no slide/patient key at all.
- any exact-duplicate or cross-split near-duplicate pair
    -> "leakage_detected" (with counts).
"""

import json


def derive_verdict(results, threshold=0.99):
    exact_dupes = results["manifest"]["md5"]["n_duplicate_files"]
    id_unique = results["manifest"]["image_id"]["pass"]
    split_disjoint = results["manifest"]["split_disjoint"]["pass"]
    cross_pairs = results["near_duplicates"]["by_split"]["n_cross_split_pairs"]
    slide_key = results["identifiers"]["slide_key_recoverable"]

    if exact_dupes > 0 or not id_unique or not split_disjoint or cross_pairs > 0:
        leakage = "leakage_detected"
    else:
        leakage = "no_leakage_detected"
    if threshold >= 0.99:
        note = (
            "No leakage was found by any check the available data supports. "
            "Slide/patient-level disjointness CANNOT be determined from the "
            "identifiers: they carry no slide or patient key (see identifiers "
            "section). Residual risk: tiles from the same slide may sit in "
            "different splits; the near-duplicate search bounds that risk "
            f"to pairs with cosine > {threshold}, of which none cross splits."
        )
    else:
        note = (
            f"Sensitivity run at threshold {threshold} (below the 0.99 "
            "near-duplicate criterion). Pairs in this grey zone are highly "
            "similar same-class tiles; without slide mapping they cannot be "
            "confirmed as same-slide tiles."
        )
    return {
        "leakage": leakage,
        "slide_level_disjointness": (
            "cannot_be_determined" if not slide_key else "verified_by_key"
        ),
        "exact_duplicate_files_md5": int(exact_dupes),
        "threshold": float(threshold),
        "cross_split_pairs": int(cross_pairs),
        "note": note if leakage == "no_leakage_detected" or threshold < 0.99 else "See the detailed sections.",
    }


def write_json(results, path):
    with open(path, "w") as f:
        json.dump(results, f, indent=2, sort_keys=True)
    return path


def render_markdown(results):
    r = results
    m = r["manifest"]
    ident = r["identifiers"]
    nd = r["near_duplicates"]
    v = r["verdict"]
    lines = []
    lines.append("# Medical AI Trust — Data Integrity & Leakage Prevention (v3, improvement #1)")
    lines.append("")
    lines.append(f"Date: {r['config']['date']} | manifest: {r['config']['manifest_path']} "
                 f"(Drive file {r['config']['manifest_drive_id']}) | "
                 f"embeddings: Phikon-v2, {r['config']['embedding_source']} | "
                 f"seed: {r['config']['seed']} (split generation used seed 0 in audit.py; "
                 "all checks here are deterministic)")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append(f"- **Leakage: {v['leakage']}**")
    lines.append(f"- **Slide-level disjointness: {v['slide_level_disjointness']}**")
    lines.append(f"- Exact-duplicate files (md5): {v['exact_duplicate_files_md5']}")
    lines.append(f"- Cross-split pairs (cosine > {v['threshold']}): {v['cross_split_pairs']}")
    lines.append(f"- {v['note']}")
    lines.append("")
    lines.append("## 1. Identifiers — is a slide/patient key recoverable?")
    lines.append("")
    lines.append(f"- 100K ids: `<CLASS>-<8 chars>`, {ident['nct100k']['n_unique']} unique suffixes, "
                 f"alphabet 20 letters: {''.join(ident['nct100k']['alphabet'])}")
    lines.append(f"- CRC-VAL ids: `<CLASS>-TCGA-<8 chars>` ({ident['n_crcval']} images, "
                 f"all carry the TCGA tag: {ident['all_crcval_have_tcga_tag']}). "
                 "The TCGA token is a source tag only, not a TCGA barcode "
                 "(real barcodes look like TCGA-AA-XXXX-01A).")
    lines.append(f"- Suffixes shared across datasets: {ident['cross_dataset_suffix_overlap']}")
    lines.append(f"- Suffixes appearing in >1 tissue class: {ident['suffixes_in_multiple_classes']}")
    lines.append(f"- **Slide key recoverable: {ident['slide_key_recoverable']}**")
    lines.append("")
    lines.append("## 2. Manifest — split independence")
    lines.append("")
    lines.append(f"- Rows: {m['image_id']['n_rows']}, unique image_ids: {m['image_id']['n_unique_image_ids']}, "
                 f"duplicated: {m['image_id']['n_duplicated_image_ids']}")
    lines.append(f"- md5 duplicates: {m['md5']['n_duplicate_files']} (M1 baseline: 0)")
    lines.append(f"- Image_ids in >1 split: {m['split_disjoint']['n_image_ids_in_multiple_splits']}")
    lines.append(f"- patient_id: {m['patient_id']['distinct_values']}")
    lines.append(f"- Split counts: {m['split_disjoint']['split_counts']}")
    lines.append("")
    lines.append("### Class balance per split (proportions)")
    for split, b in m["class_balance"].items():
        lines.append(f"- {split} (n={b['n']}): " + ", ".join(f"{k} {p:.3f}" for k, p in b["proportions"].items()))
    lines.append("")
    lines.append("## 3. Near-duplicates on Phikon-v2 embeddings")
    lines.append("")
    lines.append(f"- Embeddings loaded: {nd['n_embeddings']} x 1024, finite: {nd['all_finite']}, "
                 f"coverage vs manifest: {nd['coverage']['n_missing']} missing, {nd['coverage']['n_extra']} extra")
    lines.append(f"- Max-similarity distribution (nearest other image): {nd['max_sim']['percentiles']}")
    lines.append(f"- Pairs above ladder: {nd['threshold_counts']}")
    lines.append(f"- Pairs by split: {nd['by_split']['pair_counts']}")
    lines.append(f"- Images involved: {nd['by_split']['images_involved']}")
    lines.append(f"- Cross-split pairs: {nd['by_split']['n_cross_split_pairs']}, "
                 f"within-split pairs: {nd['by_split']['n_within_split_pairs']}")
    if nd["top_pairs"]:
        lines.append("")
        lines.append("### Highest-similarity pairs")
        for p in nd["top_pairs"]:
            lines.append(f"- {p['image_id_a']} ({p['split_a']}) x {p['image_id_b']} ({p['split_b']}): cosine {p['cosine']:.6f}")
    lines.append("")
    lines.append("## 4. Comparison vs M1 baseline")
    lines.append("")
    lines.append("| check | M1 (2026-12-07) | v3 (this report) |")
    lines.append("|---|---|---|")
    lines.append(f"| exact-duplicate files (md5) | 0 | {m['md5']['n_duplicate_files']} |")
    lines.append(f"| cross-split exact duplicates (100K vs CRC-VAL) | 0 | {m['md5']['n_duplicate_files']} (same manifest) |")
    lines.append("| slide/patient-level leakage | not checked | "
                 f"{'cannot be determined from identifiers; bounded by embedding search' if not ident['slide_key_recoverable'] else 'checked via key'} |")
    lines.append(f"| near-duplicate pairs (cosine > 0.99) | not checked | {nd['threshold_counts']['> 0.99']} total, {nd['by_split']['n_cross_split_pairs']} cross-split |")
    lines.append("")
    lines.append("## 5. Limitations & residual risk")
    lines.append("")
    lines.append("- The public NCT-CRC-HE-100K release ships no slide/patient mapping; "
                 "the 8-char suffixes are random per-image codes. Slide-level "
                 "disjointness therefore cannot be proven from the data on hand. "
                 "The 100K tiles come from 86 H&E slides (dataset paper); with a "
                 "random image-level split, tiles from the same slide almost "
                 "certainly sit in different splits -- val results stay optimistic "
                 "for that reason.")
    lines.append("- The embedding near-duplicate search bounds the risk only for "
                 "near-identical content (cosine > 0.99). Tiles from the same slide "
                 "that look different (different tissue region) are NOT detected by "
                 "this check and would still leak.")
    lines.append("- CRC-VAL was used only for separation checks, never for tuning.")
    lines.append("")
    return "\n".join(lines) + "\n"
