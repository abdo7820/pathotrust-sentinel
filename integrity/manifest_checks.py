"""Split-independence checks on the manifest (M1 baseline comparison).

M1 baseline (audit_report.json, 2026-12-07):
  n_total 107,180, n_invalid 0, n_duplicate_files (md5) 0,
  cross_split_duplicates (md5, 100K vs CRC-VAL) 0.
These checks re-derive the same quantities from the downloaded manifest
and add the checks M1 did not do: image_id shared across splits and
class balance per split.
"""

import pandas as pd


def check_image_id_unique(df):
    """Every image_id must occur exactly once in the whole manifest."""
    n = len(df)
    n_unique = int(df["image_id"].nunique())
    return {
        "n_rows": n,
        "n_unique_image_ids": n_unique,
        "n_duplicated_image_ids": n - n_unique,
        "pass": n_unique == n,
    }


def check_md5_duplicates(df):
    """Exact-duplicate files by md5 (M1 baseline: 0)."""
    valid = df[df["md5"].notna()]
    dup = valid[valid.duplicated("md5", keep=False)]
    return {
        "n_with_md5": len(valid),
        "n_unique_md5": int(valid["md5"].nunique()),
        "n_duplicate_files": len(dup),
        "pass": len(dup) == 0,
    }


def check_split_disjoint(df):
    """No image_id may appear in more than one split.

    Returns per-split sizes plus the number of image_ids seen in >1 split
    (must be 0 for the splits to be independent at the image level).
    """
    split_of = {}
    shared = 0
    for image_id, split in zip(df["image_id"], df["split"]):
        if image_id in split_of and split_of[image_id] != split:
            shared += 1
        split_of[image_id] = split
    return {
        "split_counts": {k: int(v) for k, v in df["split"].value_counts().items()},
        "n_image_ids_in_multiple_splits": shared,
        "pass": shared == 0,
    }


def class_balance(df):
    """Per-split class counts and proportions (independence sanity check:
    the random image-level split should preserve the 100K class mix in
    train/val/calib, while CRC-VAL is a different distribution by design).
    """
    out = {}
    for split, sub in df.groupby("split"):
        counts = sub["class"].value_counts().sort_index()
        total = len(sub)
        out[split] = {
            "n": total,
            "counts": {k: int(v) for k, v in counts.items()},
            "proportions": {k: round(float(v) / total, 4) for k, v in counts.items()},
        }
    return out


def patient_id_coverage(df):
    """patient_id column coverage. M1 wrote 'unknown' for every row."""
    vals = df["patient_id"].value_counts()
    return {
        "distinct_values": {str(k): int(v) for k, v in vals.items()},
        "n_unknown": int((df["patient_id"] == "unknown").sum()),
        "any_real_patient_id": bool((df["patient_id"] != "unknown").any()),
    }
