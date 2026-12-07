"""Unit tests for the v3 integrity module (improvement #1).

Synthetic data only -- no real embeddings or manifest rows are needed.
Run:  venv/bin/python -m pytest integrity/tests/ -q
"""

import numpy as np
import pandas as pd
import pytest

from integrity.identifiers import parse_image_id, identifier_summary
from integrity.manifest_checks import (
    check_image_id_unique,
    check_md5_duplicates,
    check_split_disjoint,
    class_balance,
    patient_id_coverage,
)
from integrity.near_duplicates import (
    classify_pairs_by_split,
    find_near_duplicate_pairs,
    l2_normalize,
    summarize_max_sim,
    threshold_counts,
)
from integrity.report import derive_verdict


# ---------------------------------------------------------------- identifiers
def test_parse_100k_id():
    p = parse_image_id("ADI-AAAMHQMK")
    assert p == {"class": "ADI", "suffix": "AAAMHQMK", "dataset": "nct100k", "has_tcga_tag": False}


def test_parse_crcval_id():
    p = parse_image_id("ADI-TCGA-AAICEQFN")
    assert p == {"class": "ADI", "suffix": "AAICEQFN", "dataset": "crcval", "has_tcga_tag": True}


def test_parse_rejects_garbage():
    with pytest.raises(ValueError):
        parse_image_id("not-an-id")
    with pytest.raises(ValueError):
        parse_image_id("ADI-TCGA-AA-XXXX")  # real TCGA barcode shape: not our format


def test_identifier_summary_no_slide_key():
    df = pd.DataFrame(
        {
            "image_id": ["ADI-AAAMHQMK", "ADI-AACCGLYD", "TUM-TCGA-AAICEQFN", "TUM-TCGA-AAKTCYHC"],
            "class": ["ADI", "ADI", "TUM", "TUM"],
            "split": ["train", "val", "crcval", "crcval"],
            "path": ["a", "b", "c", "d"],
        }
    )
    s = identifier_summary(df)
    assert s["n_total"] == 4
    assert s["slide_key_recoverable"] is False
    assert s["cross_dataset_suffix_overlap"] == 0
    assert s["all_crcval_have_tcga_tag"] is True


def test_identifier_summary_detects_shared_suffix():
    # Same suffix in two classes WOULD be a slide-key candidate.
    df = pd.DataFrame(
        {
            "image_id": ["ADI-AAAMHQMK", "TUM-AAAMHQMK"],
            "class": ["ADI", "TUM"],
            "split": ["train", "train"],
            "path": ["a", "b"],
        }
    )
    s = identifier_summary(df)
    assert s["suffixes_in_multiple_classes"] == 1
    assert s["slide_key_recoverable"] is True


# ------------------------------------------------------------ manifest checks
def _manifest_df():
    return pd.DataFrame(
        {
            "image_id": ["A-1", "A-2", "B-1", "B-2"],
            "class": ["ADI", "ADI", "TUM", "TUM"],
            "split": ["train", "val", "train", "crcval"],
            "patient_id": ["unknown"] * 4,
            "md5": ["m1", "m2", "m3", "m4"],
        }
    )


def test_image_id_unique_pass_and_fail():
    assert check_image_id_unique(_manifest_df())["pass"] is True
    df = _manifest_df()
    df.loc[3, "image_id"] = "A-1"
    assert check_image_id_unique(df)["pass"] is False


def test_md5_duplicates_detected():
    df = _manifest_df()
    df.loc[3, "md5"] = "m1"
    r = check_md5_duplicates(df)
    assert r["n_duplicate_files"] == 2
    assert r["pass"] is False


def test_split_disjoint_detected():
    df = _manifest_df()
    df.loc[3, "image_id"] = "A-1"  # same id, different split (crcval vs train)
    assert check_split_disjoint(df)["n_image_ids_in_multiple_splits"] == 1


def test_class_balance_proportions_sum_to_one():
    b = class_balance(_manifest_df())
    for split in b.values():
        assert abs(sum(split["proportions"].values()) - 1.0) < 1e-9


def test_patient_id_coverage_all_unknown():
    r = patient_id_coverage(_manifest_df())
    assert r["n_unknown"] == 4 and r["any_real_patient_id"] is False


# ------------------------------------------------------------- near duplicates
def _embeddings_with_planted_dupes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 16)).astype(np.float32)
    X[10] = X[0]  # exact duplicate of row 0
    X[20] = X[1] * 0.999 + rng.normal(scale=1e-4, size=16)  # near-duplicate of row 1
    return l2_normalize(X)


def test_l2_normalize_unit_norm_and_zero_rejected():
    X = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
    Xn = l2_normalize(X)
    assert np.allclose(np.linalg.norm(Xn, axis=1), 1.0)
    with pytest.raises(ValueError):
        l2_normalize(np.zeros((2, 4), dtype=np.float32))


def test_find_pairs_detects_planted_dupes():
    Xn = _embeddings_with_planted_dupes()
    pairs, max_sim = find_near_duplicate_pairs(Xn, threshold=0.99, block=8)
    found = {(i, j) for i, j, _ in pairs}
    assert (0, 10) in found  # exact duplicate
    assert (1, 20) in found  # near-duplicate
    assert all(i < j for i, j, _ in pairs)  # each unordered pair once
    assert max_sim[0] > 0.9999  # row 0's nearest other image is its copy
    assert summarize_max_sim(max_sim)["n_gt_0.99"] >= 4  # rows 0,1,10,20


def test_threshold_counts_nested():
    pairs = [(0, 1, 0.9995), (2, 3, 0.992), (4, 5, 0.99995)]
    c = threshold_counts(pairs)
    assert c["> 0.99"] == 3 and c["> 0.995"] == 2 and c["> 0.999"] == 2 and c["> 0.9999"] == 1


def test_classify_pairs_by_split():
    splits = np.array(["train", "train", "val", "crcval"])
    pairs = [(0, 1, 0.995), (0, 2, 0.991), (2, 3, 0.999)]
    r = classify_pairs_by_split(pairs, splits)
    assert r["pair_counts"] == {"train x train": 1, "train x val": 1, "crcval x val": 1}
    assert r["n_cross_split_pairs"] == 2
    assert r["n_within_split_pairs"] == 1


def test_load_shards_weights_only(tmp_path):
    """Shards load via torch.load(weights_only=True); keys/format enforced."""
    import torch

    from integrity.near_duplicates import load_shards

    for split, n in (("train", 5), ("crcval", 3)):
        d = tmp_path / split
        d.mkdir()
        torch.save(
            {
                "embeddings": torch.randn(n, 1024),
                "labels": ["ADI"] * n,
                "image_ids": [f"X-{i:04d}" for i in range(n)],
                "model_id": "phikon2",
                "prep_version": "v1",
            },
            str(d / "shard_000.pt"),
        )
    X, labels, ids, prov = load_shards(str(tmp_path / "train"), str(tmp_path / "crcval"))
    assert X.shape == (8, 1024) and len(labels) == 8 and len(ids) == 8
    assert prov["train"]["n_shards"] == 1 and prov["train"]["model_id"] == ["phikon2"]


# --------------------------------------------------------------------- verdict
def _results(leakage=False):
    return {
        "manifest": {
            "md5": {"n_duplicate_files": 1 if leakage else 0},
            "image_id": {"pass": not leakage},
            "split_disjoint": {"pass": not leakage},
        },
        "identifiers": {"slide_key_recoverable": False},
        "near_duplicates": {"by_split": {"n_cross_split_pairs": 1 if leakage else 0}},
    }


def test_verdict_clean_but_slide_unknown():
    v = derive_verdict(_results(leakage=False))
    assert v["leakage"] == "no_leakage_detected"
    assert v["slide_level_disjointness"] == "cannot_be_determined"


def test_verdict_leakage_detected():
    v = derive_verdict(_results(leakage=True))
    assert v["leakage"] == "leakage_detected"
