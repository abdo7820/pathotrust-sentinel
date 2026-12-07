"""Runner: Data Integrity & Leakage Prevention (v3, improvement #1).

Usage (from workspace/medtrust-v3):
    venv/bin/python -m integrity.run_integrity \
        --manifest data/manifest.csv \
        --embeddings data/embeddings/phikon2 \
        --out results/integrity_report

Writes integrity_report.json + integrity_report.md next to the runner
output prefix. Read-only with respect to v1/v2 artifacts and Drive:
it only reads the local manifest + embedding shards.

Config recorded in the report: manifest Drive file id, embedding
source, threshold ladder, block size, library versions, date, and the
seed (0) of the original image-level split in audit.py. All checks are
deterministic (exact dense cosine search); the seed is recorded for
provenance, not because the checks sample anything.
"""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from integrity import (  # noqa: E402
    check_image_id_unique,
    check_md5_duplicates,
    check_split_disjoint,
    class_balance,
    classify_pairs_by_split,
    find_near_duplicate_pairs,
    identifier_summary,
    l2_normalize,
    load_shards,
    patient_id_coverage,
    summarize_max_sim,
    threshold_counts,
)
from integrity.report import derive_verdict, render_markdown, write_json  # noqa: E402
from integrity.near_duplicates import THRESHOLD_LADDER  # noqa: E402

MANIFEST_DRIVE_ID = "1KENr6hB_tefqfqXDMm8358NqotBVwjYS"
SEED = 0  # seed of make_internal_splits() in medtrust/audit.py
THRESHOLD = 0.99
BLOCK = 2048


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--embeddings", required=True,
                    help="directory holding train/ and crcval/ shard dirs")
    ap.add_argument("--out", required=True, help="output prefix (no extension)")
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--block", type=int, default=BLOCK)
    args = ap.parse_args()

    import sklearn
    import scipy
    import torch

    config = {
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "manifest_path": args.manifest,
        "manifest_drive_id": MANIFEST_DRIVE_ID,
        "embedding_source": f"{args.embeddings} (phikon2, 49 train + 4 crcval shards, Drive PathoTrust/embeddings_phikon2)",
        "seed": SEED,
        "threshold": args.threshold,
        "threshold_ladder": list(THRESHOLD_LADDER),
        "block": args.block,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "torch": torch.__version__,
        },
    }

    print("== 1. manifest checks ==")
    df = pd.read_csv(args.manifest)
    manifest = {
        "image_id": check_image_id_unique(df),
        "md5": check_md5_duplicates(df),
        "split_disjoint": check_split_disjoint(df),
        "class_balance": class_balance(df),
        "patient_id": patient_id_coverage(df),
    }
    print(json.dumps({k: manifest[k] for k in ("image_id", "md5", "split_disjoint")}, indent=2))

    print("== 2. identifier forensics ==")
    identifiers = identifier_summary(df)
    print(json.dumps(identifiers, indent=2))

    print("== 3. embedding near-duplicates ==")
    X, labels, ids, provenance = load_shards(
        str(Path(args.embeddings) / "train"), str(Path(args.embeddings) / "crcval")
    )
    print("loaded:", X.shape, "provenance:", json.dumps(provenance))
    split_of = df.set_index("image_id")["split"]
    manifest_ids = set(df["image_id"])
    loaded_ids = set(ids.tolist())
    coverage = {
        "n_loaded": int(len(loaded_ids)),
        "n_manifest": int(len(manifest_ids)),
        "n_missing": int(len(manifest_ids - loaded_ids)),
        "n_extra": int(len(loaded_ids - manifest_ids)),
    }
    print("coverage:", coverage)
    splits = np.array([split_of[i] for i in ids])
    X_norm = l2_normalize(X)
    pairs, max_sim = find_near_duplicate_pairs(X_norm, threshold=args.threshold, block=args.block)
    np.save(args.out + "_max_sim.npy", max_sim)  # per-image nearest-neighbour cosine, for re-analysis
    top = [
        {
            "image_id_a": str(ids[i]),
            "split_a": str(splits[i]),
            "image_id_b": str(ids[j]),
            "split_b": str(splits[j]),
            "cosine": round(float(s), 6),
        }
        for i, j, s in pairs[:20]
    ]
    near_duplicates = {
        "n_embeddings": int(X.shape[0]),
        "embedding_dim": int(X.shape[1]),
        "all_finite": bool(np.isfinite(X).all()),
        "provenance": provenance,
        "coverage": coverage,
        "max_sim": summarize_max_sim(max_sim),
        "threshold_counts": threshold_counts(pairs),
        "n_pairs_gt_threshold": len(pairs),
        "by_split": classify_pairs_by_split(pairs, splits),
        "top_pairs": top,
    }
    print(json.dumps({k: near_duplicates[k] for k in ("max_sim", "threshold_counts", "by_split")}, indent=2))

    results = {
        "config": config,
        "manifest": manifest,
        "identifiers": identifiers,
        "near_duplicates": near_duplicates,
    }
    results["verdict"] = derive_verdict(results, threshold=args.threshold)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(results, str(out.with_suffix(".json")))
    out.with_suffix(".md").write_text(render_markdown(results))
    print("verdict:", json.dumps(results["verdict"], indent=2))
    print("wrote:", out.with_suffix(".json"), "and", out.with_suffix(".md"))


if __name__ == "__main__":
    main()
