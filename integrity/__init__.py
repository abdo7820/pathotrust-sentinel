"""Data-integrity & leakage-prevention checks (v3, improvement #1).

Reuses the v1/v2 project layout (manifest.csv + sharded Phikon-v2 embeddings)
but closes the gap left by Phase 01: ``audit.py`` hard-codes
``patient_id="unknown"`` and ``make_internal_splits`` is an explicitly
image-level stratified random split, so slide/patient-level leakage was
never verified.

What this module does (all read-only, no v1/v2 artifact is modified):

1. Identifier forensics: parse ``image_id`` / ``path`` and test whether ANY
   slide/patient key is recoverable from the identifiers at all.
2. Split-independence checks on the manifest: image_id uniqueness, md5
   duplicates (M1 baseline: 0), image_ids shared across splits, class
   balance per split, patient_id coverage.
3. Near-duplicate detection on Phikon-v2 embeddings (never raw pixels):
   L2-normalised cosine similarity, block-wise exact search, all pairs
   above a justified threshold, split by within-split vs cross-split.
   Exact-duplicate embeddings (cosine == 1.0) are cross-checked against
   the M1 md5 result (0).

CRC-VAL is a locked test set: it is used here ONLY for separation /
leakage checks, never for tuning or model selection.
"""

from .identifiers import parse_image_id, identifier_summary
from .manifest_checks import (
    check_image_id_unique,
    check_md5_duplicates,
    check_split_disjoint,
    class_balance,
    patient_id_coverage,
)
from .near_duplicates import (
    load_shards,
    l2_normalize,
    find_near_duplicate_pairs,
    summarize_max_sim,
    threshold_counts,
    classify_pairs_by_split,
)

__all__ = [
    "parse_image_id",
    "identifier_summary",
    "check_image_id_unique",
    "check_md5_duplicates",
    "check_split_disjoint",
    "class_balance",
    "patient_id_coverage",
    "load_shards",
    "l2_normalize",
    "find_near_duplicate_pairs",
    "summarize_max_sim",
    "threshold_counts",
    "classify_pairs_by_split",
]
