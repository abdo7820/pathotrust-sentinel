"""Advanced Trust Engine V3 (improvement #2).

Combines calibrated confidence, entropy, margin, ensemble mutual
information (5 MLP seeds), KNN OOD, Mahalanobis distance and energy-based
OOD into a 4-category adaptive decision:

    Reliable Prediction / Uncertain Prediction / OOD Detection /
    Human Review Required

All thresholds are fitted on CALIB only, under the risk constraint
accepted-set error <= TARGET_ERROR (default 0.01, the v2 constraint).
CRC-VAL is never used for fitting or selection.

REPRODUCTION heads: every classifier here is retrained from the staged
Drive embeddings with the documented recipe (MLP (512,), alpha 1e-3,
early_stopping=True, class_weight balanced). No frozen v1/v2 .pkl model
is ever loaded. Results are labelled REPRODUCTION and compared against
the frozen v2 head (val acc 0.9988, 12 errors) so the gap is explicit.
"""
