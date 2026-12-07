"""Risk-coverage evaluation (improvement #4)."""
from .risk_coverage import (
    SIGNALS,
    aurc,
    coverage_at_risk,
    evaluate_scores,
    excess_aurc,
    oracle_aurc,
    per_class_curve,
    percentile_ranks,
    risk_at_coverage,
    risk_coverage_curve,
    score_safety,
    threshold_transfer,
    v3_trust_score,
)

__all__ = [
    "SIGNALS",
    "aurc",
    "coverage_at_risk",
    "evaluate_scores",
    "excess_aurc",
    "oracle_aurc",
    "per_class_curve",
    "percentile_ranks",
    "risk_at_coverage",
    "risk_coverage_curve",
    "score_safety",
    "threshold_transfer",
    "v3_trust_score",
]
